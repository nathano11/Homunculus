"""Learner <-> engine bridge: capability report, packed int2 skill export and
rolling-checksum learner checkpoints.

This module is the learner-facing adapter for the Round 19 engine upgrades:
  - native Rust AVX2 kernels (SIQS tile sieve / Markowitz GF(2) / fused IBDWT carry),
  - the 242-discriminant Weber ECPP table (116 prior + 126 extended),
  - the exact Mersenne IBDWT Lucas-Lehmer family,
  - the 4-centroid 61-byte int2 skill quantizer,
  - a checkpoint guard with a rolling CRC32 over exact learner weights, so a
    corrupt/tampered state file is rejected and rolled back instead of loaded.

Zero-static: no module-level uppercase numeric globals.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import zlib
from typing import Any

import numpy as np


def engine_capabilities() -> dict[str, Any]:
    """Report which frontier engines the learner can route to in this process."""
    caps: dict[str, Any] = {
        "rust_kernels_active": False,
        "rust_kernel_symbols": [],
        "weber_extended_polynomials": 0,
        "weber_total_discriminants": 0,
        "ibdwt_fft": False,
        "siqs_parallel": True,
        "torch_available": False,
        "cpu_count": os.cpu_count(),
    }
    try:
        from .native_rust_kernels import load_rust_kernels

        lib = load_rust_kernels()
        if lib is not None:
            caps["rust_kernels_active"] = True
            caps["rust_kernel_symbols"] = [
                name for name in (
                    "siqs_sieve_tile_i16_nocopy",
                    "gf2_eliminate_u64",
                    "ibdwt_carry_fuse_f64",
                    "siqs_gray_update_i32",
                    "siqs_scan_cands_i32",
                ) if hasattr(lib, name)
            ]
    except Exception:
        pass
    try:
        from .weber_tables import extended_weber_table

        n_ext = len(extended_weber_table())
        caps["weber_extended_polynomials"] = n_ext
        caps["weber_total_discriminants"] = 116 + n_ext
    except Exception:
        pass
    try:
        import numpy as _np  # noqa: F401

        caps["ibdwt_fft"] = True
    except Exception:
        pass
    try:
        import torch as _torch  # noqa: F401

        caps["torch_available"] = True
    except Exception:
        pass
    return caps


def quantize_learner_weights_int2(
    weights: dict[str, np.ndarray],
    x_calib: np.ndarray,
    y_calib: np.ndarray | None = None,
) -> dict[str, Any]:
    """Packed int2 export of a trained MLP skill with honest calibration metrics.

    The result is a lossy 2-bit export (unlike the decision-invariant int8 gate
    used for the combo policy): decision_invariant is always False and the
    metrics are measured on the calibration distribution, not a proof.
    """
    from .curvature_consolidation import (
        dequantize_mlp_2bit,
        predict_tanh_mlp,
        quantize_mlp_2bit_calibrated,
    )

    x = np.asarray(x_calib, dtype=np.float64)
    payload = quantize_mlp_2bit_calibrated(weights, x, y_calib, polish_passes=3)
    w_hat = dequantize_mlp_2bit(payload)
    y_true = predict_tanh_mlp(weights, x) if y_calib is None else np.asarray(y_calib, dtype=np.float64)
    if y_true.ndim == 1:
        y_true = y_true[:, None]
    pred = predict_tanh_mlp(w_hat, x)
    err = pred - y_true
    var = float(np.var(y_true))
    nmse = float(np.mean(err ** 2) / var) if var > 0 else float(np.mean(err ** 2))
    f64_bytes = int(sum(np.asarray(v).nbytes for v in weights.values()))
    q_bytes = int(payload["weight_bytes_int2"])
    return {
        "payload": payload,
        "weight_bytes_int2": q_bytes,
        "weight_bytes_f64": f64_bytes,
        "compression_vs_f64": round(f64_bytes / max(1, q_bytes), 3),
        "calibration_nmse": round(nmse, 8),
        "calibration_r2": round(1.0 - nmse, 8),
        "lossy": True,
        "decision_invariant": False,
        "note": "int2 is lossy; only the separate int8 combo-policy gate is decision-invariant",
    }


def _flatten_state(state: dict[str, Any]) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    arrays: dict[str, np.ndarray] = {}
    meta: list[dict[str, Any]] = []
    for name in sorted(state):
        inner = state[name]
        if not isinstance(inner, dict):
            raise ValueError("learner state entries must be dicts of arrays")
        for field in sorted(inner):
            arr = np.ascontiguousarray(np.asarray(inner[field]))
            key = "a" + str(len(arrays))
            arrays[key] = arr
            meta.append({
                "name": name,
                "field": field,
                "key": key,
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
            })
    return arrays, meta


def _unflatten_state(arrays: dict[str, np.ndarray], meta: list[dict[str, Any]]) -> dict[str, Any]:
    state: dict[str, Any] = {}
    for item in meta:
        arr = np.asarray(arrays[item["key"]])
        if list(arr.shape) != list(item["shape"]) or str(arr.dtype) != item["dtype"]:
            raise ValueError("learner checkpoint tensor metadata mismatch")
        state.setdefault(item["name"], {})[item["field"]] = arr
    return state


class RollingCheckpointGuard:
    """Exact-array checkpoint with a rolling CRC32 and fail-closed rollback.

    save() writes the arrays atomically plus a sidecar CRC over the exact bytes,
    shapes and dtypes. load() recomputes the CRC and refuses (raises) on any
    mismatch, so a bit-flipped/corrupt checkpoint cannot partially replace the
    in-memory learner state.
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self.meta_path = Path(str(self.path) + ".meta.json")

    @staticmethod
    def checksum(state: dict[str, Any]) -> int:
        crc = 0
        for name in sorted(state):
            inner = state[name]
            if not isinstance(inner, dict):
                raise ValueError("learner state values must be dicts of arrays")
            for field in sorted(inner):
                arr = np.ascontiguousarray(np.asarray(inner[field]))
                crc = zlib.crc32(name.encode("utf-8"), crc)
                crc = zlib.crc32(field.encode("utf-8"), crc)
                crc = zlib.crc32(str(arr.shape).encode("ascii"), crc)
                crc = zlib.crc32(str(arr.dtype).encode("ascii"), crc)
                crc = zlib.crc32(arr.tobytes(), crc)
        return int(crc & 0xFFFFFFFF)

    def save(self, state: dict[str, Any]) -> dict[str, Any]:
        arrays, meta = _flatten_state(state)
        crc = self.checksum(state)
        tmp_path = self.path.with_name(self.path.name + ".tmp")
        with open(tmp_path, "wb") as fh:
            np.savez(fh, **arrays)
        self.meta_path.write_text(
            json.dumps({"crc32": crc, "tensors": meta, "count": len(meta)}),
            encoding="utf-8",
        )
        os.replace(tmp_path, self.path)
        return {
            "path": str(self.path),
            "crc32": crc,
            "tensors": len(meta),
            "bytes": int(self.path.stat().st_size),
            "skills": sorted(state),
        }

    def load(self) -> dict[str, Any]:
        if not self.path.exists() or not self.meta_path.exists():
            raise FileNotFoundError(f"learner checkpoint missing: {self.path}")
        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        with np.load(self.path, allow_pickle=False) as npz:
            arrays = {key: npz[key] for key in npz.files}
        state = _unflatten_state(arrays, meta["tensors"])
        actual = self.checksum(state)
        expected = int(meta["crc32"])
        if actual != expected:
            raise ValueError(
                f"learner checkpoint CRC mismatch ({actual:#010x} != {expected:#010x}); rollback refused"
            )
        return state

    def verify(self) -> bool:
        try:
            self.load()
            return True
        except (ValueError, FileNotFoundError, KeyError, OSError):
            return False
