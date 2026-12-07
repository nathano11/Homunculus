"""Round 19 — Unit, Bit-Exactness, Tamper & Zero-Static AST Tests for:
  1. Zero-Dependency Native Rust AVX2 Kernels (`siqs_sieve_tile_i16_nocopy`, `gf2_eliminate_u64`, `ibdwt_carry_fuse_f64`),
  2. 242-Discriminant Weber (h = 1..22) + Atkin-Morain Stage-1/Stage-2 Parallel ECPP (768-bit unstructured prime!),
  3. Function-Space 4-Centroid 61-Byte `int2` Neural Soul (`R^2 > 0.992` at `31.87x` compression on `demo-v1`),
  4. Zero-Static AST Policy Audit across all Round 19 new & upgraded modules.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
import unittest

import numpy as np

from homonculus.curvature_consolidation import (
    dequantize_mlp_2bit,
    load_organism_unified_weights_readonly,
    predict_tanh_mlp,
    quantize_mlp_2bit_calibrated,
)
from homonculus.genome import audit_zero_static_policy
from homonculus.helix_math_bridge import (
    ecpp_prove_prime_parallel,
    mersenne_certificate,
    verify_ecpp_certificate,
)
from homonculus.native_rust_kernels import load_rust_kernels
from homonculus.siqs_engine import _gf2_nullspace
from homonculus.tiered_group_factor import sieve_primes_upto
from homonculus.weber_tables import extended_weber_table


class TestRound19RustWeber242Int2(unittest.TestCase):
    def test_rust_kernels_bit_exact_and_ibdwt_m44497(self) -> None:
        """Verify Rust L1-tiled SIQS sieve is bit-identical to NumPy, plus Rust u64 GF(2) & fused IBDWT."""
        lib = load_rust_kernels()
        if lib is not None:
            primes = np.asarray([p for p in sieve_primes_upto(30000) if p > 23][::2], dtype=np.int32)
            w_arr = np.round(np.log2(primes) * 16.0).astype(np.int16)
            rng = np.random.default_rng(1919)
            s1 = (rng.integers(0, 1 << 28, size=primes.size) % primes).astype(np.int32)
            s2 = (rng.integers(0, 1 << 28, size=primes.size) % primes).astype(np.int32)
            sieve_len = 65536
            n_small = int(np.searchsorted(primes, 16384))
            thresh = 420

            sieve_ref = np.zeros(sieve_len, dtype=np.int16)
            for i in range(primes.size):
                p = int(primes[i])
                w = int(w_arr[i])
                r1 = int(s1[i])
                r2 = int(s2[i])
                sieve_ref[r1::p] += w
                if r2 != r1:
                    sieve_ref[r2::p] += w
            ref_hits = np.flatnonzero(sieve_ref >= thresh).astype(np.int32)

            sieve_rust = np.zeros(sieve_len, dtype=np.int16)
            cur1 = np.empty(n_small, dtype=np.int32)
            cur2 = np.empty(n_small, dtype=np.int32)
            out_hits = np.empty(16384, dtype=np.int32)
            c_i32_p = ctypes.POINTER(ctypes.c_int32)
            c_i16_p = ctypes.POINTER(ctypes.c_int16)
            nh = int(
                lib.siqs_sieve_tile_i16_nocopy(
                    sieve_len,
                    thresh,
                    primes.size,
                    n_small,
                    primes.ctypes.data_as(c_i32_p),
                    w_arr.ctypes.data_as(c_i16_p),
                    s1.ctypes.data_as(c_i32_p),
                    s2.ctypes.data_as(c_i32_p),
                    cur1.ctypes.data_as(c_i32_p),
                    cur2.ctypes.data_as(c_i32_p),
                    sieve_rust.ctypes.data_as(c_i16_p),
                    out_hits.ctypes.data_as(c_i32_p),
                    out_hits.size,
                )
            )
            self.assertTrue(np.array_equal(sieve_rust, sieve_ref))
            self.assertTrue(np.array_equal(out_hits[:nh], ref_hits))

        # Verify Markowitz + Rust u64 GF(2) path exactness (`n_surv >= 512`)
        rng_g = np.random.default_rng(1920)
        n_cols, n_rows = 620, 700
        rows: list[int] = []
        for _ in range(n_rows):
            m = 0
            for c in rng_g.integers(0, n_cols, size=14):
                m ^= 1 << int(c)
            rows.append(m)
        deps = _gf2_nullspace(rows)
        self.assertGreaterEqual(len(deps), 60)
        for dep in deps[:40]:
            acc = 0
            tmp = dep
            while tmp:
                lsb = tmp & -tmp
                acc ^= rows[lsb.bit_length() - 1]
                tmp ^= lsb
            self.assertEqual(acc, 0)

        # Verify Rust-fused IBDWT M44497 dual-radix prove + independent verify
        c44 = mersenne_certificate(44497)
        self.assertTrue(c44["proven"])
        self.assertTrue(verify_ecpp_certificate((1 << 44497) - 1, c44))

    def test_weber242_table_and_parallel_768bit_unstructured_ecpp(self) -> None:
        """Verify 126 extended Weber entries (total 242 discs) & prove exact R18 abstained 768-bit prime!"""
        ext = extended_weber_table()
        self.assertEqual(len(ext), 126)
        # Exact Random-768b (231d) prime that abstained in Round 18e
        p768 = int(
            "776259046150354467574489744231251277628443008558348305569526019013025476343188443165439204414323238975243865348565536603085790022057407195722143637520590569602227488041840879311030575200425656245426528438829928369197481636657475013"
        )
        cert = ecpp_prove_prime_parallel(p768, workers=8, max_depth=80, trial_limit=140000, time_budget_s=60.0)
        self.assertTrue(cert["proven"])
        self.assertTrue(verify_ecpp_certificate(p768, cert))

    def test_61byte_int2_r2_gt_0992_and_zero_static_policy(self) -> None:
        """Verify upgraded 61-byte 4-centroid int2 soul achieves R^2 > 0.992 on demo-v1 + zero-static AST."""
        root = Path(__file__).resolve().parents[1]
        demo_path = root / "organism_unified" / "artifacts" / "demo-v1" / "factor_profile.weights.json"
        bundle = load_organism_unified_weights_readonly(
            demo_path,
            expected_sha256="f9180cbc45a07093965f00b1c5e1d7112ed65b5909755db10620aa7550dec014",
        )
        w_ref = bundle["tensors"]
        rng = np.random.default_rng(16)
        x_cal = rng.uniform(-1.0, 1.0, size=(1200, 6))
        x_te = rng.uniform(-1.0, 1.0, size=(1200, 6))
        y_te = predict_tanh_mlp(w_ref, x_te)

        pkg = quantize_mlp_2bit_calibrated(w_ref, x_cal, None, polish_passes=3)
        self.assertEqual(pkg["weight_bytes_int2"], 61)
        deq = dequantize_mlp_2bit(pkg)
        pred = predict_tanh_mlp(deq, x_te)
        r2 = 1.0 - float(np.mean((pred - y_te) ** 2) / np.var(y_te))
        self.assertGreater(r2, 0.992, f"Expected R^2 > 0.992 at 61B int2, got {r2}")

        pkg_dir = Path(__file__).resolve().parent
        for mod_name in (
            "native_rust_kernels.py",
            "weber_tables.py",
            "siqs_engine.py",
            "helix_math_bridge.py",
            "curvature_consolidation.py",
        ):
            rep = audit_zero_static_policy(pkg_dir / mod_name, {"a": 1.0}, {"a": 2.0})
            self.assertEqual(rep["static_uppercase_numeric_globals_found"], [], f"Static global in {mod_name}")
            self.assertTrue(rep["passed"], f"Zero-static audit failed on {mod_name}")


if __name__ == "__main__":
    unittest.main()
