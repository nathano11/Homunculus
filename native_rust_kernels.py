"""Zero-Static Native Rust AVX2/SSE4.2 Kernel Loader for `homonculus` (Automatic Pure-Python Fallback).

Compiles `homonculus/rust_src/homonculus_kernels.rs` once via `rustc -C opt-level=3 -C target-cpu=native --crate-type=cdylib`
into `homonculus/homonculus_kernels.dll` (zero external crates, zero network) and exposes thin `ctypes` bindings for:
  1. `siqs_sieve_tile_i16_nocopy`:  Round 21 `#[repr(align(64))]` L1-tiled sieve + `_mm_prefetch` + AVX2 32-lane scan,
  2. `siqs_sieve_tile_i16_v1`:      Round 19 baseline L1-tiled sieve (for apples-to-apples micro-benchmarks),
  3. `siqs_sieve_gray_batch_spsc*`: Zero-GIL multi-threaded Gray-code batch sievers with lock-free 64B-aligned SPSC rings,
                                    including Round 23 bit-optimized AVX2 Gray (`_mm256_min_epu32`), 128B sign-bit OR scan,
                                    Lemire zero-division filter, and 28-thread 512-bit Hensel + `rem_score` 2-LP rel-filter,
  4. `gf2_eliminate_u64_m4ri`:      Round 23 8-bit M4RI + 64B-padded atomic epoch spin-barrier + AVX2 256-bit GF(2),
  5. `siqs_split_2lp_u64`:          Round 23 hardware-`ctz` Stein binary GCD + `u128` Brent-Rho 2-LP cofactor splitter,
  6. `ibdwt_carry_fuse_f64`:        Single-pass fused Crandall-Fagin IBDWT round/error/carry/reweight + finite guard,
  7. `ibdwt_watchdog_*`:            Ultra-lightweight background Rust thread computing hardware SSE4.2 CRC32C + XOR-fold
                                    rolling checksums over IBDWT weight tables & double-buffered checkpoints with rollback.

If `rustc` or the compiled library is unavailable, `load_rust_kernels()` cleanly returns `None` and
every engine seamlessly falls back to its verified pure-Python/NumPy/Torch implementation.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any


class WatchdogStats(ctypes.Structure):
    """C-ABI telemetry struct populated by `ibdwt_watchdog_stop`."""

    _fields_ = [
        ("sweeps", ctypes.c_size_t),
        ("table_faults", ctypes.c_size_t),
        ("ckpt_faults", ctypes.c_size_t),
        ("rollbacks", ctypes.c_size_t),
        ("last_ckpt_step", ctypes.c_size_t),
        ("golden_hash", ctypes.c_uint64),
    ]


_kernel_cache: dict[str, Any] = {"loaded": False, "lib": None}


def _lib_filename() -> str:
    if sys.platform.startswith("win"):
        return "homonculus_kernels.dll"
    if sys.platform == "darwin":
        return "libhomonculus_kernels.dylib"
    return "libhomonculus_kernels.so"


def ensure_rust_kernels_compiled(*, force_rebuild: bool = False) -> Path | None:
    """Compile the zero-dependency Rust kernel library if missing or older than its `.rs` source."""
    pkg_dir = Path(__file__).resolve().parent
    src_path = pkg_dir / "rust_src" / "homonculus_kernels.rs"
    out_path = pkg_dir / _lib_filename()
    if not src_path.exists():
        return None
    if not force_rebuild and out_path.exists() and out_path.stat().st_mtime >= src_path.stat().st_mtime:
        return out_path
    rustc = shutil.which("rustc")
    if rustc is None:
        return out_path if out_path.exists() else None
    cmd = [
        rustc,
        "--edition=2021",
        "-C",
        "opt-level=3",
        "-C",
        "target-cpu=native",
        "--crate-type=cdylib",
        str(src_path),
        "-o",
        str(out_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not out_path.exists():
        return None
    return out_path


def load_rust_kernels() -> ctypes.CDLL | None:
    """Load and bind the native Rust AVX2/SSE4.2 shared library (cached per process; returns `None` on fallback)."""
    if _kernel_cache["loaded"]:
        return _kernel_cache["lib"]
    _kernel_cache["loaded"] = True
    lib_path = ensure_rust_kernels_compiled()
    if lib_path is None:
        return None
    try:
        lib = ctypes.CDLL(str(lib_path))
        c_size = ctypes.c_size_t
        c_i16_p = ctypes.POINTER(ctypes.c_int16)
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_u32_p = ctypes.POINTER(ctypes.c_uint32)
        c_u64_p = ctypes.POINTER(ctypes.c_uint64)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        c_void_p = ctypes.c_void_p

        sieve_args = [
            c_size, ctypes.c_int16, c_size, c_size,
            c_i32_p, c_i16_p, c_i32_p, c_i32_p,
            c_i32_p, c_i32_p, c_i16_p, c_i32_p, c_size,
        ]
        lib.siqs_sieve_tile_i16_nocopy.argtypes = sieve_args
        lib.siqs_sieve_tile_i16_nocopy.restype = c_size
        lib.siqs_sieve_tile_i16_v1.argtypes = sieve_args
        lib.siqs_sieve_tile_i16_v1.restype = c_size

        lib.siqs_sieve_gray_batch_spsc.argtypes = [
            c_size, c_size, c_size, c_size, ctypes.c_int16, c_size, c_size,
            c_i32_p, c_i16_p, c_i32_p, c_i32_p, c_i32_p,
            c_i32_p, c_i32_p, c_size,
        ]
        lib.siqs_sieve_gray_batch_spsc.restype = c_size

        lib.siqs_sieve_gray_batch_spsc_divs.argtypes = [
            c_size, c_size, c_size, c_size, ctypes.c_int16, c_size, c_size,
            c_i32_p, c_i16_p, c_i32_p, c_i32_p, c_i32_p,
            c_i32_p, c_i32_p, c_i32_p, c_i32_p, c_size,
        ]
        lib.siqs_sieve_gray_batch_spsc_divs.restype = c_size

        lib.siqs_sieve_gray_batch_spsc_u8_divs.argtypes = [
            c_size, c_size, c_size, c_size, ctypes.c_uint8, c_size, c_size,
            c_i32_p, c_u8_p, c_i32_p, c_i32_p, c_i32_p,
            c_i32_p, c_i32_p, c_i32_p, c_i32_p, c_size,
        ]
        lib.siqs_sieve_gray_batch_spsc_u8_divs.restype = c_size

        lib.siqs_sieve_gray_batch_spsc_bucket_u8_divs.argtypes = [
            c_size, c_size, c_size, c_size, ctypes.c_uint8, c_size, c_size,
            c_i32_p, c_u8_p, c_i32_p, c_i32_p, c_i32_p,
            c_i32_p, c_i32_p, c_i32_p, c_i32_p, c_size,
        ]
        lib.siqs_sieve_gray_batch_spsc_bucket_u8_divs.restype = c_size

        lib.siqs_sieve_gray_batch_spsc_u8_bitopt_divs.argtypes = [
            c_size, c_size, c_size, c_size, ctypes.c_uint8, c_size, c_size,
            c_i32_p, c_u8_p, c_i32_p, c_i32_p, c_i32_p,
            c_i32_p, c_i32_p, c_i32_p, c_i32_p, c_size,
        ]
        lib.siqs_sieve_gray_batch_spsc_u8_bitopt_divs.restype = c_size

        lib.siqs_init_a_poly_i32.argtypes = [
            c_size, c_size, c_u64_p, ctypes.c_int32, c_u64_p,
            c_i32_p, c_u64_p, c_i32_p, c_i32_p, c_i32_p,
            c_i32_p, c_i32_p, c_i32_p,
        ]
        lib.siqs_init_a_poly_i32.restype = None

        lib.gf2_eliminate_u64.argtypes = [
            c_size, c_size, c_size, c_size,
            c_u64_p, c_u64_p, c_u8_p,
        ]
        lib.gf2_eliminate_u64.restype = c_size

        lib.gf2_eliminate_u64_m4ri.argtypes = [
            c_size, c_size, c_size, c_size,
            c_u64_p, c_u64_p, c_u8_p, c_size,
        ]
        lib.gf2_eliminate_u64_m4ri.restype = c_size

        lib.siqs_split_2lp_u64.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
        lib.siqs_split_2lp_u64.restype = ctypes.c_uint64

        lib.siqs_sieve_gray_batch_spsc_u8_rel_filter.argtypes = [
            c_size, c_size, c_size, c_size, ctypes.c_int64, ctypes.c_uint8, c_size, c_size,
            c_i32_p, c_u8_p, c_i32_p, c_i32_p, c_i32_p,
            c_u64_p, c_u64_p, c_u64_p,
            c_size, c_i32_p, c_size, c_i32_p,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32,
            c_i32_p, c_i32_p, c_u64_p, c_u64_p, c_i32_p, c_i32_p,
            ctypes.POINTER(c_size), c_size,
        ]
        lib.siqs_sieve_gray_batch_spsc_u8_rel_filter.restype = c_size

        lib.ibdwt_carry_fuse_f64.argtypes = [
            c_size,
            c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p,
            c_f64_p, c_f64_p,
        ]
        lib.ibdwt_carry_fuse_f64.restype = ctypes.c_double

        lib.siqs_gray_update_i32.argtypes = [
            c_size, c_i32_p, c_i32_p, c_i32_p, c_i32_p, ctypes.c_int32,
        ]
        lib.siqs_gray_update_i32.restype = None

        lib.siqs_scan_cands_i32.argtypes = [
            c_size, c_i32_p, c_size, c_i32_p, c_i32_p, c_i32_p,
            c_i32_p, c_i32_p, c_size,
        ]
        lib.siqs_scan_cands_i32.restype = c_size

        lib.ibdwt_watchdog_start.argtypes = [
            c_size, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p, ctypes.c_uint64,
        ]
        lib.ibdwt_watchdog_start.restype = c_void_p

        lib.ibdwt_watchdog_snapshot.argtypes = [c_void_p, c_size, c_f64_p]
        lib.ibdwt_watchdog_snapshot.restype = ctypes.c_uint64

        lib.ibdwt_watchdog_poll_faults.argtypes = [c_void_p]
        lib.ibdwt_watchdog_poll_faults.restype = c_size

        lib.ibdwt_watchdog_rollback.argtypes = [c_void_p, c_f64_p]
        lib.ibdwt_watchdog_rollback.restype = c_size

        lib.ibdwt_watchdog_stop.argtypes = [c_void_p, ctypes.POINTER(WatchdogStats)]
        lib.ibdwt_watchdog_stop.restype = None

        # Round 24: L2-256KB-Superblock + u16 Weight-Banded 64KB Bucket + Fused AVX2 Supermask
        # Persistent Pool & Native Rust Sparse SGE + 8-Bit M4RI GF(2)
        lib.siqs_precompute_div_tables.argtypes = [c_size, c_i32_p, c_u64_p, c_u64_p]
        lib.siqs_precompute_div_tables.restype = None

        lib.siqs_sieve_gray_batch_l2_u8_divs.argtypes = [
            c_size, c_size, c_size, c_size, ctypes.c_uint8, c_size, c_size,
            c_i32_p, c_u8_p, c_i32_p, c_i32_p, c_i32_p,
            c_i32_p, c_i32_p, c_i32_p, c_i32_p, c_size,
        ]
        lib.siqs_sieve_gray_batch_l2_u8_divs.restype = c_size

        lib.siqs_l2_pool_create.argtypes = [c_size, c_size, c_size]
        lib.siqs_l2_pool_create.restype = c_void_p

        lib.siqs_l2_pool_run_rel_filter.argtypes = [
            c_void_p,
            c_size, c_size, c_size, ctypes.c_int64, ctypes.c_uint8, c_size, c_size,
            c_i32_p, c_u8_p, c_i32_p, c_i32_p, c_i32_p,
            c_u64_p, c_u64_p,
            c_u64_p, c_u64_p, c_u64_p,
            c_size, c_i32_p, c_size, c_i32_p,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32,
            c_i32_p, c_i32_p, c_u64_p, c_u64_p, c_i32_p, c_i32_p,
            ctypes.POINTER(c_size), c_size,
        ]
        lib.siqs_l2_pool_run_rel_filter.restype = c_size

        lib.siqs_l2_pool_destroy.argtypes = [c_void_p]
        lib.siqs_l2_pool_destroy.restype = None

        lib.gf2_sge_m4ri_sparse.argtypes = [
            c_size, c_size, c_u32_p, c_u32_p, c_size, c_size, c_u64_p,
        ]
        lib.gf2_sge_m4ri_sparse.restype = c_size

        lib.gf2_sge_m4ri_sparse_cb.argtypes = [
            c_size, c_size, c_u32_p, c_u32_p, c_size, c_size, c_u64_p, c_void_p,
        ]
        lib.gf2_sge_m4ri_sparse_cb.restype = c_size

        _kernel_cache["lib"] = lib
        return lib
    except OSError:
        return None
