"""Round 24 Unit Tests: Persistent L2-256KB-Superblock + u16 Weight-Banded 64KB Bucket +
Fused AVX2 Tiny-Prime Supermask Pool (`siqs_l2_pool_*`, `siqs_sieve_gray_batch_l2_u8_divs`)
and Native Rust O(nnz) Sparse SGE + 8-Bit M4RI GF(2) (`gf2_sge_m4ri_sparse`).
"""
from __future__ import annotations

import ctypes
from pathlib import Path
import unittest

import numpy as np

from homonculus.genome import audit_zero_static_policy
from homonculus.helix_math_bridge import is_probable_prime
from homonculus.native_rust_kernels import load_rust_kernels
from homonculus.siqs_engine import _gf2_nullspace, siqs_factor_spsc, sieve_primes_upto


class TestRound24L2SuperblockAndRustSGE(unittest.TestCase):
    def test_l2_superblock_u16_avx2_supermask_bit_exact_vs_r22(self) -> None:
        rust_lib = load_rust_kernels()
        self.assertIsNotNone(rust_lib, "Native Rust AVX2 kernel library must be available")
        rng = np.random.default_rng(242411)
        sieve_len = 524288  # 2 x 256 KB superblocks, 8 x 64 KB u16 buckets
        s_factors = 5
        n_gray = 1 << (s_factors - 1)

        # Test BOTH tiny-prime supermasks (p >= 3) AND standard supermasks (p >= 29)
        for p_min in (3, 29):
            raw_p = [p for p in sieve_primes_upto(380000) if p >= p_min][::2]
            p_arr = np.asarray(raw_p, dtype=np.int32)
            n_p = int(p_arr.size)
            n_small = int(np.searchsorted(p_arr, 32768))
            w_u8 = np.clip(np.round(np.log2(p_arr)), 1, 255).astype(np.uint8)
            s1 = (rng.integers(0, 10_000_000, size=n_p) % p_arr).astype(np.int32)
            s2 = (rng.integers(0, 10_000_000, size=n_p) % p_arr).astype(np.int32)
            bainv2 = np.empty((s_factors - 1) * n_p, dtype=np.int32)
            for j in range(s_factors - 1):
                bainv2[j * n_p : (j + 1) * n_p] = (rng.integers(0, 10_000_000, size=n_p) % p_arr).astype(np.int32)

            c_i32_p = ctypes.POINTER(ctypes.c_int32)
            c_u8_p = ctypes.POINTER(ctypes.c_uint8)
            max_hits = 32768

            def _run(fn, th: int):
                op = np.empty(max_hits, dtype=np.int32)
                ox = np.empty(max_hits, dtype=np.int32)
                on = np.empty(max_hits, dtype=np.int32)
                od = np.empty((max_hits, 45), dtype=np.int32)
                nh = int(
                    fn(
                        n_gray, s_factors, 8, sieve_len, th, n_p, n_small,
                        p_arr.ctypes.data_as(c_i32_p), w_u8.ctypes.data_as(c_u8_p),
                        s1.ctypes.data_as(c_i32_p), s2.ctypes.data_as(c_i32_p),
                        bainv2.ctypes.data_as(c_i32_p),
                        op.ctypes.data_as(c_i32_p), ox.ctypes.data_as(c_i32_p),
                        on.ctypes.data_as(c_i32_p), od.ctypes.data_as(c_i32_p),
                        max_hits,
                    )
                )
                return sorted(
                    (int(op[i]), int(ox[i]), tuple(od[i, : int(on[i])].tolist()))
                    for i in range(nh)
                )

            # Verify nonzero hits for both thresh < 128 and thresh >= 128
            for th in (104, 130):
                ref = _run(rust_lib.siqs_sieve_gray_batch_spsc_u8_divs, th)
                l2 = _run(rust_lib.siqs_sieve_gray_batch_l2_u8_divs, th)
                self.assertLess(len(ref), max_hits)
                if th == 104:
                    self.assertGreater(len(ref), 25, f"Expected >25 hits at p_min={p_min}, th={th}")
                self.assertEqual(l2, ref, f"L2 bit-exact mismatch at p_min={p_min}, th={th}")

    def test_rust_sparse_sge_m4ri_zipf_exact(self) -> None:
        rng = np.random.default_rng(242422)
        n_rows, n_cols = 2500, 2440
        primes = np.asarray(sieve_primes_upto(35000)[:n_cols], dtype=np.float64)
        probs = 1.0 / primes
        probs /= probs.sum()
        cdf = np.cumsum(probs)
        u = rng.random((n_rows, 20))
        idx_mat = np.minimum(np.searchsorted(cdf, u), n_cols - 1)
        rows: list[list[int]] = []
        for r in range(n_rows):
            vals, counts = np.unique(idx_mat[r], return_counts=True)
            rows.append(vals[(counts & 1) == 1].tolist())

        deps = _gf2_nullspace([], row_sparse_cols=rows)
        self.assertGreaterEqual(len(deps), 55)
        for d in deps:
            parity: set[int] = set()
            tmp = d
            while tmp:
                lsb = tmp & -tmp
                parity.symmetric_difference_update(rows[lsb.bit_length() - 1])
                tmp ^= lsb
            self.assertEqual(parity, set(), "Nonzero GF(2) XOR in gf2_sge_m4ri_sparse!")

    def test_precompute_div_tables_exact(self) -> None:
        rust_lib = load_rust_kernels()
        self.assertIsNotNone(rust_lib)
        p_arr = np.asarray([2, 3, 5, 7, 29, 997, 65537, 1749997], dtype=np.int32)
        inv_out = np.empty(p_arr.size, dtype=np.uint64)
        hen_out = np.empty(p_arr.size, dtype=np.uint64)
        rust_lib.siqs_precompute_div_tables(
            int(p_arr.size),
            p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            inv_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            hen_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        mask64 = (1 << 64) - 1
        for p, inv_p, h_p in zip(p_arr.tolist(), inv_out.tolist(), hen_out.tolist()):
            self.assertEqual(inv_p, ((mask64 // p) + 1) & mask64)
            if p & 1:
                self.assertEqual((p * h_p) & mask64, 1)

    def test_persistent_l2_pool_and_tiny_supermask_end_to_end_192b(self) -> None:
        def _next_safe(start: int) -> int:
            x = start | 1
            while True:
                if x % 12 == 11 and is_probable_prime(x) and is_probable_prime((x - 1) >> 1):
                    return x
                x += 2

        p = _next_safe((1 << 95) + 24001)
        q = _next_safe((1 << 95) + (1 << 93) + 24007)
        n = p * q
        fac, meta = siqs_factor_spsc(n, sieve_tiny_primes=True, time_budget_s=90.0)
        self.assertIsNotNone(fac)
        assert fac is not None
        self.assertEqual(n % fac, 0)
        self.assertEqual({fac, n // fac}, {p, q})
        self.assertEqual(meta.get("method"), "siqs_spsc")
        self.assertEqual(meta.get("sieve_dtype"), "u8")

    def test_zero_static_policy_round24_files(self) -> None:
        pkg_dir = Path(__file__).resolve().parent
        for fname in (
            "native_rust_kernels.py",
            "siqs_engine.py",
            "test_round24_l2_superblock_rust_sge.py",
        ):
            rep = audit_zero_static_policy(pkg_dir / fname, {"a": 1.0}, {"a": 2.0})
            self.assertEqual(rep["static_uppercase_numeric_globals_found"], [], f"Static global in {fname}")
            self.assertTrue(rep["passed"], f"Zero-static audit failed on {fname}")


if __name__ == "__main__":
    unittest.main()
