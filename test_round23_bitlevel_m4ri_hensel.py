"""Round 23 Unit Tests: Bit-Level Optimization (8-Bit M4RI Atomic Spin-Barrier GF(2),
3-Instruction AVX2 Gray Update, 128B Sign-Bit OR Scan, Lemire Zero-Div, Stein-ctz 2-LP
Splitter, 512-Bit Hensel + `rem_score` Early-Reject Filter, Sparse Transpose SGE).
"""
from __future__ import annotations

import ctypes
from pathlib import Path
import unittest

import numpy as np

from homonculus.genome import audit_zero_static_policy
from homonculus.helix_math_bridge import is_probable_prime
from homonculus.native_rust_kernels import load_rust_kernels
from homonculus.siqs_engine import (
    _fast_split_2lp,
    _gf2_nullspace,
    siqs_factor_spsc,
)


class TestRound23BitLevelM4RIHensel(unittest.TestCase):
    def test_m4ri_8bit_gf2_exact_nullspace_across_threads(self) -> None:
        rust_lib = load_rust_kernels()
        self.assertIsNotNone(rust_lib, "Native Rust AVX2 kernel library must be available")
        rng = np.random.default_rng(232301)
        n_rows, n_cols = 1200, 1140
        n_words = (n_cols + 63) >> 6
        c_words = (n_rows + 63) >> 6

        orig = np.zeros((n_rows, n_words), dtype=np.uint64)
        for r in range(n_rows):
            w = int(rng.integers(5, 18))
            cols = rng.integers(0, n_cols, size=w)
            for c in cols.tolist():
                orig[r, c >> 6] ^= np.uint64(1) << np.uint64(c & 63)

        c_u64_p = ctypes.POINTER(ctypes.c_uint64)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        rows_ar = np.arange(n_rows, dtype=np.int32)
        one = np.uint64(1)

        # Baseline Round 19 rank
        m_ref = orig.copy()
        c_ref = np.zeros((n_rows, c_words), dtype=np.uint64)
        c_ref[rows_ar, rows_ar >> 6] = one << (rows_ar & 63).astype(np.uint64)
        u_ref = np.zeros(n_rows, dtype=np.uint8)
        rank_ref = int(
            rust_lib.gf2_eliminate_u64(
                n_rows,
                n_cols,
                n_words,
                c_words,
                m_ref.ctypes.data_as(c_u64_p),
                c_ref.ctypes.data_as(c_u64_p),
                u_ref.ctypes.data_as(c_u8_p),
            )
        )
        self.assertGreater(rank_ref, 1050)

        # Verify 8-bit M4RI + atomic spin-barrier across 1, 4, and 8 threads
        for nt in (1, 4, 8):
            mat = orig.copy()
            cmat = np.zeros((n_rows, c_words), dtype=np.uint64)
            cmat[rows_ar, rows_ar >> 6] = one << (rows_ar & 63).astype(np.uint64)
            used = np.zeros(n_rows, dtype=np.uint8)
            rank = int(
                rust_lib.gf2_eliminate_u64_m4ri(
                    n_rows,
                    n_cols,
                    n_words,
                    c_words,
                    mat.ctypes.data_as(c_u64_p),
                    cmat.ctypes.data_as(c_u64_p),
                    used.ctypes.data_as(c_u8_p),
                    nt,
                )
            )
            self.assertEqual(rank, rank_ref)
            zrows = np.flatnonzero((used == 0) & (~np.any(mat != 0, axis=1)))
            self.assertEqual(int(zrows.size), n_rows - rank_ref)
            for zr in zrows[:20].tolist():
                acc = np.zeros(n_words, dtype=np.uint64)
                nz = np.flatnonzero(cmat[zr])
                for wi in nz.tolist():
                    val = int(cmat[zr, wi])
                    base = wi << 6
                    while val:
                        lsb = val & -val
                        acc ^= orig[base + lsb.bit_length() - 1]
                        val ^= lsb
                self.assertFalse(bool(np.any(acc != 0)), f"Nonzero GF(2) dep at nt={nt}")

    def test_stein_ctz_2lp_splitter_exact(self) -> None:
        rust_lib = load_rust_kernels()
        self.assertIsNotNone(rust_lib)
        b_bound = 100000
        lp_cap = 20000000

        # Valid 2-LP semiprimes (distinct & square)
        valid_pairs = [
            (100003, 100019),
            (100003, 100003),
            (250007, 1999993),
            (1000003, 19999999),
            (4999999, 15000017),
        ]
        for p1, p2 in valid_pairs:
            qv = p1 * p2
            l1 = int(rust_lib.siqs_split_2lp_u64(qv, b_bound, lp_cap))
            self.assertEqual(l1, min(p1, p2))
            self.assertEqual(qv // l1, max(p1, p2))
            self.assertEqual(_fast_split_2lp(qv, b_bound, lp_cap), (min(p1, p2), max(p1, p2)))

        # Oversized primes and out-of-bounds composites must be rejected (0 / None)
        rejects = [
            10000000019,  # prime
            1000000000039,  # prime
            100003 * 25000009,  # larger factor > lp_cap
            99991 * 100003,  # smaller factor <= b_bound
        ]
        for qv in rejects:
            self.assertEqual(int(rust_lib.siqs_split_2lp_u64(qv, b_bound, lp_cap)), 0)
            self.assertIsNone(_fast_split_2lp(qv, b_bound, lp_cap))

    def test_bitopt_and_bucket_u8_sieve_bit_exact_vs_r22(self) -> None:
        rust_lib = load_rust_kernels()
        self.assertIsNotNone(rust_lib)
        rng = np.random.default_rng(232302)
        sieve_len = 65536
        s_factors = 6
        n_gray = 1 << (s_factors - 1)
        # Prime list strictly increasing >= 29
        primes = []
        cand = 29
        while len(primes) < 1200:
            is_p = True
            d = 3
            while d * d <= cand:
                if cand % d == 0:
                    is_p = False
                    break
                d += 2
            if is_p:
                primes.append(cand)
            cand += 2
        p_arr = np.asarray(primes, dtype=np.int32)
        n_p = int(p_arr.size)
        n_small = int(np.searchsorted(p_arr, 4096))
        w_u8 = np.clip(np.round(np.log2(p_arr)), 1, 255).astype(np.uint8)
        s1 = (rng.integers(0, 1000000, size=n_p) % p_arr).astype(np.int32)
        s2 = (rng.integers(0, 1000000, size=n_p) % p_arr).astype(np.int32)
        bainv2 = np.empty((s_factors - 1) * n_p, dtype=np.int32)
        for j in range(s_factors - 1):
            bainv2[j * n_p : (j + 1) * n_p] = (rng.integers(0, 1000000, size=n_p) % p_arr).astype(np.int32)

        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        max_hits = 16384

        def _run(fn, thresh_val: int):
            op = np.empty(max_hits, dtype=np.int32)
            ox = np.empty(max_hits, dtype=np.int32)
            on = np.empty(max_hits, dtype=np.int32)
            od = np.empty((max_hits, 45), dtype=np.int32)
            nh = int(
                fn(
                    n_gray,
                    s_factors,
                    4,
                    sieve_len,
                    thresh_val,
                    n_p,
                    n_small,
                    p_arr.ctypes.data_as(c_i32_p),
                    w_u8.ctypes.data_as(c_u8_p),
                    s1.ctypes.data_as(c_i32_p),
                    s2.ctypes.data_as(c_i32_p),
                    bainv2.ctypes.data_as(c_i32_p),
                    op.ctypes.data_as(c_i32_p),
                    ox.ctypes.data_as(c_i32_p),
                    on.ctypes.data_as(c_i32_p),
                    od.ctypes.data_as(c_i32_p),
                    max_hits,
                )
            )
            recs = sorted(
                (int(op[i]), int(ox[i]), tuple(od[i, : int(on[i])].tolist()))
                for i in range(nh)
            )
            return recs

        # Test both thresh < 128 and thresh >= 128 (exercises 128-byte sign-bit OR fast-skip!)
        for th in (72, 130):
            ref = _run(rust_lib.siqs_sieve_gray_batch_spsc_u8_divs, th)
            self.assertLess(len(ref), max_hits, "test fixture should not truncate at max_hits")
            bitopt = _run(rust_lib.siqs_sieve_gray_batch_spsc_u8_bitopt_divs, th)
            bucket = _run(rust_lib.siqs_sieve_gray_batch_spsc_bucket_u8_divs, th)
            self.assertEqual(bitopt, ref, f"bitopt mismatch at thresh={th}")
            self.assertEqual(bucket, ref, f"bucket mismatch at thresh={th}")

    def test_sparse_transpose_sge_exactness(self) -> None:
        rng = np.random.default_rng(232303)
        n_r, n_c = 1400, 1340
        sparse: list[list[int]] = []
        masks: list[int] = []
        for _ in range(n_r):
            w = int(rng.integers(2, 16))
            cols = sorted(set(int(x) for x in rng.integers(0, n_c, size=w)))
            sparse.append(cols)
            m = 0
            for c in cols:
                m ^= 1 << c
            masks.append(m)
        deps_m = _gf2_nullspace(masks)
        deps_s = _gf2_nullspace([], row_sparse_cols=sparse)
        self.assertGreaterEqual(len(deps_m), 60)
        self.assertGreaterEqual(len(deps_s), 60)
        for ds in (deps_m, deps_s):
            for d in ds:
                acc = 0
                tmp = d
                while tmp:
                    lsb = tmp & -tmp
                    acc ^= masks[lsb.bit_length() - 1]
                    tmp ^= lsb
                self.assertEqual(acc, 0)

    def test_siqs_spsc_hensel_rem_score_2lp_end_to_end(self) -> None:
        # Genuine 180-bit balanced safe-prime-pair semiprime
        def _next_safe(start: int) -> int:
            x = start | 1
            while True:
                if x % 12 == 11 and is_probable_prime(x) and is_probable_prime((x - 1) >> 1):
                    return x
                x += 2

        p = _next_safe((1 << 89) + 23001)
        q = _next_safe((1 << 89) + (1 << 87) + 23009)
        n = p * q
        fac, meta = siqs_factor_spsc(n, lp2_slack_bits=12, time_budget_s=60.0)
        self.assertIsNotNone(fac)
        assert fac is not None
        self.assertEqual(n % fac, 0)
        self.assertEqual({fac, n // fac}, {p, q})
        self.assertEqual(meta.get("method"), "siqs_spsc")
        self.assertEqual(meta.get("sieve_dtype"), "u8")

    def test_zero_static_policy_round23_files(self) -> None:
        pkg_dir = Path(__file__).resolve().parent
        for fname in (
            "native_rust_kernels.py",
            "siqs_engine.py",
            "test_round23_bitlevel_m4ri_hensel.py",
        ):
            rep = audit_zero_static_policy(pkg_dir / fname, {"a": 1.0}, {"a": 2.0})
            self.assertEqual(
                rep["static_uppercase_numeric_globals_found"],
                [],
                f"Zero-static violations in {fname}: {rep}",
            )
            self.assertTrue(rep["passed"], f"Zero-static audit failed on {fname}")


if __name__ == "__main__":
    unittest.main()
