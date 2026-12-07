"""Round 22 — Unit, Bit-Exactness, Live Cosmic-Ray Recovery & Zero-Static AST Tests for:
  1. Cache-Line Perfection in Rust (`#[repr(align(64))]` + `_mm_prefetch` + AVX2 32-lane scan bit-exactness),
  2. Lock-Free SPSC Multi-Threaded Gray-Code SIQS (`siqs_init_a_poly_i32`, `siqs_sieve_gray_batch_spsc_divs`,
     half-footprint L3-resident `siqs_sieve_gray_batch_spsc_u8_divs`, and end-to-end `siqs_factor_spsc`),
  3. Rolling SSE4.2 CRC32C Background IBDWT Watchdog (live 2-cosmic-ray fault injection & automatic rollback),
  4. Zero-Static AST Policy Audit across all Round 22 touched modules.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
import unittest

import numpy as np

from homonculus.genome import audit_zero_static_policy
from homonculus.helix_math_bridge import (
    ibdwt_watchdog_fault_injection_test,
    is_probable_prime,
    mersenne_certificate,
    verify_ecpp_certificate,
)
from homonculus.native_rust_kernels import load_rust_kernels
from homonculus.siqs_engine import siqs_factor_spsc
from homonculus.tiered_group_factor import sieve_primes_upto


def _next_safe_prime(start: int) -> int:
    x = start | 1
    while True:
        if x % 12 == 11 and is_probable_prime(x) and is_probable_prime((x - 1) >> 1):
            return x
        x += 2


class TestRound22CacheSpscWatchdog(unittest.TestCase):
    def test_01_cache_aligned_prefetch_avx2_bit_exact_vs_v1(self) -> None:
        """Verify Round 22 `#[repr(align(64))]` + `_mm_prefetch` + AVX2 scan is 100% bit-identical to v1."""
        lib = load_rust_kernels()
        if lib is None:
            self.skipTest("Native Rust kernels unavailable on this platform")
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_i16_p = ctypes.POINTER(ctypes.c_int16)

        primes = np.asarray([p for p in sieve_primes_upto(45000) if p > 29][::2], dtype=np.int32)
        weights = np.round(np.log2(primes) * 16.0).astype(np.int16)
        rng = np.random.default_rng(2201)
        s1 = (rng.integers(0, 1 << 28, size=primes.size) % primes).astype(np.int32)
        s2 = (rng.integers(0, 1 << 28, size=primes.size) % primes).astype(np.int32)
        slen = 131072
        n_sm = int(np.searchsorted(primes, 16384))
        thresh = 520

        cur1 = np.empty(n_sm, dtype=np.int32)
        cur2 = np.empty(n_sm, dtype=np.int32)
        sv1 = np.empty(slen, dtype=np.int16)
        sv2 = np.empty(slen, dtype=np.int16)
        h1 = np.empty(32768, dtype=np.int32)
        h2 = np.empty(32768, dtype=np.int32)

        nh1 = int(
            lib.siqs_sieve_tile_i16_v1(
                slen, thresh, primes.size, n_sm,
                primes.ctypes.data_as(c_i32_p), weights.ctypes.data_as(c_i16_p),
                s1.ctypes.data_as(c_i32_p), s2.ctypes.data_as(c_i32_p),
                cur1.ctypes.data_as(c_i32_p), cur2.ctypes.data_as(c_i32_p),
                sv1.ctypes.data_as(c_i16_p), h1.ctypes.data_as(c_i32_p), h1.size,
            )
        )
        nh2 = int(
            lib.siqs_sieve_tile_i16_nocopy(
                slen, thresh, primes.size, n_sm,
                primes.ctypes.data_as(c_i32_p), weights.ctypes.data_as(c_i16_p),
                s1.ctypes.data_as(c_i32_p), s2.ctypes.data_as(c_i32_p),
                cur1.ctypes.data_as(c_i32_p), cur2.ctypes.data_as(c_i32_p),
                sv2.ctypes.data_as(c_i16_p), h2.ctypes.data_as(c_i32_p), h2.size,
            )
        )
        self.assertGreater(nh1, 0)
        self.assertEqual(nh1, nh2)
        self.assertTrue(np.array_equal(sv1, sv2))
        self.assertTrue(np.array_equal(h1[:nh1], h2[:nh2]))

    def test_02_lock_free_spsc_and_native_init_exactness(self) -> None:
        """Verify 4-limb `siqs_init_a_poly_i32` + lock-free SPSC `i16`/`u8` exactness across threads."""
        lib = load_rust_kernels()
        if lib is None:
            self.skipTest("Native Rust kernels unavailable on this platform")
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_i16_p = ctypes.POINTER(ctypes.c_int16)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_u64_p = ctypes.POINTER(ctypes.c_uint64)

        rng = np.random.default_rng(2202)
        all_p = [p for p in sieve_primes_upto(40000) if p > 53]
        a_qs = all_p[20:28]
        a_set = set(a_qs)
        raw_p = [p for p in all_p if p not in a_set][:2500]
        n_act = len(raw_p)
        p_arr = np.asarray(raw_p, dtype=np.int32)
        r_arr = np.asarray([int(rng.integers(1, p)) for p in raw_p], dtype=np.int32)
        half_m = 65536
        hm_arr = np.asarray([half_m % p for p in raw_p], dtype=np.int32)

        a_val = 1
        for q in a_qs:
            a_val *= q
        s_f = len(a_qs)
        b_terms = [(a_val // a_qs[j]) * (1 if j % 2 == 0 else -1) * (101 + 17 * j) for j in range(s_f)]
        b0 = sum(b_terms)

        def to_4u64(val: int) -> list[int]:
            v = abs(val)
            return [v & ((1 << 64) - 1), (v >> 64) & ((1 << 64) - 1), (v >> 128) & ((1 << 64) - 1), (v >> 192) & ((1 << 64) - 1)]

        a_l = np.asarray(to_4u64(a_val), dtype=np.uint64)
        b0_l = np.asarray(to_4u64(b0), dtype=np.uint64)
        tb_s = np.asarray([-1 if b_terms[j] < 0 else 1 for j in range(1, s_f)], dtype=np.int32)
        tb_l = np.asarray([to_4u64(2 * b_terms[j]) for j in range(1, s_f)], dtype=np.uint64).ravel()

        s1_r = np.empty(n_act, dtype=np.int32)
        s2_r = np.empty(n_act, dtype=np.int32)
        bi_r = np.empty((s_f - 1, n_act), dtype=np.int32)
        lib.siqs_init_a_poly_i32(
            n_act, s_f, a_l.ctypes.data_as(c_u64_p), (-1 if b0 < 0 else 1), b0_l.ctypes.data_as(c_u64_p),
            tb_s.ctypes.data_as(c_i32_p), tb_l.ctypes.data_as(c_u64_p),
            p_arr.ctypes.data_as(c_i32_p), r_arr.ctypes.data_as(c_i32_p), hm_arr.ctypes.data_as(c_i32_p),
            s1_r.ctypes.data_as(c_i32_p), s2_r.ctypes.data_as(c_i32_p), bi_r.ctypes.data_as(c_i32_p),
        )

        p64 = p_arr.astype(np.int64)
        a_inv = np.asarray([pow(a_val % p, -1, p) for p in raw_p], dtype=np.int64)
        b0_m = np.asarray([b0 % p for p in raw_p], dtype=np.int64)
        s1_py = ((((r_arr.astype(np.int64) - b0_m) * a_inv) + hm_arr) % p64).astype(np.int32)
        s2_py = ((((-r_arr.astype(np.int64) - b0_m) * a_inv) + hm_arr) % p64).astype(np.int32)
        self.assertTrue(np.array_equal(s1_r, s1_py))
        self.assertTrue(np.array_equal(s2_r, s2_py))

        w16 = np.round(np.log2(p_arr) * 16.0).astype(np.int16)
        wu8 = np.clip(np.round(np.log2(p_arr)), 1, 255).astype(np.uint8)
        n_gray = 1 << (s_f - 1)
        slen = 131072
        ns = int(np.searchsorted(p_arr, 16384))
        max_h = 32768
        op = np.empty(max_h, dtype=np.int32)
        ox = np.empty(max_h, dtype=np.int32)
        on = np.empty(max_h, dtype=np.int32)
        od = np.empty((max_h, 45), dtype=np.int32)

        ref16 = None
        refu8 = None
        for nt in (1, 4, 8):
            nh16 = int(
                lib.siqs_sieve_gray_batch_spsc_divs(
                    n_gray, s_f, nt, slen, 1120, n_act, ns,
                    p_arr.ctypes.data_as(c_i32_p), w16.ctypes.data_as(c_i16_p),
                    s1_r.ctypes.data_as(c_i32_p), s2_r.ctypes.data_as(c_i32_p), bi_r.ctypes.data_as(c_i32_p),
                    op.ctypes.data_as(c_i32_p), ox.ctypes.data_as(c_i32_p),
                    on.ctypes.data_as(c_i32_p), od.ctypes.data_as(c_i32_p), max_h,
                )
            )
            self.assertLess(nh16, max_h)
            cur16 = sorted(
                (int(op[k]), int(ox[k]), tuple(od[k, : int(on[k])].tolist())) for k in range(nh16)
            )
            if ref16 is None:
                ref16 = cur16
                self.assertGreater(len(ref16), 20)
            self.assertEqual(cur16, ref16)

            nhu8 = int(
                lib.siqs_sieve_gray_batch_spsc_u8_divs(
                    n_gray, s_f, nt, slen, 70, n_act, ns,
                    p_arr.ctypes.data_as(c_i32_p), wu8.ctypes.data_as(c_u8_p),
                    s1_r.ctypes.data_as(c_i32_p), s2_r.ctypes.data_as(c_i32_p), bi_r.ctypes.data_as(c_i32_p),
                    op.ctypes.data_as(c_i32_p), ox.ctypes.data_as(c_i32_p),
                    on.ctypes.data_as(c_i32_p), od.ctypes.data_as(c_i32_p), max_h,
                )
            )
            self.assertLess(nhu8, max_h)
            curu8 = sorted(
                (int(op[k]), int(ox[k]), tuple(od[k, : int(on[k])].tolist())) for k in range(nhu8)
            )
            if refu8 is None:
                refu8 = curu8
                self.assertGreater(len(refu8), 20)
            self.assertEqual(curu8, refu8)

    def test_03_siqs_factor_spsc_i16_and_u8_safe_prime_pair(self) -> None:
        """Verify end-to-end single-process lock-free SPSC SIQS factors 152-bit safe-prime semiprime."""
        p = _next_safe_prime((1 << 75) + (1 << 73) + 2201)
        q = _next_safe_prime((1 << 75) + (1 << 74) + 2209)
        n = p * q
        for use_u8 in (False, True):
            fac, info = siqs_factor_spsc(n, use_u8=use_u8, time_budget_s=30.0)
            self.assertIsNotNone(fac, f"siqs_factor_spsc(use_u8={use_u8}) failed: {info}")
            assert fac is not None
            self.assertTrue(1 < fac < n and n % fac == 0)
            self.assertEqual(sorted((fac, n // fac)), sorted((p, q)))
            self.assertEqual(info["method"], "siqs_spsc")

    def test_04_ibdwt_rolling_crc32c_watchdog_live_fault_recovery(self) -> None:
        """Verify Rolling SSE4.2 CRC32C Watchdog catches & recovers from 2 injected RAM bit-flips on M44497."""
        lib = load_rust_kernels()
        if lib is None:
            self.skipTest("Native Rust kernels unavailable on this platform")
        fi = ibdwt_watchdog_fault_injection_test(44497)
        self.assertTrue(fi["clean_off"]["prime"])
        self.assertTrue(fi["clean_watchdog_on"]["prime"])
        self.assertEqual(fi["clean_watchdog_on"]["watchdog_rollbacks"], 0)
        self.assertGreater(fi["clean_watchdog_on"]["watchdog_sweeps"], 0)
        self.assertTrue(fi["fault_injected_unprotected"]["aborted_or_wrong"])
        self.assertTrue(fi["fault_injected_watchdog_recovered"]["prime"])
        self.assertEqual(fi["fault_injected_watchdog_recovered"]["watchdog_rollbacks"], 2)
        self.assertEqual(
            fi["fault_injected_watchdog_recovered"]["max_round_err"],
            fi["clean_off"]["max_round_err"],
        )

        cert = mersenne_certificate(44497)
        self.assertTrue(cert["proven"])
        self.assertTrue(cert["steps"][0]["watchdog_enabled"])
        self.assertEqual(cert["steps"][0]["watchdog_rollbacks"], 0)
        self.assertTrue(verify_ecpp_certificate((1 << 44497) - 1, cert))

    def test_05_zero_static_ast_policy_round22(self) -> None:
        """Verify zero static uppercase numeric globals across all Round 22 touched modules."""
        pkg_dir = Path(__file__).resolve().parent
        for mod_name in (
            "native_rust_kernels.py",
            "siqs_engine.py",
            "helix_math_bridge.py",
            "test_round22_cache_spsc_watchdog.py",
        ):
            rep = audit_zero_static_policy(pkg_dir / mod_name, {"a": 1.0}, {"a": 2.0})
            self.assertEqual(rep["static_uppercase_numeric_globals_found"], [], f"Static global in {mod_name}")
            self.assertTrue(rep["passed"], f"Zero-static audit failed on {mod_name}")


if __name__ == "__main__":
    unittest.main()
