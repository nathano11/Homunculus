"""Round 25 Unit Tests: Zero-Dependency RTX GPU OpenCL-to-SASS JIT Acceleration
for L2-Pinned SIQS (`GpuSiqsSession`: composite-A init + packed u8-in-u32 sieve +
256-thread coalesced 512-bit Hensel filter + 8-way parallel 32-bit SQUFOF 2-LP)
and GDDR7 8-Bit M4RI GF(2) (`gf2_eliminate_u64_m4ri_gpu` + hybrid Rust SGE callback).
"""
from __future__ import annotations

import ctypes
import math
from pathlib import Path
import unittest

import numpy as np

from homonculus.genome import audit_zero_static_policy
from homonculus.gpu_rtx_kernels import GpuSiqsSession, load_gpu_rtx_context
from homonculus.helix_math_bridge import is_probable_prime
from homonculus.native_rust_kernels import load_rust_kernels
from homonculus.siqs_engine import (
    _choose_ks_multiplier,
    _gf2_nullspace,
    _int_to_4u64,
    _int_to_8u64,
    _int_to_i256_4u64,
    _legendre,
    _select_siqs_a,
    _tonelli_shanks,
    siqs_factor_spsc,
    sieve_primes_upto,
)


def _next_safe_prime(start: int) -> int:
    x = start | 1
    rem12 = x % 12
    x += (11 - rem12) % 12
    while True:
        if is_probable_prime((x - 1) >> 1) and is_probable_prime(x):
            return x
        x += 12


class TestRound25RtxGpuSiqsAndGf2(unittest.TestCase):
    def test_gpu_m4ri_gf2_exact_rank_and_nullspace_vs_cpu(self) -> None:
        gpu = load_gpu_rtx_context()
        if gpu is None:
            self.skipTest("No OpenCL GPU device available on this host")
        rust = load_rust_kernels()
        self.assertIsNotNone(rust)
        c_u64_p = ctypes.POINTER(ctypes.c_uint64)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)

        for n_rows, n_cols in ((1200, 1160), (4200, 4120)):
            rng = np.random.Generator(np.random.PCG64(25251 + n_rows))
            nw = (n_cols + 63) >> 6
            cw = (n_rows + 63) >> 6
            mat0 = rng.integers(0, (1 << 63) - 1, size=(n_rows, nw), dtype=np.uint64)
            rem_b = n_cols & 63
            if rem_b:
                mat0[:, -1] &= np.uint64((1 << rem_b) - 1)
            cmat0 = np.zeros((n_rows, cw), dtype=np.uint64)
            ar = np.arange(n_rows, dtype=np.int32)
            cmat0[ar, ar >> 6] = np.uint64(1) << (ar & 63).astype(np.uint64)

            mg = mat0.copy()
            cg = cmat0.copy()
            ug = np.zeros(n_rows, dtype=np.uint8)
            rk_g = gpu.gf2_eliminate_u64_m4ri_gpu(mg, cg, ug, n_cols)

            mc = mat0.copy()
            cc = cmat0.copy()
            uc = np.zeros(n_rows, dtype=np.uint8)
            rk_c = int(
                rust.gf2_eliminate_u64_m4ri(
                    n_rows, n_cols, nw, cw,
                    mc.ctypes.data_as(c_u64_p), cc.ctypes.data_as(c_u64_p), uc.ctypes.data_as(c_u8_p), 8,
                )
            )
            self.assertEqual(rk_g, rk_c, f"Rank mismatch at {n_rows}x{n_cols}")

            zrows = np.flatnonzero((ug == 0) & (~np.any(mg != 0, axis=1)))
            self.assertGreaterEqual(len(zrows), n_rows - rk_g)
            for zr in zrows[:16]:
                acc = np.zeros(nw, dtype=np.uint64)
                cw_r = cg[zr]
                for wi in np.flatnonzero(cw_r):
                    v = int(cw_r[wi])
                    bb = int(wi) << 6
                    while v:
                        lsb = v & -v
                        acc ^= mat0[bb + lsb.bit_length() - 1]
                        v ^= lsb
                self.assertFalse(bool(np.any(acc != 0)), f"Nonzero GPU GF(2) dep at {n_rows}x{n_cols}")

    def test_hybrid_rust_sge_to_gpu_m4ri_callback_exact(self) -> None:
        gpu = load_gpu_rtx_context()
        if gpu is None:
            self.skipTest("No OpenCL GPU device available on this host")
        rng = np.random.Generator(np.random.PCG64(25252))
        n_rows, n_cols = 9000, 8920
        rows: list[list[int]] = []
        for _ in range(n_rows):
            w = int(rng.integers(14, 22))
            c_small = rng.integers(0, 600, size=w // 2).tolist()
            c_mid = rng.integers(600, n_cols, size=w - w // 2).tolist()
            rows.append(sorted(set(c_small + c_mid)))
        deps = _gf2_nullspace([], row_sparse_cols=rows, use_gpu=True)
        self.assertGreater(len(deps), 0)
        for dm in deps[:16]:
            par: set[int] = set()
            tmp = dm
            while tmp:
                lsb = tmp & -tmp
                par.symmetric_difference_update(rows[lsb.bit_length() - 1])
                tmp ^= lsb
            self.assertEqual(par, set(), "Nonzero GF(2) XOR in hybrid Rust SGE -> GPU M4RI!")

    def test_gpu_siqs_session_bit_exact_raw_hits_and_relations_vs_cpu(self) -> None:
        gpu = load_gpu_rtx_context()
        if gpu is None:
            self.skipTest("No OpenCL GPU device available on this host")
        rust = load_rust_kernels()
        self.assertIsNotNone(rust)
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_u64_p = ctypes.POINTER(ctypes.c_uint64)

        p = _next_safe_prime((1 << 111) + 25011)
        q = _next_safe_prime((1 << 111) + (1 << 109) + 25031)
        n = p * q
        kn = _choose_ks_multiplier(n) * n
        b_bound, half_m, lp_mult, sf = 165000, 196608, 180, 9
        sieve_len = 2 * half_m
        fb_primes, fb_roots, elig_a = [], [], []
        for pr in sieve_primes_upto(b_bound):
            if pr == 2:
                fb_primes.append(2)
                fb_roots.append(kn & 1)
                continue
            if kn % pr == 0:
                fb_primes.append(pr)
                fb_roots.append(0)
            elif _legendre(kn, pr) == 1:
                idx = len(fb_primes)
                fb_primes.append(pr)
                fb_roots.append(_tonelli_shanks(kn, pr))
                if pr >= 29:
                    elig_a.append(idx)
        fb_len = len(fb_primes)
        lp_bound = min(b_bound * lp_mult, b_bound * b_bound - 1)
        lp2_prime_cap = min(lp_bound, b_bound * 160, b_bound * b_bound - 1)
        lp2_bound = min(lp2_prime_cap * lp2_prime_cap, (1 << 63) - 1)
        reg_mask = np.array([(pr > 2 and (kn % pr != 0)) for pr in fb_primes], dtype=bool)
        max_sp = max((fb_primes[i] for i in range(fb_len) if not reg_mask[i]), default=2)
        tiny_skip = max(2, max_sp)
        base_idx = np.flatnonzero(reg_mask & (np.asarray(fb_primes, dtype=np.int32) > tiny_skip))
        acc_m = sum(((2.0 if (pr > 2 and kn % pr != 0) else 1.0) * math.log2(pr)) / pr for pr in fb_primes if pr <= tiny_skip)
        thresh_u8 = max(8, min(250, int(round(math.log2(half_m) + 0.5 * math.log2(kn) - 0.5 - (math.log2(lp_bound) + 1.625) - acc_m)) - 16))
        a_target = math.isqrt(2 * kn) // half_m
        n_gray = 1 << (sf - 1)

        p_all32 = np.asarray(fb_primes, dtype=np.int32)
        r_all32 = np.asarray(fb_roots, dtype=np.int32)
        w_allu8 = np.clip(np.round(np.log2(np.maximum(2, p_all32))), 1, 255).astype(np.uint8)
        hm_all32 = (half_m % p_all32.astype(np.int64)).astype(np.int32)
        inv_p_all = np.empty(fb_len, dtype=np.uint64)
        hensel_p_all = np.empty(fb_len, dtype=np.uint64)
        rust.siqs_precompute_div_tables(
            fb_len, p_all32.ctypes.data_as(c_i32_p), inv_p_all.ctypes.data_as(c_u64_p), hensel_p_all.ctypes.data_as(c_u64_p)
        )
        kn_limbs = np.asarray(_int_to_8u64(kn), dtype=np.uint64)
        tiny_odd = [pr for pr in fb_primes if 2 < pr <= tiny_skip]
        tiny_odd_i32 = np.ascontiguousarray(np.asarray(tiny_odd, dtype=np.int32))
        tiny_odd_pairs = np.empty(len(tiny_odd) * 2, dtype=np.uint64)
        for j, pr in enumerate(tiny_odd):
            tiny_odd_pairs[2 * j] = pr
            tiny_odd_pairs[2 * j + 1] = pow(pr, -1, 1 << 64)

        rng = np.random.Generator(np.random.PCG64(25253))
        sel = _select_siqs_a(a_target, fb_primes, elig_a, sf, rng, set())
        self.assertIsNotNone(sel)
        assert sel is not None
        a_val, a_fb_idx = sel
        b_terms = []
        for idx_q in a_fb_idx:
            qv = fb_primes[idx_q]
            adq = a_val // qv
            gam = (fb_roots[idx_q] * pow(adq % qv, -1, qv)) % qv
            if gam > (qv >> 1):
                gam -= qv
            b_terms.append(adq * gam)
        b0 = sum(b_terms)
        a_limbs = np.asarray(_int_to_4u64(a_val), dtype=np.uint64)
        b0_limbs = np.asarray(_int_to_4u64(b0), dtype=np.uint64)
        b0_sign = -1 if b0 < 0 else 1
        tb_signs = np.array([-1 if 2 * bt < 0 else 1 for bt in b_terms[1:]], dtype=np.int32)
        tb_limbs = np.concatenate([np.asarray(_int_to_4u64(2 * bt), dtype=np.uint64) for bt in b_terms[1:]])
        b_terms_i256 = np.concatenate([np.asarray(_int_to_i256_4u64(bt), dtype=np.uint64) for bt in b_terms])
        a_primes_i32 = np.asarray([fb_primes[idx_q] for idx_q in a_fb_idx], dtype=np.int32)
        a_p_pairs = np.empty(sf * 2, dtype=np.uint64)
        for j, qa in enumerate(a_primes_i32.tolist()):
            a_p_pairs[2 * j] = qa
            a_p_pairs[2 * j + 1] = pow(qa, -1, 1 << 64)

        # CPU reference
        act_mask = reg_mask & (np.asarray(fb_primes, dtype=np.int32) > tiny_skip)
        for idx_q in a_fb_idx:
            act_mask[idx_q] = False
        act_idx = np.flatnonzero(act_mask)
        p_sv = np.ascontiguousarray(p_all32[act_idx])
        r_sv = np.ascontiguousarray(r_all32[act_idx])
        hm_sv = np.ascontiguousarray(hm_all32[act_idx])
        w_sv = np.ascontiguousarray(w_allu8[act_idx])
        inv_sv = np.ascontiguousarray(inv_p_all[act_idx])
        hen_sv = np.ascontiguousarray(hensel_p_all[act_idx])
        ns_cpu = int(np.searchsorted(p_sv, 32768))
        s1_c = np.empty(p_sv.size, dtype=np.int32)
        s2_c = np.empty(p_sv.size, dtype=np.int32)
        b2_c = np.empty((sf - 1) * p_sv.size, dtype=np.int32)
        rust.siqs_init_a_poly_i32(
            p_sv.size, sf, a_limbs.ctypes.data_as(c_u64_p), b0_sign, b0_limbs.ctypes.data_as(c_u64_p),
            tb_signs.ctypes.data_as(c_i32_p), tb_limbs.ctypes.data_as(c_u64_p),
            p_sv.ctypes.data_as(c_i32_p), r_sv.ctypes.data_as(c_i32_p), hm_sv.ctypes.data_as(c_i32_p),
            s1_c.ctypes.data_as(c_i32_p), s2_c.ctypes.data_as(c_i32_p), b2_c.ctypes.data_as(c_i32_p),
        )
        pool = rust.siqs_l2_pool_create(8, sieve_len, fb_len)
        max_h = 65536
        cp_poly = np.empty(max_h, dtype=np.int32)
        cp_pos = np.empty(max_h, dtype=np.int32)
        cp_l1 = np.empty(max_h, dtype=np.uint64)
        cp_l2 = np.empty(max_h, dtype=np.uint64)
        cp_nd = np.empty(max_h, dtype=np.int32)
        cp_dv = np.empty((max_h, 45), dtype=np.int32)
        raw_c = ctypes.c_size_t(0)
        try:
            nc = int(
                rust.siqs_l2_pool_run_rel_filter(
                    pool, n_gray, sf, sieve_len, half_m, thresh_u8, p_sv.size, ns_cpu,
                    p_sv.ctypes.data_as(c_i32_p), w_sv.ctypes.data_as(c_u8_p),
                    s1_c.ctypes.data_as(c_i32_p), s2_c.ctypes.data_as(c_i32_p), b2_c.ctypes.data_as(c_i32_p),
                    inv_sv.ctypes.data_as(c_u64_p), hen_sv.ctypes.data_as(c_u64_p),
                    a_limbs.ctypes.data_as(c_u64_p), kn_limbs.ctypes.data_as(c_u64_p), b_terms_i256.ctypes.data_as(c_u64_p),
                    sf, a_primes_i32.ctypes.data_as(c_i32_p), tiny_odd_i32.size, tiny_odd_i32.ctypes.data_as(c_i32_p),
                    b_bound, lp_bound, lp2_bound, lp2_prime_cap, 1,
                    cp_poly.ctypes.data_as(c_i32_p), cp_pos.ctypes.data_as(c_i32_p),
                    cp_l1.ctypes.data_as(c_u64_p), cp_l2.ctypes.data_as(c_u64_p),
                    cp_nd.ctypes.data_as(c_i32_p), cp_dv.ctypes.data_as(c_i32_p),
                    ctypes.byref(raw_c), max_h,
                )
            )
        finally:
            rust.siqs_l2_pool_destroy(pool)

        sess = GpuSiqsSession(
            gpu, sieve_len=sieve_len, half_m=half_m, thresh_u8=thresh_u8, s_factors=sf,
            p_sv_base=np.ascontiguousarray(p_all32[base_idx]), r_sv_base=np.ascontiguousarray(r_all32[base_idx]),
            hm_sv_base=np.ascontiguousarray(hm_all32[base_idx]), w_sv_base=np.ascontiguousarray(w_allu8[base_idx]),
            inv_p_base=np.ascontiguousarray(inv_p_all[base_idx]), hensel_p_base=np.ascontiguousarray(hensel_p_all[base_idx]),
            kn_limbs=kn_limbs, tiny_odd_pairs=tiny_odd_pairs,
            b_bound=b_bound, lp_bound=lp_bound, lp2_bound=lp2_bound, lp2_prime_cap=lp2_prime_cap,
            enable_2lp=True, max_rels=max_h,
        )
        gp_poly = np.empty(max_h, dtype=np.int32)
        gp_pos = np.empty(max_h, dtype=np.int32)
        gp_l1 = np.empty(max_h, dtype=np.uint64)
        gp_l2 = np.empty(max_h, dtype=np.uint64)
        gp_nd = np.empty(max_h, dtype=np.int32)
        gp_dv = np.empty((max_h, 45), dtype=np.int32)
        try:
            ng, raw_g = sess.run_a_batch(
                n_gray=n_gray, a_limbs=a_limbs, b0_sign=b0_sign, b0_limbs=b0_limbs,
                tb_signs=tb_signs, tb_limbs=tb_limbs, b_terms_i256=b_terms_i256,
                a_primes_i32=a_primes_i32, a_p_pairs=a_p_pairs,
                out_poly=gp_poly, out_pos=gp_pos, out_l1=gp_l1, out_l2=gp_l2, out_ndivs=gp_nd, out_divs=gp_dv,
            )
        finally:
            sess.close()

        self.assertGreater(raw_g, 100)
        self.assertEqual(raw_g, int(raw_c.value), "GPU raw sieve hit count mismatch vs CPU!")
        self.assertEqual(ng, nc, "GPU verified relation count mismatch vs CPU!")
        cpu_set = set((int(cp_poly[i]), int(cp_pos[i]), int(cp_l1[i]), int(cp_l2[i])) for i in range(nc))
        gpu_set = set((int(gp_poly[i]), int(gp_pos[i]), int(gp_l1[i]), int(gp_l2[i])) for i in range(ng))
        self.assertEqual(gpu_set, cpu_set)

    def test_siqs_factor_spsc_gpu_and_cpu_parity_224b(self) -> None:
        gpu = load_gpu_rtx_context()
        if gpu is None:
            self.skipTest("No OpenCL GPU device available on this host")
        p = _next_safe_prime((1 << 111) + 25501)
        q = _next_safe_prime((1 << 111) + (1 << 109) + 25507)
        n = p * q

        fac_g, meta_g = siqs_factor_spsc(n, use_gpu=True, time_budget_s=90.0)
        self.assertIsNotNone(fac_g)
        assert fac_g is not None
        self.assertEqual({fac_g, n // fac_g}, {p, q})
        self.assertEqual(meta_g.get("method"), "siqs_spsc")
        self.assertEqual(meta_g.get("backend"), "rtx_gpu")

        fac_c, meta_c = siqs_factor_spsc(n, use_gpu=False, time_budget_s=90.0)
        self.assertIsNotNone(fac_c)
        assert fac_c is not None
        self.assertEqual({fac_c, n // fac_c}, {p, q})
        self.assertEqual(meta_c.get("backend"), "rust_cpu")

    def test_zero_static_policy_round25_files(self) -> None:
        pkg_dir = Path(__file__).resolve().parent
        for fname in (
            "gpu_rtx_kernels.py",
            "native_rust_kernels.py",
            "siqs_engine.py",
            "test_round25_rtx5090_gpu_siqs_gf2.py",
        ):
            rep = audit_zero_static_policy(pkg_dir / fname, {"a": 1.0}, {"a": 2.0})
            self.assertEqual(rep["static_uppercase_numeric_globals_found"], [], f"Static global in {fname}")
            self.assertTrue(rep["passed"], f"Zero-static audit failed on {fname}")


if __name__ == "__main__":
    unittest.main()
