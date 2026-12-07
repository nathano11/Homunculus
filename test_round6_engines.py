"""Comprehensive unit & integration tests for Homonculus Round 6 engines:
  1. `homonculus.inverse_tower_engine` (Bit-sliced Theorems A-H up to n=64 + GF(2) Mobius inversion)
  2. `homonculus.tiered_group_factor` (Zero-Huffman 1-byte SPF + 101^3>10^6 + adaptive 60-bit Tier-1 + read-only interop)
  3. `homonculus.curvature_consolidation` (Exact additive curvature-tree LM + Two-Stage Residual TSQR + 1-byte int8 export + read-only interop)
  4. Strict AST zero-static-uppercase-global audit across all 3 new modules!

Runs cleanly via both `python -m unittest discover -s homonculus -t . -v` and `python -m homonculus.test_round6_engines`.
"""
from __future__ import annotations

from math import isqrt
from pathlib import Path
import sys
import unittest

import numpy as np

sys.dont_write_bytecode = True

from .curvature_consolidation import (
    AdaptiveCurvatureConsolidator,
    dequantize_mlp_1byte,
    load_organism_unified_weights_readonly,
    predict_tanh_mlp,
    quantize_mlp_1byte,
    quantize_mlp_1byte_calibrated,
)
from .inverse_tower_engine import (
    eval_parity_bit,
    invert_full_row_f2,
    solve_inverse_tower,
    verify_inverse_tower_solutions,
)
from .tiered_group_factor import AdaptiveTieredGroupFactor
from .genome import audit_zero_static_policy


def _brute_force_inverse_oracle(n: int, target_sum: int, obs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    mask = (1 << n) - 1
    sols = []
    for u in range(1 << n):
        v = (target_sum - u) & mask
        if u > v:
            continue
        if all(eval_parity_bit(j, u, v, target_sum) == b for j, b in obs):
            sols.append((u, v))
    sols.sort()
    return sols


class TestRound6Engines(unittest.TestCase):
    def test_inverse_tower_exact_vs_oracle_n6_n8_n11(self) -> None:
        rng = np.random.Generator(np.random.PCG64(424242))
        for n in (6, 8, 11):
            N = 1 << n
            mask = N - 1
            for mode in ("random", "high_index_only", "degenerate_u_eq_v", "u_zero", "inconsistent"):
                if mode == "degenerate_u_eq_v":
                    u = int(rng.integers(0, N))
                    v = u
                elif mode == "u_zero":
                    u = 0
                    v = int(rng.integers(1, N))
                else:
                    u = int(rng.integers(0, N))
                    v = int(rng.integers(0, N))
                S = (u + v) & mask
                m = min(32, N >> 1)
                if mode == "high_index_only":
                    js = rng.choice(np.arange(N >> 1, N), size=m, replace=False).tolist()
                else:
                    js = rng.choice(N, size=m, replace=False).tolist()
                obs = [(int(j), eval_parity_bit(int(j), u, v, S)) for j in js]
                if mode == "inconsistent":
                    obs[0] = (obs[0][0], obs[0][1] ^ 1)
                    obs[1] = (obs[1][0], obs[1][1] ^ 1)
                oracle = _brute_force_inverse_oracle(n, S, obs)
                res = solve_inverse_tower(n, S, obs)
                self.assertTrue(res["complete"])
                self.assertEqual(res["solutions"], oracle, f"Mismatch n={n} mode={mode}")
                self.assertTrue(verify_inverse_tower_solutions(n, S, obs, res["solutions"]))

    def test_inverse_tower_high_level_n64_including_both_msb_one(self) -> None:
        rng = np.random.Generator(np.random.PCG64(990064))
        n = 64
        mask = (1 << n) - 1
        msb = 1 << 63
        for force_both_msb in (False, True):
            u = 0
            v = 0
            for b in range(n):
                if int(rng.integers(0, 2)):
                    u |= 1 << b
                if int(rng.integers(0, 2)):
                    v |= 1 << b
            if force_both_msb:
                u |= msb
                v |= msb
            else:
                u |= msb
                v &= ~msb
            S = (u + v) & mask
            chosen = {msb}
            for b in range(n - 1):
                chosen.add(msb | (1 << b))
            obs = [(j, eval_parity_bit(j, u, v, S)) for j in sorted(chosen)]
            res = solve_inverse_tower(n, S, obs, max_solutions=200)
            self.assertTrue(len(res["solutions"]) >= 1)
            self.assertTrue(verify_inverse_tower_solutions(n, S, obs, res["solutions"]))
            if res["complete"]:
                self.assertIn((min(u, v), max(u, v)), res["solutions"])

    def test_full_row_mobius_f2_exact(self) -> None:
        n = 9
        N = 1 << n
        for u, v, flip in ((19, 412, False), (123, 123, False), (0, 277, False), (19, 412, True)):
            S = (u + v) & (N - 1)
            row = [eval_parity_bit(j, u, v, S) for j in range(N)]
            if flip:
                row[7] ^= 1
            got = invert_full_row_f2(n, S, row)
            if flip:
                self.assertEqual(got, [])
            elif u == v:
                self.assertEqual(got, sorted([(u, u), (u ^ (N >> 1), u ^ (N >> 1))]))
            else:
                self.assertEqual(got, [(min(u, v), max(u, v))])

    def test_tiered_group_factor_exhaustive_and_adaptive(self) -> None:
        flat = AdaptiveTieredGroupFactor(domain_max=1000000, use_tier1=False)
        tiered = AdaptiveTieredGroupFactor(domain_max=1000000, use_tier1=True, recompile_every=8)
        self.assertEqual(flat.compile_work["node_count"], 0)
        self.assertEqual(flat.compile_work["spf_table_bytes"], 1001)
        self.assertEqual(flat.compile_work["spf_probes"], 0)

        # Exhaustive exact check over 2..5001 + critical worst-case composites up to 10^6!
        critical = [
            2 * 3 * 5 * 7 * 11 * 13 * 17,
            11 * 13 * 17 * 19,
            17 * 19 * 23 * 29,
            23 * 29 * 31,
            37 * 41 * 43,
            59 * 61 * 67,
            83 * 89 * 97,
            101 * 103,
            991 * 997,
            997 * 997,
            999983,
        ]
        for n in list(range(2, 5002)) + critical:
            r1 = flat.find_factor(n)
            r2 = tiered.find_factor(n)
            self.assertEqual(r1["status"], r2["status"], f"Status mismatch on n={n}")
            if r1["status"] == "factor":
                for r in (r1, r2):
                    d = r["divisor"]
                    self.assertIn(d, flat.prime_set)
                    self.assertLessEqual(d, isqrt(n))
                    self.assertEqual(n % d, 0)
                    self.assertEqual(r["cofactor"], n // d)
            else:
                self.assertEqual(r1["status"], "prime")
                # Independent primality verification
                for p in flat.primes:
                    if p * p > n:
                        break
                    self.assertNotEqual(n % p, 0)

        # Budget=0 honesty
        self.assertEqual(flat.find_factor(77, max_checks=0)["status"], "unresolved")

        # Online adaptive Tier-1 repacking on skewed medium-prime stream (101, 103, 107)
        recompiles_before = tiered.meta["recompiles"]
        for k in range(24):
            p = (101, 103, 107)[k % 3]
            q = 1009 + 6 * k
            while q % 2 == 0 or q % 3 == 0 or q % 5 == 0:
                q += 2
            res = tiered.find_factor(p * q, learn=True)
            self.assertEqual(res["status"], "factor")
        self.assertGreater(tiered.meta["recompiles"], recompiles_before)
        self.assertTrue({101, 103, 107}.issubset(tiered.tier1_primes))

        # Read-only verified interop with GPT's saved group-compact weights if present
        repo_root = Path(__file__).resolve().parents[1]
        saved_gc = repo_root / "organism_unified" / "artifacts" / "group-compact-v1" / "compact.weights.json"
        if saved_gc.exists():
            loaded = AdaptiveTieredGroupFactor.from_group_compact_weights(
                saved_gc,
                expected_sha256="1b6a62b82864bd995cf610dad8556162f8a5f955731da2e68ffb3c57ed2c0503",
                use_tier1=True,
            )
            self.assertEqual(loaded.find_factor(77)["divisor"], 7)
            self.assertEqual(loaded.find_factor(999983)["status"], "prime")

    def test_curvature_consolidation_tsqr_and_1byte_quantization(self) -> None:
        rng = np.random.Generator(np.random.PCG64(777888))
        x = rng.normal(0.0, 1.0, size=(512, 6))
        y = np.column_stack([
            np.sin(x[:, 0]) + 0.5 * x[:, 1] * x[:, 2],
            np.abs(x[:, 2] - x[:, 3]) - 0.3 * x[:, 4],
            np.maximum(x[:, 0], x[:, 5]) + 0.2 * x[:, 1] ** 2,
        ])
        init_w = {
            "encoder": rng.normal(0.0, 0.35, size=(6, 24)),
            "bias": np.zeros(24, dtype=np.float64),
            "head": rng.normal(0.0, 0.2, size=(24, 3)),
            "offset": np.zeros(3, dtype=np.float64),
        }
        init_mse = float(np.mean((predict_tanh_mlp(init_w, x) - y) ** 2))
        cons = AdaptiveCurvatureConsolidator(seed=42)
        fit_w, info = cons.fit_curvature_tree_lm(
            init_w, x, y, n_leaves=64, n_parents=8, sweeps=12, verify_tree_additivity=True
        )
        fit_mse = float(np.mean((predict_tanh_mlp(fit_w, x) - y) ** 2))
        self.assertLess(info["tree_additivity_max_err"], 1e-10)
        self.assertLess(fit_mse, init_mse * 0.1)

        # 1-byte int8 quantization round-trip fidelity (strictly 243 bytes for 6-24-3!)
        q_pkg = quantize_mlp_1byte(fit_w)
        self.assertEqual(q_pkg["weight_bytes_int8"], 243)
        deq_w = dequantize_mlp_1byte(q_pkg)
        q_mse = float(np.mean((predict_tanh_mlp(deq_w, x) - y) ** 2))
        self.assertLess(q_mse, fit_mse * 1.5 + 1e-3)

        # Quantization-aware VarPro head post-calibration (absorbs encoder int8 drift!)
        q_cal = quantize_mlp_1byte_calibrated(fit_w, x, y)
        self.assertEqual(q_cal["weight_bytes_int8"], 243)
        cal_mse = float(np.mean((predict_tanh_mlp(dequantize_mlp_1byte(q_cal), x) - y) ** 2))
        self.assertLessEqual(cal_mse, q_mse + 1e-3)

        # Two-Stage Residual TSQR on rounded joint-corner extrapolation
        pts = []
        while len(pts) < 1024:
            c = rng.uniform(0.0, 1.0, size=(2048, 2))
            pts.extend(c[c[:, 0] + c[:, 1] <= 1.0].tolist())
        u_tr = -10.0 + 20.0 * np.asarray(pts[:1024], dtype=np.float64)
        u_te = -10.0 + 20.0 * rng.uniform(0.75, 1.0, size=(256, 2))
        def f_round(u):
            return np.column_stack([
                np.round(np.abs(u[:, 0] - u[:, 1]), 2),
                np.round(u[:, 0] * u[:, 1], 2),
                np.round(np.maximum(u[:, 0], u[:, 1]) - np.minimum(u[:, 0], u[:, 1]), 2),
            ])
        y_tr, y_te = f_round(u_tr), f_round(u_te)
        def make_feats(u):
            xn = u / 10.0
            x6 = np.zeros((u.shape[0], 6))
            x6[:, :2] = xn
            h = np.tanh(x6 @ init_w["encoder"] + init_w["bias"])
            s = np.column_stack([
                np.ones(u.shape[0]), xn[:, 0], xn[:, 1],
                xn[:, 0] ** 2, xn[:, 0] * xn[:, 1], xn[:, 1] ** 2,
                np.abs(u[:, 0] - u[:, 1]) / 10.0,
            ])
            return h, s
        h_tr, s_tr = make_feats(u_tr)
        h_te, s_te = make_feats(u_te)
        w_h, w_s, tsqr_info = cons.solve_two_stage_residual_tsqr(h_tr, s_tr, y_tr, n_fragments=8)
        pred_te = h_te @ w_h + s_te @ w_s
        max_rel_err = float(np.max(np.abs(pred_te - y_te) / np.maximum(1.0, np.abs(y_te))))
        self.assertLess(max_rel_err, 0.05)
        self.assertLess(tsqr_info["max_abs_tanh_coeff"], 0.1)

        # Read-only verified interop with GPT's organism_unified demo-v1 weights if present
        repo_root = Path(__file__).resolve().parents[1]
        saved_ou = repo_root / "organism_unified" / "artifacts" / "demo-v1" / "factor_profile.weights.json"
        if saved_ou.exists():
            loaded = load_organism_unified_weights_readonly(
                saved_ou,
                expected_sha256="f9180cbc45a07093965f00b1c5e1d7112ed65b5909755db10620aa7550dec014",
            )
            self.assertEqual(loaded["tensors"]["encoder"].shape, (6, 24))
            q_demo = quantize_mlp_1byte(loaded["tensors"])
            self.assertEqual(q_demo["weight_bytes_int8"], 243)

        # Zero-static-global AST audit across ALL 3 new modules!
        hom_dir = Path(__file__).resolve().parent
        for fn in ("inverse_tower_engine.py", "tiered_group_factor.py", "curvature_consolidation.py"):
            rep = audit_zero_static_policy(hom_dir / fn, cons.initial_meta_snapshot, cons.meta)
            self.assertEqual(rep["static_uppercase_numeric_globals_found"], [], f"Static globals found in {fn}")
            self.assertTrue(rep["passed"], f"Zero-static audit failed on {fn}: {rep}")


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestRound6Engines)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
