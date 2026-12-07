"""Round 8 Comprehensive Unit, Adversarial & Zero-Static-Global Tests.

Covers:
  1. Zero-static-global AST audit across all Round 8 modules
  2. Contini Gray-Code SIQS exact factoring on balanced safe-prime semiprimes
  3. Stage-2 BSGS Montgomery XZ ECM on unbalanced 50-bit-factor composites
  4. Packed 4-bit (`int4`, 122 bytes!) quantization + Zero-Data VarPro + Nibble Polish
  5. Theorem I (`solve_inverse_tower_ooo`) exact equivalence & high-band node reduction
  6. Hardened `HomonculusHubCLI` JSONL interface + bool/400-digit/NaN adversarial refusals
  7. Live 1-byte `UnlimitedByteTree` portfolio router (`train_factor_router` + `route_factor`)
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from homonculus.curvature_consolidation import (
    _pack_nibbles_int4,
    _unpack_nibbles_int4,
    dequantize_mlp_4bit,
    load_organism_unified_weights_readonly,
    predict_tanh_mlp,
    quantize_mlp_4bit,
    quantize_mlp_4bit_calibrated,
)
from homonculus.genome import audit_zero_static_policy
from homonculus.hub_cli import HomonculusHubCLI
from homonculus.inverse_tower_engine import (
    eval_parity_bit,
    solve_inverse_tower,
    solve_inverse_tower_ooo,
    verify_inverse_tower_solutions,
)
from homonculus.quadratic_sieve_portfolio import (
    AdaptiveFactorPortfolio,
    is_probable_prime,
    montgomery_ecm,
    pollard_p_minus_1,
    williams_p_plus_1,
)
from homonculus.siqs_engine import montgomery_ecm_stage2, siqs_factor
from homonculus.unified_hub import HomonculusHub


def _next_safe_prime(start: int) -> int:
    p = start | 1
    while True:
        q = (p - 1) >> 1
        if is_probable_prime(p) and is_probable_prime(q):
            return p
        p += 2


def _next_prime(start: int) -> int:
    p = start | 1
    while not is_probable_prime(p):
        p += 2
    return p


class TestRound8Engines(unittest.TestCase):
    def test_zero_static_policy_all_round8_modules(self) -> None:
        base = Path(__file__).resolve().parent
        hub = HomonculusHub(seed=11)
        hub.find_small_factor(91)
        final_meta = {
            "default_factor_budget_s": float(hub.meta["default_factor_budget_s"]),
            "default_lm_sweeps": float(hub.meta["default_lm_sweeps"]),
            "total_calls": float(hub.meta["total_calls"]),
        }
        for fname in (
            "siqs_engine.py",
            "quadratic_sieve_portfolio.py",
            "curvature_consolidation.py",
            "inverse_tower_engine.py",
            "unified_hub.py",
            "hub_cli.py",
        ):
            rep = audit_zero_static_policy(base / fname, hub.initial_meta_snapshot, final_meta)
            self.assertEqual(
                rep["static_uppercase_numeric_globals_found"], [], f"Static global violations in {fname}: {rep}"
            )
            self.assertTrue(rep["passed"], f"Zero-static audit failed on {fname}: {rep}")

    def test_siqs_128bit_safe_prime_exact(self) -> None:
        p = _next_safe_prime((1 << 63) + 1234567)
        q = _next_safe_prime(p + 1000003)
        n = p * q
        self.assertIsNone(pollard_p_minus_1(n, b1=2000, b2=20000))
        self.assertIsNone(williams_p_plus_1(n, b1=2000))

        d, info = siqs_factor(n, time_budget_s=10.0)
        self.assertIsNotNone(d)
        assert d is not None
        self.assertIn(d, (p, q))
        self.assertEqual(n % d, 0)
        self.assertGreaterEqual(info["polys"], 1)

        # Portfolio automatically picks SIQS for >= 112-bit safe primes!
        port = AdaptiveFactorPortfolio()
        res = port.factor_complete(n, time_budget_s=10.0)
        self.assertTrue(res["complete"])
        self.assertEqual(res["factors"], sorted([p, q]))
        self.assertIn("siqs_qs", res["stages_used"])

    def test_ecm_stage2_crushes_50bit_factor(self) -> None:
        p = _next_prime((1 << 49) + 987654321)
        big_q = _next_prime((1 << 96) + 77777)
        n = p * big_q
        # Stage 1 alone fails on these exact 20 curves
        d1 = montgomery_ecm(n, b1=4000, curves=20, seed_offset=10)
        self.assertIsNone(d1)
        # Stage 1 + Stage 2 BSGS finds p cleanly in stage2!
        d2, info = montgomery_ecm_stage2(n, b1=4000, b2=120000, curves=20, seed_offset=10, time_budget_s=8.0)
        self.assertEqual(d2, p)
        self.assertEqual(info["stage"], "stage2")

    def test_int4_nibble_pack_and_demo_v1_zero_data_compression(self) -> None:
        # Exact roundtrip for both even and odd element counts
        for shape in ((6, 24), (24,), (3,), (5, 3)):
            arr = np.arange(-7, -7 + int(np.prod(shape)), dtype=np.int16) % 15 - 7
            arr = arr.reshape(shape).astype(np.int8)
            raw = _pack_nibbles_int4(arr)
            self.assertEqual(len(raw), (arr.size + 1) // 2)
            unpacked = _unpack_nibbles_int4(raw, shape)
            np.testing.assert_array_equal(arr, unpacked)

        w_path = Path(__file__).resolve().parents[1] / "organism_unified" / "artifacts" / "demo-v1" / "factor_profile.weights.json"
        if w_path.exists():
            loaded = load_organism_unified_weights_readonly(
                w_path,
                expected_sha256="f9180cbc45a07093965f00b1c5e1d7112ed65b5909755db10620aa7550dec014",
            )
            w_f64 = loaded["tensors"]
            rng = np.random.Generator(np.random.PCG64(1234))
            x_cal = rng.normal(0.0, 1.0, size=(256, 6))
            x_ev = rng.normal(0.0, 1.0, size=(512, 6))
            y_ref = predict_tanh_mlp(w_f64, x_ev)
            var_ref = float(np.var(y_ref))

            q4_naive = quantize_mlp_4bit(w_f64, mse_optimal_clip=False)
            q4_cal = quantize_mlp_4bit_calibrated(w_f64, x_cal, None, polish_passes=4)
            self.assertEqual(q4_naive["weight_bytes_int4"], 122)
            self.assertEqual(q4_cal["weight_bytes_int4"], 122)

            nmse_naive = float(np.mean((predict_tanh_mlp(dequantize_mlp_4bit(q4_naive), x_ev) - y_ref) ** 2)) / var_ref
            nmse_cal = float(np.mean((predict_tanh_mlp(dequantize_mlp_4bit(q4_cal), x_ev) - y_ref) ** 2)) / var_ref
            self.assertLess(nmse_cal, 0.003)
            self.assertLess(nmse_cal * 3.5, nmse_naive)

    def test_theorem_i_ooo_exactness_and_high_band_pruning(self) -> None:
        rng = np.random.Generator(np.random.PCG64(99))
        for n in (7, 10, 12):
            mask = (1 << n) - 1
            for trial in range(5):
                u = int(rng.integers(0, 1 << n))
                v = u if trial == 0 else int(rng.integers(0, 1 << n))
                s_val = (u + v) & mask
                js = rng.choice(np.arange(1, 1 << n), size=min(16, (1 << n) - 1), replace=False).tolist()
                obs = [(int(j), eval_parity_bit(int(j), u, v, s_val)) for j in js]
                r_ref = solve_inverse_tower(n, s_val, obs)
                for pol in ("lsb", "mcb", "learned"):
                    r_ooo = solve_inverse_tower_ooo(n, s_val, obs, branch_policy=pol)
                    self.assertEqual(r_ooo["solutions"], r_ref["solutions"])
                    self.assertTrue(verify_inverse_tower_solutions(n, s_val, obs, r_ooo["solutions"]))

        # High-band under-constrained SAT trap (n=14, observations only on top 5 bits):
        # Theorem I MCB avoids wasting subtrees on unobserved low bits before pruning high bits!
        n_hi = 14
        mask_hi = (1 << n_hi) - 1
        u_h, v_h = 0b10110_010101010, 0b01101_101010101
        s_h = (u_h + v_h) & mask_hi
        hi_js = [(x << 9) for x in (1, 3, 5, 7, 9, 12, 17, 21, 27)]
        obs_hi = [(j, eval_parity_bit(j, u_h, v_h, s_h)) for j in hi_js]
        r_lsb = solve_inverse_tower(n_hi, s_h, obs_hi)
        r_mcb = solve_inverse_tower_ooo(n_hi, s_h, obs_hi, branch_policy="mcb")
        self.assertEqual(r_lsb["solutions"], r_mcb["solutions"])
        self.assertTrue(verify_inverse_tower_solutions(n_hi, s_h, obs_hi, r_mcb["solutions"]))
        self.assertLess(int(r_mcb["nodes"]), int(r_lsb["nodes"]))

    def test_hardened_cli_and_adversarial_refusals(self) -> None:
        cli = HomonculusHubCLI(seed=1)

        # 1. Valid self_test, factor (large decimal string!), small_factor, invert_tower
        st = cli.handle_request({"op": "self_test"})
        self.assertTrue(st["ok"] and st["factor_ok"] and st["small_ok"] and st["tower_ok"])

        p64 = _next_safe_prime((1 << 47) + 12345)
        q64 = _next_safe_prime(p64 + 10007)
        f_resp = cli.handle_request({"op": "factor", "n": str(p64 * q64), "budget_s": 5.0})
        self.assertTrue(f_resp["ok"] and f_resp["complete"])
        self.assertEqual(f_resp["factors"], sorted([p64, q64]))

        # 2. Skill learning with int4 export & prediction
        rng = np.random.Generator(np.random.PCG64(5))
        x_tr = rng.uniform(-1.0, 1.0, size=(64, 4))
        y_tr = np.stack([np.sin(x_tr[:, 0]) + 0.5 * x_tr[:, 1], x_tr[:, 2] - 0.3 * x_tr[:, 3]], axis=1)
        lr = cli.handle_request({
            "op": "learn_skill", "name": "mini", "x": x_tr.tolist(), "y": y_tr.tolist(),
            "sweeps": 6, "quantize_4bit": True,
        })
        self.assertTrue(lr["ok"])
        self.assertIsNotNone(lr["weight_bytes_int4"])
        pr = cli.handle_request({"op": "predict_skill", "name": "mini", "x": x_tr[:4].tolist(), "precision": "int4"})
        self.assertTrue(pr["ok"])
        self.assertEqual(len(pr["predictions"]), 4)

        # 3. Adversarial refusals: bool != int, 400-digit overflow DoS, NaN/Inf, negative, bad op
        for bad_req in (
            {"op": "factor", "n": True},
            {"op": "factor", "n": "9" * 400},
            {"op": "factor", "n": 10**400},
            {"op": "factor", "n": -15},
            {"op": "small_factor", "n": 1000001},
            {"op": "learn_skill", "name": "nan_bad", "x": [[1.0, float("nan")]], "y": [[1.0]]},
            {"op": "predict_skill", "name": "nonexistent", "x": [[1.0, 2.0]]},
            {"op": "unknown_op"},
        ):
            r_bad = cli.handle_request(bad_req)
            self.assertFalse(r_bad["ok"], f"Adversarial request should fail: {bad_req}")

        # 4. Real subprocess JSONL smoke
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "homonculus.hub_cli", "--json", json.dumps({"op": "self_test"})],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        parsed = json.loads(proc.stdout.strip())
        self.assertTrue(parsed["ok"] and parsed["factor_ok"])

        # Subprocess refusal returns exit code 2!
        proc_bad = subprocess.run(
            [sys.executable, "-B", "-m", "homonculus.hub_cli", "--json", json.dumps({"op": "factor", "n": "9" * 400})],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_bad.returncode, 2)
        self.assertFalse(json.loads(proc_bad.stdout.strip())["ok"])

    def test_1byte_byte_tree_portfolio_router(self) -> None:
        hub = HomonculusHub(seed=3)
        # Small heterogeneous training batch (rho-friendly + p-1 smooth + medium semiprimes)
        samples = [
            1000000007 * 1000000009,
            1000000021 * 1000000033,
            (2 * 3 * 5 * 7 * 11 * 13 * 17 * 19 * 23 * 29 + 1) * 1000003,
            104729 * 104743,
            999983 * 999979,
            10000019 * 10000079,
        ]
        tr = hub.train_factor_router(samples, per_arm_budget_s=0.5)
        self.assertTrue(tr["trained"])
        self.assertGreater(tr["weight_bytes_int8"], 0)

        target = 1000000087 * 1000000093
        res = hub.route_factor(target, time_budget_s=5.0)
        self.assertTrue(res["complete"])
        self.assertEqual(res["factors"], [1000000087, 1000000093])
        self.assertIsNotNone(res["predicted_arm"])


if __name__ == "__main__":
    unittest.main()
