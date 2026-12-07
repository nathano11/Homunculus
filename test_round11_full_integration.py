"""Round 11 Full-Stack Integration Tests:
  1. 26-Discriminant Recursive ECPP + Pocklington + Morrison on BOTH 100-bit safe primes,
     M127 (127-bit), and a 144-bit (44-digit) prime — all independently verified!
  2. End-to-end `HomonculusHub.factor_and_prove` (SIQS + ECPP proof certificates for every factor)
  3. End-to-end `entropic_learn_skill_4bit` -> `int4` prediction -> `coppersmith_factor` LLL snap!
  4. All 5 new `HomonculusHubCLI` JSONL ops + adversarial refusals + zero-static AST audit.
"""
from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from homonculus.genome import audit_zero_static_policy
from homonculus.helix_math_bridge import verify_ecpp_certificate
from homonculus.hub_cli import HomonculusHubCLI
from homonculus.quadratic_sieve_portfolio import is_probable_prime
from homonculus.unified_hub import HomonculusHub


def _next_prime(start: int) -> int:
    p = start | 1
    while not is_probable_prime(p):
        p += 2
    return p


def _next_safe_prime(start: int) -> int:
    p = start | 1
    while not (is_probable_prime(p) and is_probable_prime((p - 1) >> 1)):
        p += 2
    return p


class TestRound11FullIntegration(unittest.TestCase):
    def test_26disc_ecpp_proves_both_100b_safe_primes_m127_and_144b(self) -> None:
        hub = HomonculusHub(seed=11)
        for p in (
            633825300114114700748352858659,         # Round 8 100-bit safe p
            633825300114114700748353858799,         # Round 8 100-bit safe q (q == 11 mod 12!)
            (1 << 127) - 1,                         # M127 (127-bit Mersenne prime)
            _next_prime((1 << 143) + 20261206),     # 144-bit (44-digit) prime
        ):
            cert = hub.prove_prime(p, time_budget_s=12.0)
            self.assertTrue(cert["proven"], f"Failed to prove {p}: {cert}")
            self.assertTrue(cert["certificate_verified"])
            self.assertTrue(verify_ecpp_certificate(p, cert))

    def test_hub_factor_and_prove_132bit_safe_prime_semiprime(self) -> None:
        hub = HomonculusHub(seed=17)
        p66 = _next_safe_prime((1 << 65) + 123456)
        q66 = _next_safe_prime(p66 + 100003)
        n = p66 * q66
        res = hub.factor_and_prove(n, time_budget_s=15.0)
        self.assertTrue(res["complete"])
        self.assertTrue(res["all_factors_ecpp_proven"])
        self.assertEqual(res["factors"], sorted([p66, q66]))
        self.assertEqual(len(res["primality_certificates"]), 2)
        for fac, cert in zip(res["factors"], res["primality_certificates"]):
            self.assertTrue(verify_ecpp_certificate(fac, cert))

    def test_neural_4bit_to_coppersmith_lll_bridge(self) -> None:
        hub = HomonculusHub(seed=2026)
        rng = np.random.Generator(np.random.PCG64(77))
        x_tr = rng.uniform(-1.0, 1.0, size=(256, 6))
        y_tr = (0.45 * np.sin(1.6 * x_tr[:, 0]) + 0.3 * x_tr[:, 1] * x_tr[:, 2])[:, None]
        rec = hub.entropic_learn_skill_4bit("bridge_122b", x_tr, y_tr, sweeps=10)
        self.assertLess(rec["train_mse_int4"], 0.015)

        x_te = np.array([[0.35, -0.4, 0.7, 0.1, -0.2, 0.5]], dtype=np.float64)
        true_delta = float(0.45 * np.sin(1.6 * x_te[0, 0]) + 0.3 * x_te[0, 1] * x_te[0, 2])
        pred_delta = float(hub.predict_skill("bridge_122b", x_te, precision="int4")[0, 0])

        base_p = (1 << 39) + 12345678
        p_true = _next_prime(base_p + int(round(true_delta * 300000)))
        q_true = _next_prime(base_p + 45678901)
        p_tilde = base_p + int(round(pred_delta * 300000))
        cop = hub.coppersmith_factor(p_true * q_true, p_tilde, x_bound=25000)
        self.assertTrue(cop["found"])
        self.assertEqual(cop["p"], p_true)
        self.assertEqual(cop["q"], q_true)

    def test_cli_round11_ops_and_zero_static_audit(self) -> None:
        cli = HomonculusHubCLI(seed=2)
        p66 = _next_safe_prime((1 << 65) + 55555)
        q66 = _next_safe_prime(p66 + 88889)

        # 1. prove_prime via CLI (100-bit safe q as decimal string!)
        pr = cli.handle_request({"op": "prove_prime", "n": "633825300114114700748353858799", "budget_s": 8.0})
        self.assertTrue(pr["ok"] and pr["proven"] and pr["certificate_verified"])

        # 2. factor_and_prove via CLI
        fp = cli.handle_request({"op": "factor_and_prove", "n": str(p66 * q66), "budget_s": 12.0})
        self.assertTrue(fp["ok"] and fp["complete"] and fp["all_factors_ecpp_proven"])
        self.assertEqual(fp["factors"], [str(p66), str(q66)])

        # 3. coppersmith_factor via CLI
        p40 = _next_prime((1 << 39) + 777777)
        q40 = _next_prime((1 << 39) + 9999999)
        cp = cli.handle_request({"op": "coppersmith_factor", "n": str(p40 * q40), "p_tilde": str(p40 - 11111), "x_bound": 20000})
        self.assertTrue(cp["ok"] and cp["found"])
        self.assertEqual(cp["p"], p40)

        # 4. dyadic_cube via CLI
        dc = cli.handle_request({"op": "dyadic_cube", "n": 20261205, "rotation": 5})
        self.assertTrue(dc["ok"])
        self.assertEqual(dc["diagonal_distinct_positions"], 37)
        self.assertEqual(dc["tetrahedra_count"], 16)
        self.assertEqual(dc["native_wheel_cycle_length"], 64)

        # 5. entropic_learn_skill via CLI + adversarial bool/400-digit refusals
        rng = np.random.Generator(np.random.PCG64(3))
        x = rng.uniform(-1.0, 1.0, size=(64, 4))
        y = np.sin(x[:, :1]) + 0.3 * x[:, 1:2]
        el = cli.handle_request({"op": "entropic_learn_skill", "name": "e1", "x": x.tolist(), "y": y.tolist(), "sweeps": 6})
        self.assertTrue(el["ok"] and el["weight_bytes_int4"] > 0)

        self.assertFalse(cli.handle_request({"op": "prove_prime", "n": True})["ok"])
        self.assertFalse(cli.handle_request({"op": "factor_and_prove", "n": "9" * 400})["ok"])

        # 6. Zero-static AST audit across modified modules
        hom_dir = Path(__file__).resolve().parent
        final_meta = {
            "default_factor_budget_s": float(cli.hub.meta["default_factor_budget_s"]),
            "default_lm_sweeps": float(cli.hub.meta["default_lm_sweeps"]),
            "total_calls": float(cli.hub.meta["total_calls"]),
        }
        for fn in ("helix_math_bridge.py", "unified_hub.py", "hub_cli.py"):
            rep = audit_zero_static_policy(hom_dir / fn, cli.hub.initial_meta_snapshot, final_meta)
            self.assertEqual(rep["static_uppercase_numeric_globals_found"], [])
            self.assertTrue(rep["passed"], f"Zero-static audit failed on {fn}: {rep}")


if __name__ == "__main__":
    unittest.main()
