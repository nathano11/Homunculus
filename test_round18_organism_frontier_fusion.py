"""Round 18 - Organism frontier fusion tests.

Verifies that the Google/Gemini frontier engines are reachable through the
organism entry points: HomonculusHub.prove_prime (Mersenne Lucas-Lehmer path),
HomonculusHub.mersenne_certificate, the portfolio's frontier QS envelope, and
the JSONL HomonculusHubCLI ops. Adversarial guards and zero-static audit.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import unittest

from homonculus.genome import audit_zero_static_policy
from homonculus.helix_math_bridge import verify_ecpp_certificate
from homonculus.hub_cli import HomonculusHubCLI
from homonculus.quadratic_sieve_portfolio import AdaptiveFactorPortfolio, is_probable_prime
from homonculus.unified_hub import HomonculusHub


def _next_safe_prime(start: int) -> int:
    cand = start | 1
    while cand % 12 != 11:
        cand += 2
    while True:
        half = (cand - 1) >> 1
        if is_probable_prime(half) and is_probable_prime(cand):
            return cand
        cand += 12


class TestRound18OrganismFrontierFusion(unittest.TestCase):
    def test_hub_mersenne_detection(self) -> None:
        self.assertEqual(HomonculusHub._mersenne_exponent((1 << 607) - 1), 607)
        self.assertEqual(HomonculusHub._mersenne_exponent((1 << 3) - 1), 3)
        self.assertIsNone(HomonculusHub._mersenne_exponent(2 ** 607))
        self.assertIsNone(HomonculusHub._mersenne_exponent((1 << 607) + 1))
        self.assertIsNone(HomonculusHub._mersenne_exponent(-7))

    def test_hub_prove_prime_uses_lucas_lehmer_for_mersenne(self) -> None:
        hub = HomonculusHub()
        cert = hub.prove_prime((1 << 2281) - 1, time_budget_s=30.0)
        self.assertTrue(cert["proven"])
        self.assertTrue(cert["certificate_verified"])
        self.assertEqual(cert["method"], "lucas_lehmer_mersenne")
        self.assertEqual(cert.get("path"), "mersenne_lucas_lehmer")
        self.assertEqual(len(cert["steps"]), 1)
        composite = hub.prove_prime((1 << 1277) - 1, time_budget_s=10.0)
        self.assertFalse(composite["proven"])
        self.assertFalse(composite["certificate_verified"])

    def test_hub_mersenne_certificate_tamper_rejection(self) -> None:
        hub = HomonculusHub()
        cert = hub.mersenne_certificate(607)
        self.assertTrue(cert["certificate_verified"])
        bad = deepcopy(cert)
        bad["steps"][0]["exponent"] = 609
        self.assertFalse(verify_ecpp_certificate((1 << 607) - 1, bad))

    def test_portfolio_frontier_qs_envelope(self) -> None:
        portfolio = AdaptiveFactorPortfolio()
        small_polys, small_budget = portfolio._frontier_qs_params(128, 20.0)
        self.assertEqual(small_polys, portfolio.meta["mpqs_max_polys"])
        self.assertLessEqual(small_budget, 20.0)
        mid_polys, _ = portfolio._frontier_qs_params(200, 20.0)
        self.assertGreaterEqual(mid_polys, 800000)
        big_polys, big_budget = portfolio._frontier_qs_params(255, 600.0)
        self.assertGreaterEqual(big_polys, 1800000)
        self.assertLessEqual(big_budget, 600.0)
        capped_polys, capped_budget = portfolio._frontier_qs_params(263, 60.0)
        self.assertGreaterEqual(capped_polys, 1800000)
        self.assertLessEqual(capped_budget, 60.0)

    def test_hub_ibdwt_mersenne_fft_path(self) -> None:
        """The organism prove path must use the Crandall-Fagin IBDWT engine (numpy FFT fallback allowed)."""
        hub = HomonculusHub()
        cert = hub.prove_prime((1 << 44497) - 1, time_budget_s=120.0)
        self.assertTrue(cert["proven"])
        self.assertTrue(cert["certificate_verified"])
        step = cert["steps"][0]
        self.assertIn("ibdwt", str(step.get("method", "")))
        self.assertIsInstance(step.get("fft_len"), int)
        self.assertLess(float(step.get("max_round_err", 1.0)), 0.20)

    def test_hub_factors_small_semiprime_through_portfolio(self) -> None:
        hub = HomonculusHub()
        p = _next_safe_prime((1 << 63) + 12345)
        q = _next_safe_prime(p + 1_000_003)
        n = p * q
        res = hub.factor(n, time_budget_s=20.0)
        self.assertTrue(res["complete"])
        self.assertEqual(sorted(int(f) for f in res["factors"]), sorted((p, q)))
        prod = 1
        for f in res["factors"]:
            prod *= int(f)
        self.assertEqual(prod, n)

    def test_cli_frontier_ops(self) -> None:
        cli = HomonculusHubCLI()
        cert = cli.handle_request({"op": "mersenne_certificate", "exponent": 607})
        self.assertTrue(cert["ok"])
        self.assertTrue(cert["proven"])
        self.assertTrue(cert["certificate_verified"])
        self.assertEqual(cert["method"], "lucas_lehmer_mersenne")
        refused = cli.handle_request({"op": "mersenne_certificate", "exponent": 40000, "include_n": True})
        self.assertFalse(refused["ok"])
        p = _next_safe_prime((1 << 63) + 777)
        q = _next_safe_prime(p + 1_000_003)
        fac = cli.handle_request({"op": "frontier_factor", "n": str(p * q), "budget_s": 20.0})
        self.assertTrue(fac["ok"])
        self.assertTrue(fac["complete"])
        self.assertEqual(sorted(int(f) for f in fac["factors"]), sorted((p, q)))
        proof = cli.handle_request({"op": "prove_prime", "n": "633825300114114700748353858799", "budget_s": 8.0})
        self.assertTrue(proof["ok"])
        self.assertTrue(proof["certificate_verified"])

    def test_zero_static_policy_round18_modules(self) -> None:
        pkg = Path(__file__).resolve().parent
        for mod_name in ("unified_hub.py", "hub_cli.py", "quadratic_sieve_portfolio.py"):
            report = audit_zero_static_policy(pkg / mod_name, {"a": 1.0}, {"a": 2.0})
            self.assertEqual(report["static_uppercase_numeric_globals_found"], [])
            self.assertTrue(report["passed"])


if __name__ == "__main__":
    unittest.main()
