"""Round 16 - Unit, adversarial & zero-static tests for:
  1. Independent Lucas-Lehmer verification of Mersenne primes,
  2. Mega-prime Morrison certificates beyond 2,203 bits (M2281+) with tamper rejection,
  3. Exact SIQS factorization + independent factor checks,
  4. Zero-static AST policy on the upgraded modules.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import unittest

from homonculus.genome import audit_zero_static_policy
from homonculus.helix_math_bridge import (
    ecpp_prove_prime,
    lucas_lehmer_prime_test,
    verify_ecpp_certificate,
)
from homonculus.quadratic_sieve_portfolio import is_probable_prime
from homonculus.siqs_engine import siqs_factor


def _next_safe_prime(start: int) -> int:
    cand = start | 1
    while cand % 12 != 11:
        cand += 2
    while True:
        half = (cand - 1) >> 1
        if is_probable_prime(half) and is_probable_prime(cand):
            return cand
        cand += 12


class TestRound16MegaPrimeLadder(unittest.TestCase):
    def test_lucas_lehmer_known_primes_and_composites(self) -> None:
        """Independent Lucas-Lehmer must agree with the known Mersenne prime table."""
        for exponent in (3, 5, 7, 13, 17, 19, 31, 61, 89, 107, 127, 521, 607, 1279):
            rep = lucas_lehmer_prime_test(exponent)
            self.assertTrue(rep["mersenne_prime"], f"M{exponent} should be prime")
        for exponent in (11, 23, 29, 37, 41, 43, 47, 1277):
            rep = lucas_lehmer_prime_test(exponent)
            self.assertFalse(rep["mersenne_prime"], f"M{exponent} should be composite")
        composite_exponent = lucas_lehmer_prime_test(15)
        self.assertFalse(composite_exponent["mersenne_prime"])
        self.assertEqual(composite_exponent["method"], "exponent_composite")

    def test_mega_prime_m2281_certificate_and_tamper_rejection(self) -> None:
        """M2281 (687 digits) must prove + verify, and every mutated certificate must be rejected."""
        exponent = 2281
        n = (1 << exponent) - 1
        cert = ecpp_prove_prime(n, time_budget_s=30.0)
        self.assertTrue(cert["proven"])
        self.assertTrue(verify_ecpp_certificate(n, cert))
        self.assertEqual(len(cert["steps"]), 1)
        self.assertEqual(cert["steps"][0]["step_type"], "morrison_n_plus_1")
        self.assertTrue(lucas_lehmer_prime_test(exponent)["mersenne_prime"])
        bad = deepcopy(cert)
        bad["steps"][0]["q_luc"] = int(bad["steps"][0]["q_luc"]) + 2
        self.assertFalse(verify_ecpp_certificate(n, bad))
        bad = deepcopy(cert)
        bad["steps"][0]["f2_primes"] = list(bad["steps"][0]["f2_primes"]) + [3]
        self.assertFalse(verify_ecpp_certificate(n, bad))
        bad = deepcopy(cert)
        bad["proven"] = False
        self.assertFalse(verify_ecpp_certificate(n, bad))

    def test_composite_mersenne_is_rejected_without_fabrication(self) -> None:
        for exponent in (1277,):
            n = (1 << exponent) - 1
            cert = ecpp_prove_prime(n, time_budget_s=10.0)
            self.assertFalse(cert["proven"])
            self.assertFalse(verify_ecpp_certificate(n, cert))
            self.assertFalse(lucas_lehmer_prime_test(exponent)["mersenne_prime"])

    def test_siqs_exact_factorization_and_independent_check(self) -> None:
        """A 128-bit safe-prime semiprime must factor exactly; recompute p*q independently."""
        p = _next_safe_prime((1 << 63) + 12345)
        q = _next_safe_prime(p + 1_000_003)
        n = p * q
        fac, info = siqs_factor(n, max_polys=40000, time_budget_s=30.0)
        self.assertIsNotNone(fac, f"SIQS failed: {info}")
        self.assertTrue(1 < int(fac) < n)
        self.assertEqual(n % int(fac), 0)
        other = n // int(fac)
        self.assertEqual(sorted((int(fac), other)), sorted((p, q)))

    def test_zero_static_policy_round16_modules(self) -> None:
        pkg = Path(__file__).resolve().parent
        for mod_name in ("helix_math_bridge.py", "siqs_engine.py"):
            report = audit_zero_static_policy(pkg / mod_name, {"a": 1.0}, {"a": 2.0})
            self.assertEqual(report["static_uppercase_numeric_globals_found"], [])
            self.assertTrue(report["passed"])


if __name__ == "__main__":
    unittest.main()
