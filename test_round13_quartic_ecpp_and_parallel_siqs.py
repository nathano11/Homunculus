"""Round 13 Unit & Adversarial Tests:
  1. 66-Discriminant Quartic ECPP (h=4 Hilbert polynomials via general recursive Cantor-Zassenhaus)
     + Generalized Morrison BLS75 Theorem 16 certifying NIST P-224, NIST P-256 (TLS/HTTPS!),
     and Ed448 Goldilocks (448-bit / 135-digit!) + forged-certificate tamper rejection!
  2. Multi-Core Parallel Gray-Code SIQS (`siqs_factor_parallel`) exact verification on a 144-bit
     balanced safe-prime semiprime.
  3. Zero-static-uppercase-numeric-global AST audit across all Round 13 modified modules.
"""
from __future__ import annotations

import copy
from pathlib import Path
import unittest

from homonculus.genome import audit_zero_static_policy
from homonculus.helix_math_bridge import ecpp_prove_prime, verify_ecpp_certificate
from homonculus.quadratic_sieve_portfolio import is_probable_prime
from homonculus.siqs_engine import siqs_factor_parallel


def _next_safe_prime(start: int) -> int:
    p = start | 1
    while not (is_probable_prime(p) and is_probable_prime((p - 1) >> 1)):
        p += 2
    return p


class TestRound13QuarticEcppAndParallelSiqs(unittest.TestCase):
    def test_quartic_ecpp_nist_p224_p256_and_morrison_ed448(self) -> None:
        p224 = (1 << 224) - (1 << 96) + 1
        p256 = (1 << 256) - (1 << 224) + (1 << 192) + (1 << 96) - 1
        ed448 = (1 << 448) - (1 << 224) - 1

        # 1. NIST P-224 & NIST P-256 (both invoke our brand-new h=4 quartic Hilbert polynomials!)
        for pr in (p224, p256):
            cert = ecpp_prove_prime(pr, max_depth=60, trial_limit=60000, time_budget_s=15.0)
            self.assertTrue(cert["proven"], f"ECPP failed on {pr.bit_length()}b: {cert}")
            self.assertTrue(verify_ecpp_certificate(pr, cert))

        # 2. Ed448 Goldilocks (448-bit / 135-decimal-digit prime via Generalized Morrison BLS75!)
        c448 = ecpp_prove_prime(ed448, max_depth=40, trial_limit=60000, time_budget_s=15.0)
        self.assertTrue(c448["proven"], f"Ed448 failed: {c448}")
        self.assertTrue(verify_ecpp_certificate(ed448, c448))
        self.assertEqual(c448["steps"][0]["step_type"], "morrison_n_plus_1")

        # Tamper test on Generalized Morrison certificate: dropping a factor below sqrt(N)+1 MUST fail!
        forged_m = copy.deepcopy(c448)
        forged_m["steps"][0]["f2_primes"] = [3, 5]  # F2 << sqrt(Ed448)!
        self.assertFalse(verify_ecpp_certificate(ed448, forged_m))

    def test_parallel_siqs_144bit_safe_prime_and_zero_static(self) -> None:
        p = _next_safe_prime((1 << 71) + 1234567)
        q = _next_safe_prime(p + 1000003)
        n = p * q
        d, info = siqs_factor_parallel(n, workers=4, max_polys=12000, time_budget_s=20.0)
        self.assertIsNotNone(d)
        assert d is not None
        self.assertIn(d, (p, q))
        self.assertEqual(n % d, 0)
        self.assertEqual(info["method"], "siqs_parallel")

        base = Path(__file__).resolve().parent
        for fn in ("siqs_engine.py", "quadratic_sieve_portfolio.py", "helix_math_bridge.py"):
            rep = audit_zero_static_policy(base / fn, {"a": 1.0}, {"a": 2.0})
            self.assertEqual(rep["static_uppercase_numeric_globals_found"], [])
            self.assertTrue(rep["passed"], f"Zero-static audit failed on {fn}: {rep}")


if __name__ == "__main__":
    unittest.main()
