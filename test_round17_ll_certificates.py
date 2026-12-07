"""Round 17 - Unit, adversarial & zero-static tests for the Mersenne
Lucas-Lehmer certificate family (new exact proof type in helix_math_bridge).

Checks: exact certificate generation + independent verifier recomputation,
tamper rejection, composite/exponent rejection, one 13,395-digit instance, and
the zero-static AST policy.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import json
import unittest

from homonculus.genome import audit_zero_static_policy
from homonculus.helix_math_bridge import (
    mersenne_certificate,
    verify_ecpp_certificate,
)


def _n(exponent: int) -> int:
    return (1 << exponent) - 1


class TestRound17MersenneLucasLehmerCertificates(unittest.TestCase):
    def test_small_mersenne_certificates_prove_and_verify(self) -> None:
        for exponent in (607, 1279, 2281):
            n = _n(exponent)
            cert = mersenne_certificate(exponent)
            self.assertTrue(cert["proven"], f"M{exponent} not proven")
            self.assertTrue(verify_ecpp_certificate(n, cert))
            self.assertEqual(cert["method"], "lucas_lehmer_mersenne")
            self.assertEqual(cert["steps"][0]["step_type"], "lucas_lehmer_mersenne")
            self.assertEqual(cert["steps"][0]["exponent"], exponent)
            self.assertEqual(cert["digits"], len(str(n)))

    def test_tampered_certificates_are_rejected(self) -> None:
        exponent = 2281
        n = _n(exponent)
        cert = mersenne_certificate(exponent)
        bad = deepcopy(cert)
        bad["steps"][0]["exponent"] = exponent + 2
        self.assertFalse(verify_ecpp_certificate(n, bad))
        bad = deepcopy(cert)
        bad["steps"][0]["n"] = str(n + 2)
        self.assertFalse(verify_ecpp_certificate(n, bad))
        bad = deepcopy(cert)
        bad["proven"] = False
        self.assertFalse(verify_ecpp_certificate(n, bad))
        # A valid certificate must not verify for a different number.
        self.assertFalse(verify_ecpp_certificate(n + 2, cert))

    def test_composite_mersenne_and_composite_exponents_are_rejected(self) -> None:
        for exponent in (11, 1277):
            n = _n(exponent)
            cert = mersenne_certificate(exponent)
            self.assertFalse(cert["proven"])
            self.assertFalse(verify_ecpp_certificate(n, cert))
        composite_exponent = mersenne_certificate(15)
        self.assertFalse(composite_exponent["proven"])
        self.assertEqual(composite_exponent["method"], "exponent_composite")

    def test_13395_digit_mersenne_certificate(self) -> None:
        exponent = 44497
        n = _n(exponent)
        cert = mersenne_certificate(exponent)
        self.assertTrue(cert["proven"])
        self.assertEqual(cert["digits"], 13395)
        self.assertTrue(verify_ecpp_certificate(n, cert))

    def test_zero_static_policy_round17_bridge(self) -> None:
        pkg = Path(__file__).resolve().parent
        report = audit_zero_static_policy(pkg / "helix_math_bridge.py", {"a": 1.0}, {"a": 2.0})
        self.assertEqual(report["static_uppercase_numeric_globals_found"], [])
        self.assertTrue(report["passed"])


if __name__ == "__main__":
    unittest.main()
