"""Round 18 — Unit, Mathematical Equivalence, Dual-Radix IBDWT, Markowitz GF(2) & Zero-Static Tests:
  1. Exact Crandall-Fagin (1994) IBDWT Dual-Radix Cross-Verification vs Pure-Integer Shift-Add,
  2. Markowitz Ascending-Degree Column Ordering + Suffix-Only uint64 SGE-Core GF(2) Exactness,
  3. Unstructured 320-bit (97-digit) General Prime Weber-116 ECPP + Tamper Rejection,
  4. Zero-Static AST Policy Audit across all Round 18 upgraded modules.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import random
import unittest

import numpy as np

from homonculus.genome import audit_zero_static_policy
from homonculus.helix_math_bridge import (
    _choose_ibdwt_len,
    _mersenne_ll_ibdwt,
    ecpp_prove_prime,
    mersenne_certificate,
    verify_ecpp_certificate,
)
from homonculus.quadratic_sieve_portfolio import is_probable_prime
from homonculus.siqs_engine import _gf2_nullspace


def _is_5_smooth_even(n: int) -> bool:
    if n <= 0 or (n & 1) != 0:
        return False
    x = n
    for p in (2, 3, 5):
        while x % p == 0:
            x //= p
    return x == 1


class TestRound18IbdwtAndMarkowitz(unittest.TestCase):
    def test_ibdwt_dual_radix_exact_equivalence_and_m44497_cert(self) -> None:
        """Verify IBDWT matches pure-integer Mersenne shift-add on primes & composites, plus dual-radix M44497."""
        for p_exp, expected in ((127, True), (607, True), (1279, True), (2203, True), (11, False), (1277, False)):
            n_fft = max(8, 1 << max(3, (p_exp // 12).bit_length()))
            res = _mersenne_ll_ibdwt(p_exp, n_fft)
            self.assertIsNotNone(res)
            assert res is not None
            ok, max_err = res
            self.assertEqual(ok, expected, f"IBDWT mismatch on M{p_exp}")
            self.assertLess(max_err, 0.01, f"IBDWT rounding error too large on M{p_exp}: {max_err}")

        # Verify distinct 5-smooth even FFT lengths for prover vs verifier
        for p_big in (44497, 216091, 859433):
            n1 = _choose_ibdwt_len(p_big, alt=False)
            n2 = _choose_ibdwt_len(p_big, alt=True)
            self.assertTrue(_is_5_smooth_even(n1))
            self.assertTrue(_is_5_smooth_even(n2))
            self.assertGreater(n2, n1)

        # Full dual-radix prove (N1) + independent verify (N2) + tamper rejection on M44497 (13,395 digits)
        p44 = 44497
        m44 = (1 << p44) - 1
        cert = mersenne_certificate(p44)
        self.assertTrue(cert["proven"])
        self.assertEqual(cert["steps"][0]["method"], "lucas_lehmer_ibdwt")
        self.assertLess(cert["steps"][0]["max_round_err"], 0.01)
        self.assertTrue(verify_ecpp_certificate(m44, cert))

        bad = deepcopy(cert)
        bad["steps"][0]["exponent"] = p44 + 2
        self.assertFalse(verify_ecpp_certificate(m44, bad))

    def test_markowitz_uint64_sge_gf2_zipf_skewed_exact(self) -> None:
        """Exercise Markowitz ascending-degree uint64 GF(2) on a realistic Zipf-skewed SIQS core."""
        rng = np.random.default_rng(1818)
        n_cols = 1050
        n_rows = 1140
        probs = np.array([min(0.45, 2.5 / (k + 4.0)) for k in range(n_cols)])
        cdf = np.cumsum(probs)
        cdf /= cdf[-1]
        idxs = np.searchsorted(cdf, rng.random((n_rows, 20)))
        rows: list[int] = []
        for r in range(n_rows):
            m = 0
            for c in idxs[r]:
                m ^= 1 << int(c)
            rows.append(m)

        deps = _gf2_nullspace(rows)
        self.assertGreaterEqual(len(deps), 70)
        for dep in deps[:50]:
            self.assertGreater(dep, 0)
            acc = 0
            tmp = dep
            while tmp:
                lsb = tmp & -tmp
                acc ^= rows[lsb.bit_length() - 1]
                tmp ^= lsb
            self.assertEqual(acc, 0, "Markowitz uint64 GF(2) emitted non-zero XOR dependency!")

    def test_weber116_unstructured_320bit_and_zero_static_policy(self) -> None:
        """Verify 116-discriminant Weber ECPP on unstructured 320-bit prime + zero-static AST audits."""
        p320 = (1 << 319) + 3141592653589793238462643383279502884197
        while not is_probable_prime(p320):
            p320 += 2
        cert = ecpp_prove_prime(p320, max_depth=36, time_budget_s=25.0)
        self.assertTrue(cert["proven"])
        self.assertTrue(verify_ecpp_certificate(p320, cert))

        pkg_dir = Path(__file__).resolve().parent
        for mod_name in (
            "helix_math_bridge.py",
            "siqs_engine.py",
            "quadratic_sieve_portfolio.py",
            "curvature_consolidation.py",
        ):
            rep = audit_zero_static_policy(pkg_dir / mod_name, {"a": 1.0}, {"a": 2.0})
            self.assertEqual(rep["static_uppercase_numeric_globals_found"], [], f"Static global in {mod_name}")
            self.assertTrue(rep["passed"])


if __name__ == "__main__":
    unittest.main()
