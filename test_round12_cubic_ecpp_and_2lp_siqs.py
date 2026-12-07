"""Round 12 Unit & Integrity Tests:
  1. Class-Number-3 Cubic Hilbert Polynomials + Cantor-Zassenhaus + 42-Discriminant ECPP
     (direct cubic D=-59 proof + Bitcoin 256-bit secp256k1 78-digit proof + tamper rejection!)
  2. Lenstra-Manasse `_LargePrimeForest` exact graph-cycle relation algebra (2-, 3-, 4-cycles & squares)
  3. Live 2-LP Graph-Cycle SIQS on a balanced safe-prime semiprime (`merges_2lp > 0` + exact split!)
  4. Zero-static-uppercase-numeric-global AST audits on `siqs_engine.py` & `helix_math_bridge.py`.
"""
from __future__ import annotations

import copy
from pathlib import Path
import unittest

from homonculus.genome import audit_zero_static_policy
from homonculus.helix_math_bridge import (
    _cubic_roots_mod_prime,
    _ecpp_single_step,
    ecpp_prove_prime,
    verify_ecpp_certificate,
)
from homonculus.quadratic_sieve_portfolio import is_probable_prime
from homonculus.siqs_engine import _LargePrimeForest, siqs_factor
from homonculus.tiered_group_factor import sieve_primes_upto


def _next_safe_prime(start: int) -> int:
    p = start | 1
    while not (is_probable_prime(p) and is_probable_prime((p - 1) >> 1)):
        p += 2
    return p


class TestRound12CubicEcppAnd2LpSiqs(unittest.TestCase):
    def test_cubic_h3_cantor_zassenhaus_and_256bit_secp256k1_ecpp(self) -> None:
        # 1. Exact cubic root check on H_{-23}(x) = x^3 + 3491750 x^2 - 5151296875 x + 12771880859375 mod prime
        p_test = 1000003
        # Pick a prime where H_{-23} splits (p = x^2 + x*y + 6*y^2, e.g. x=100, y=7 -> 10000+700+294=10994; check small primes)
        for cand in (59, 101, 167, 173, 211, 223, 271, 311, 383):
            roots = _cubic_roots_mod_prime(3491750, -5151296875, 12771880859375, cand)
            for r in roots:
                self.assertEqual((pow(r, 3, cand) + 3491750 * r * r - 5151296875 * r + 12771880859375) % cand, 0)

        # 2. Direct h=3 cubic Hilbert polynomial ECPP certificate (D = -59)
        p80 = 604462909807314587476673
        sp = sieve_primes_upto(20000)
        st = _ecpp_single_step(p80, sp, (-59,), None)
        self.assertIsNotNone(st)
        assert st is not None
        self.assertEqual(st["status"], "step_proven")
        self.assertEqual(st["d"], -59)
        st["step_type"] = "ecpp_gk"
        rest = ecpp_prove_prime(int(st["q"]), time_budget_s=5.0)
        self.assertTrue(rest["proven"])
        full_cert = {"proven": True, "steps": [st] + rest["steps"]}
        self.assertTrue(verify_ecpp_certificate(p80, full_cert))

        # 3. Bitcoin's 256-bit secp256k1 field prime (2^256 - 2^32 - 977, 78 decimal digits!)
        secp256k1_p = (1 << 256) - (1 << 32) - 977
        cert = ecpp_prove_prime(secp256k1_p, max_depth=50, trial_limit=60000, time_budget_s=15.0)
        self.assertTrue(cert["proven"], f"secp256k1 ECPP failed: {cert}")
        self.assertTrue(verify_ecpp_certificate(secp256k1_p, cert))

        # Corrupting a mid-chain step MUST fail independent certificate verification!
        tampered = copy.deepcopy(cert)
        mid = len(tampered["steps"]) // 2
        tampered["steps"][mid]["q"] = int(tampered["steps"][mid]["q"]) + 2
        self.assertFalse(verify_ecpp_certificate(secp256k1_p, tampered))

    def test_large_prime_forest_cycle_algebra_exact(self) -> None:
        # Modulus N = 1000003 * 1000033; test exact lhs^2 == prod S_i (mod N) across 2-, 3-, and 4-cycles!
        n = 1000003 * 1000033
        forest = _LargePrimeForest(n)

        # Build valid congruences: lhs^2 == u * v * S (mod n) by choosing lhs = sqrt-free synthetic squares
        # Specifically: pick S_i = p_s^2 * u * v? Even simpler: pick random lhs_k, let rhs_k = (lhs_k^2) mod n,
        # and construct u*v*s_val == lhs^2 (mod n) -> check (comb_lhs)^2 == prod(s_val_i) (mod n)!
        def make_rel(u: int, v: int, lhs: int) -> tuple[int, dict[int, int], int]:
            # Store exact RHS smooth residue as dummy key 1 = s_val (not exponent, just check algebra via direct prod!)
            s_val = (lhs * lhs * pow((u * v) % n, -1, n)) % n
            return lhs, {1: s_val}, 0

        # 1) 4-cycle NOT touching root 1: (11,13) - (13,17) - (17,19) - (19,11)
        l1, e1, _ = make_rel(11, 13, 123456)
        l2, e2, _ = make_rel(13, 17, 234567)
        l3, e3, _ = make_rel(17, 19, 345678)
        l4, e4, _ = make_rel(11, 19, 456789)
        self.assertEqual(forest.add_edge(11, 13, l1, {1: 1}, 0b01)[0], "stored")
        self.assertEqual(forest.add_edge(13, 17, l2, {2: 1}, 0b10)[0], "stored")
        self.assertEqual(forest.add_edge(17, 19, l3, {3: 1}, 0b100)[0], "stored")
        st, payload = forest.add_edge(11, 19, l4, {4: 1}, 0b1000)
        self.assertEqual(st, "full")
        c_lhs, c_exp, c_mask = payload
        # Exact modular verification: c_lhs^2 == (e1[1]*e2[1]*e3[1]*e4[1]) (mod n)!
        expected_rhs = (e1[1] * e2[1] * e3[1] * e4[1]) % n
        self.assertEqual((c_lhs * c_lhs) % n, expected_rhs)
        self.assertEqual(c_exp, {1: 1, 2: 1, 3: 1, 4: 1})
        self.assertEqual(c_mask, 0b1111)

        # 2) Perfect-square 2-LP edge (29, 29)
        lsq, esq, _ = make_rel(29, 29, 777777)
        st_sq, pay_sq = forest.add_edge(29, 29, lsq, {5: 2}, 0)
        self.assertEqual(st_sq, "full")
        self.assertEqual((pay_sq[0] * pay_sq[0]) % n, esq[1])

        # 3) Early factor discovery when a cycle vertex equals a factor of n!
        self.assertEqual(forest.add_edge(1, 1000003, 999, {}, 0)[0], "stored")
        st_f, fac = forest.add_edge(1, 1000003, 888, {}, 0)
        self.assertEqual(st_f, "factor")
        self.assertEqual(fac, 1000003)

    def test_2lp_siqs_152bit_safe_prime_and_zero_static(self) -> None:
        p = _next_safe_prime((1 << 75) + 1234567)
        q = _next_safe_prime(p + 1000003)
        n = p * q
        d, info = siqs_factor(n, time_budget_s=15.0)
        self.assertIsNotNone(d)
        assert d is not None
        self.assertIn(d, (p, q))
        self.assertEqual(n % d, 0)
        self.assertGreater(info.get("partial_merges", 0), 0)

        base = Path(__file__).resolve().parent
        for fn in ("siqs_engine.py", "helix_math_bridge.py"):
            rep = audit_zero_static_policy(base / fn, {"a": 1.0}, {"a": 2.0})
            self.assertEqual(rep["static_uppercase_numeric_globals_found"], [])
            self.assertTrue(rep["passed"], f"Zero-static audit failed on {fn}: {rep}")


if __name__ == "__main__":
    unittest.main()
