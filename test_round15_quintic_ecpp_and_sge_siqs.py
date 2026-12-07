"""Round 15 — Unit, Mathematical Equivalence, Tamper & Zero-Static Tests for:
  1. 2-Stage Structured Gaussian Elimination (SGE) GF(2) Nullspace (`_gf2_nullspace`),
  2. 91-Discriminant Quintic (h=5) ECPP with Cohen 1.5.3 Modified Cornacchia (`D = -47`),
  3. Mega-Prime Independently Verified Certificates up to 2,203-bit `M2203` (664 digits!),
  4. Zero-Static AST Policy Audit on upgraded modules.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import random
import unittest

from homonculus.genome import audit_zero_static_policy
from homonculus.helix_math_bridge import (
    _ecpp_single_step,
    cornacchia_solve,
    ecpp_prove_prime,
    verify_ecpp_certificate,
)
from homonculus.quadratic_sieve_portfolio import is_probable_prime, sieve_primes_upto
from homonculus.siqs_engine import _gf2_nullspace


class TestRound15QuinticEcppAndSgeSiqs(unittest.TestCase):
    def test_sge_gf2_nullspace_exact_on_sparse_large_matrix(self) -> None:
        """2-Stage SGE (singleton pruning + bounded doubleton merging) must yield exact XOR == 0 dependencies."""
        rng = random.Random(20261206)
        n_cols = 720
        n_rows = 820  # >= 600 triggers full 2-stage SGE path!
        rows: list[int] = []
        # Include guaranteed singletons, doubletons, and a dense core
        for r in range(n_rows):
            mask = 0
            # Light sparse columns (simulate SIQS factor base with Zipf-like degrees)
            for _ in range(rng.randint(3, 9)):
                col = rng.randrange(n_cols)
                mask ^= 1 << col
            rows.append(mask)
        # Inject an explicit guaranteed 5-row dependency + 20 singleton noise rows
        combo_xor = rows[10] ^ rows[25] ^ rows[100] ^ rows[250]
        rows.append(combo_xor)
        for s_i in range(20):
            rows.append((1 << (n_cols + s_i)) | rows[s_i])

        deps = _gf2_nullspace(rows)
        self.assertGreaterEqual(len(deps), 50)
        for dep in deps[:40]:
            self.assertGreater(dep, 0)
            acc = 0
            tmp = dep
            while tmp:
                lsb = tmp & -tmp
                acc ^= rows[lsb.bit_length() - 1]
                tmp ^= lsb
            self.assertEqual(acc, 0, "SGE emitted non-null dependency!")

    def test_cohen_153_cornacchia_and_quintic_h5_d47_ecpp_certificate(self) -> None:
        """Verify Cohen 1.5.3 Cornacchia catches even solutions (D == 1 mod 8) & proves p via quintic H_{-47}."""
        p = 4722366493040127776147  # 73-bit prime of form u^2 + 47 => 4p = (2u)^2 + 47 * 2^2
        self.assertTrue(is_probable_prime(p))
        small_p = sieve_primes_upto(30000)
        st = _ecpp_single_step(p, small_p, (-47,), None)
        self.assertIsNotNone(st)
        assert st is not None
        self.assertEqual(st["status"], "step_proven")
        self.assertEqual(st["d"], -47)
        st["step_type"] = "ecpp_gk"
        sub = ecpp_prove_prime(int(st["q"]), time_budget_s=8.0)
        self.assertTrue(sub["proven"])
        cert = {"n": str(p), "proven": True, "method": "ecpp_quintic_h5_d47", "steps": [st] + sub["steps"]}
        self.assertTrue(verify_ecpp_certificate(p, cert))
        # Tamper rejection: altering point coordinate must fail independent verifier
        bad = deepcopy(cert)
        bad["steps"][0]["point"][0] = int(bad["steps"][0]["point"][0]) + 1
        self.assertFalse(verify_ecpp_certificate(p, bad))

    def test_mega_primes_up_to_2203bit_m2203_proven_and_verified(self) -> None:
        """Independently prove & verify 607b M607, 1024b Proth, 1024b Riesel, 1279b M1279, and 2203b M2203!"""
        mega = [
            ("M607", (1 << 607) - 1),
            ("Proth-1024", 3931 * (1 << 1012) + 1),
            ("Riesel-1024", 3153 * (1 << 1012) - 1),
            ("M1279", (1 << 1279) - 1),
            ("M2203", (1 << 2203) - 1),
        ]
        for label, p in mega:
            cert = ecpp_prove_prime(p, time_budget_s=10.0)
            self.assertTrue(cert["proven"], f"{label} failed to prove")
            self.assertTrue(verify_ecpp_certificate(p, cert), f"{label} failed verification")
            # Tamper check on M2203 / Proth-1024
            if label in ("Proth-1024", "M2203"):
                bad = deepcopy(cert)
                bad["steps"][0]["n"] = int(bad["steps"][0]["n"]) + 2
                self.assertFalse(verify_ecpp_certificate(p, bad))

    def test_zero_static_policy_round15_modules(self) -> None:
        """Verify zero static uppercase numeric globals in all upgraded Round 15 files."""
        pkg = Path(__file__).resolve().parent
        for mod_name in ("siqs_engine.py", "helix_math_bridge.py", "quadratic_sieve_portfolio.py"):
            rep = audit_zero_static_policy(pkg / mod_name, {"a": 1.0}, {"a": 2.0})
            self.assertEqual(rep["static_uppercase_numeric_globals_found"], [], f"Static global in {mod_name}")
            self.assertTrue(rep["passed"], f"Zero-static audit failed on {mod_name}")


if __name__ == "__main__":
    unittest.main()
