"""Round 10 Unit & Adversarial Tests for `homonculus/helix_math_bridge.py`.

Covers:
  1. Recursive Goldwasser-Kilian ECPP + Pocklington primality prover & independent verifier
     (65-bit 2^64+13, HELIX 66-bit crown, HELIX 66-bit h=2 witness, 80-bit prime, and
     Round 8's 100-bit safe prime factor!) + forged-certificate tamper rejection!
  2. X-Scaled Univariate Coppersmith Small-Root LLL on an 80-bit semiprime + Kannan SIS LLL
  3. 4x4x4 DNA-Codon Dyadic Cube, 24 SO(3, Z) rotations, 16 Red/Blue tetrahedra,
     37-position diagonal projection, 64-cycle inverse-5 wheel, tower log5 slice & Packed LCM
  4. Dickman rho(u) smoothness integrator accuracy (rho(2) == 1 - ln(2), rho(3) ~= 0.04861)
  5. Zero-static-uppercase-numeric-global AST audit on `helix_math_bridge.py`
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
import unittest

from homonculus.genome import audit_zero_static_policy
from homonculus.helix_math_bridge import (
    build_packed_lcm_fermat_mask,
    coppersmith_small_root,
    dickman_rho,
    dyadic_cube_geometry,
    ecpp_prove_prime,
    siqs_smoothness_forecast,
    sis_lattice_solve,
    verify_ecpp_certificate,
)
from homonculus.quadratic_sieve_portfolio import is_probable_prime


class TestRound10HelixBridge(unittest.TestCase):
    def test_recursive_ecpp_certificates_and_tamper_rejection(self) -> None:
        primes = [
            (1 << 64) + 13,                       # 65-bit classic
            36893488147419104491,                 # HELIX 66-bit ECPP-essential crown
            36893488147419104321,                 # HELIX 66-bit h=2 witness
            1208925819614629174706189,            # 80-bit prime
            633825300114114700748352858659,       # Round 8 100-bit safe prime factor!
        ]
        for p in primes:
            cert = ecpp_prove_prime(p, time_budget_s=10.0)
            self.assertTrue(cert["proven"], f"ECPP failed on {p}: {cert}")
            self.assertTrue(verify_ecpp_certificate(p, cert), f"Cert verification failed on {p}")

            # Adversarial tamper test: corrupting the witness point MUST fail independent verification!
            forged = copy.deepcopy(cert)
            forged["steps"][0]["point"][0] = int(forged["steps"][0]["point"][0]) + 1
            self.assertFalse(verify_ecpp_certificate(p, forged))

        # Composite rejection
        comp = ((1 << 64) + 13) * 3
        self.assertFalse(ecpp_prove_prime(comp)["proven"])

    def test_coppersmith_x_scaled_lll_and_sis_lattice(self) -> None:
        p = (1 << 39) + 777777
        while not is_probable_prime(p):
            p += 2
        q = (1 << 39) + 9999999
        while not is_probable_prime(q):
            q += 2
        n = p * q
        res = coppersmith_small_root(n, p - 13579, x_bound=20000, m=3, t_extra=2)
        self.assertTrue(res["found"])
        self.assertEqual(res["p"], p)
        self.assertEqual(res["q"], q)
        self.assertEqual(res["offset_x0"], 13579)

        # Wrong guess out of range must NOT fabricate a factor
        bad = coppersmith_small_root(n, p - 999999, x_bound=500, m=2, t_extra=1)
        self.assertFalse(bad["found"])

        # Kannan-embedded SIS lattice exact recovery
        a_mat = [[3, 14, 15, 9], [2, 6, 5, 3]]
        e_true = [1, -1, 1, 0]
        q_mod = 97
        target = [sum(a_mat[r][c] * e_true[c] for c in range(4)) % q_mod for r in range(2)]
        sis = sis_lattice_solve(a_mat, target, q_mod)
        self.assertTrue(sis["solved"] and sis["verified"])
        self.assertLessEqual(sis["norm"], 2.5)

    def test_dyadic_cube_packed_lcm_dickman_and_zero_static(self) -> None:
        g = dyadic_cube_geometry(20261205, rotation=7)
        self.assertEqual(g["rotation_count"], 24)
        self.assertEqual(g["tetrahedra_count"], 16)
        self.assertEqual(g["diagonal_distinct_positions"], 37)
        self.assertEqual(g["native_wheel_cycle_length"], 64)
        self.assertTrue(g["tower_angle_sum_slice"]["applicable"])
        self.assertEqual(len(g["cells"]), 64)

        lcm_mask = build_packed_lcm_fermat_mask(20261205, (64, 96))
        self.assertEqual(lcm_mask["lcm_period"], 192)
        self.assertEqual(lcm_mask["allowed_residues"], 24)

        self.assertAlmostEqual(dickman_rho(2.0), 1.0 - math.log(2.0), places=4)
        self.assertAlmostEqual(dickman_rho(3.0), 0.04861, places=4)
        fc = siqs_smoothness_forecast(199, 115000)
        self.assertGreater(fc["dickman_rho_u"], 1e-6)

        src = Path(__file__).resolve().parent / "helix_math_bridge.py"
        rep = audit_zero_static_policy(src, {"a": 1.0}, {"a": 2.0})
        self.assertEqual(rep["static_uppercase_numeric_globals_found"], [])
        self.assertTrue(rep["passed"])


if __name__ == "__main__":
    unittest.main()
