"""Round 14 — Comprehensive Unit, Adversarial & Zero-Static Tests for Full HELIX-v0.3 Math Fusion."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import unittest

from homonculus.genome import audit_zero_static_policy
from homonculus.helix_gnfs_and_meta import (
    Q14ResiduePolicy,
    WaterFillingComboRouter,
    batched_ecm_stage1,
    evolve_factor_chains,
    expected_calibration_error,
    gnfs_factor,
    lehman_factor,
    shor_classical_order_factor,
    shor_cost_estimate,
    solve_rational_pattern,
    squfof_factor,
    suggest_honest_calibration,
    verify_rational_pattern,
    water_filling_simplex_project,
)
from homonculus.helix_math_bridge import (
    _bls75_combined_single_step,
    ecpp_prove_prime,
    verify_ecpp_certificate,
)
from homonculus.hub_cli import HomonculusHubCLI
from homonculus.quadratic_sieve_portfolio import (
    AdaptiveFactorPortfolio,
    is_probable_prime,
    sieve_primes_upto,
)


class TestRound14HelixFullFusion(unittest.TestCase):
    def test_all_8_world_cryptographic_primes_and_bls75_combined(self) -> None:
        """All 8/8 world standard cryptographic primes (192b through 521b!) must prove & independently verify."""
        world_primes = [
            ("NIST P-192", (1 << 192) - (1 << 64) - 1),
            ("NIST P-224", (1 << 224) - (1 << 96) + 1),
            ("Curve25519", (1 << 255) - 19),
            ("secp256k1", (1 << 256) - (1 << 32) - 977),
            ("NIST P-256", (1 << 256) - (1 << 224) + (1 << 192) + (1 << 96) - 1),
            ("NIST P-384", (1 << 384) - (1 << 128) - (1 << 96) + (1 << 32) - 1),
            ("Ed448", (1 << 448) - (1 << 224) - 1),
            ("NIST P-521", (1 << 521) - 1),
        ]
        for label, p in world_primes:
            cert = ecpp_prove_prime(p, time_budget_s=15.0)
            self.assertTrue(cert["proven"], f"{label} failed to prove: {cert}")
            self.assertTrue(verify_ecpp_certificate(p, cert), f"{label} failed independent verification")

        # Direct test of Combined BLS75 (N-1, N+1) Theorem 1 where NEITHER F1 nor F2 alone exceeds sqrt(N)!
        # Construct N >= 2^64 with F1 = 2 * 3^6 * 5^4 * 7^3 (~32b) | (N-1) and F2 = 2^8 * 11^3 * 13^3 * 17^2 (~38b) | (N+1)
        f1 = 2 * (3 ** 6) * (5 ** 4) * (7 ** 3)  # 312,558,750 (~29 bits)
        f2 = (2 ** 8) * (11 ** 3) * (13 ** 3) * (17 ** 2)  # 216,328,708,864 (~38 bits)
        # Solve N == 1 (mod f1) and N == -1 (mod f2) via CRT (gcd(f1, f2) = 2, both odd)
        inv = pow(f1 // 2, -1, f2 // 2)
        t_crt = ((-1) * inv) % (f2 // 2)
        n0 = 1 + f1 * t_crt
        step_m = (f1 * f2) // 2
        # Pick smallest prime N >= 2^72 of form n0 + k * step_m (so sqrt(N) ~ 2^36..39 while F1 ~ 2^29 < sqrt(N)!)
        # Actually ensure BOTH F1 < sqrt(N) AND F2 < sqrt(N) while max(F1+1, F2-1)*(F1*F2/2+1) > N!
        target_lo = max(f1 * f1, f2 * f2) * 4  # sqrt(N) > 2 * max(F1, F2) => NEITHER alone proves N!
        k0 = max(1, (target_lo - n0) // step_m + 1)
        n_bls = None
        for k in range(k0, k0 + 4000):
            cand = n0 + k * step_m
            if cand < max(f1 + 1, f2 - 1) * ((f1 * f2) // 2 + 1) and is_probable_prime(cand):
                n_bls = cand
                break
        self.assertIsNotNone(n_bls, "Failed to locate Combined BLS75 test prime")
        assert n_bls is not None
        small_p = sieve_primes_upto(2000)
        st = _bls75_combined_single_step(n_bls, small_p, None)
        self.assertIsNotNone(st)
        assert st is not None
        self.assertEqual(st["step_type"], "bls75_combined")
        bls_cert = {"n": str(n_bls), "proven": True, "method": "bls75_combined_direct", "steps": [st]}
        self.assertTrue(verify_ecpp_certificate(n_bls, bls_cert))
        # Tamper rejection: flipping witness_a or dropping a prime from f2_primes must fail verification!
        bad_cert = deepcopy(bls_cert)
        bad_cert["steps"][0]["f2_primes"] = bad_cert["steps"][0]["f2_primes"][:-1]
        self.assertFalse(verify_ecpp_certificate(n_bls, bad_cert))

    def test_gnfs_squfof_lehman_and_batched_ecm(self) -> None:
        """Verify end-to-end GNFS (Montgomery Newton sqrt), SQUFOF, Lehman, and bit-identical SIMD ECM."""
        n_nfs = 549957173251  # 8193^3 + 8193 + 1 = 2111 * 260519741
        g = gnfs_factor(n_nfs)
        self.assertTrue(g["found"])
        self.assertTrue(g["verified"])
        self.assertEqual(g["factor"], 2111)
        self.assertEqual(g["cofactor"], 260519741)

        # SQUFOF & Lehman exact recovery on 40-52 bit semiprimes
        self.assertEqual(squfof_factor(n_nfs), 2111)
        self.assertEqual(lehman_factor(n_nfs), 2111)
        n52 = 67108879 * 67108913  # 52-bit balanced semiprime
        f_sq = squfof_factor(n52)
        self.assertIn(f_sq, (67108879, 67108913))
        f_le = lehman_factor(n52)
        self.assertIn(f_le, (67108879, 67108913))

        # Vectorized SIMD Montgomery (X:Z) Stage-1 ECM bit-identical to pure-Python reference
        mod_ecm = 1000003 * 1009  # 1,009,003,027 (< 2^30)
        ecm = batched_ecm_stage1(mod_ecm, 4, 256, [7 + i for i in range(64)])
        self.assertTrue(ecm["bit_identical_to_ref"])
        self.assertEqual(ecm["curves"], 64)
        self.assertIn(1009, ecm["factors_found"])

    def test_shor_continued_fraction_and_rational_patterns(self) -> None:
        """Verify honest Shor classical order-finding + CF phase extraction & exact Q[x] holdout verifier."""
        est = shor_cost_estimate((1 << 128) - 1)
        self.assertEqual(est["qubits_estimate"], 2 * 128 + 3)

        sh15 = shor_classical_order_factor(15, a=2)
        self.assertTrue(sh15["solved"] and sh15["verified"])
        self.assertEqual(sh15["factors"], [3, 5])
        self.assertTrue(sh15["cf_exact_match"])

        sh3233 = shor_classical_order_factor(3233)  # auto-selects splitting base!
        self.assertTrue(sh3233["solved"] and sh3233["verified"])
        self.assertEqual(sh3233["factors"], [53, 61])
        self.assertTrue(sh3233["cf_exact_match"])

        # Exact quadratic 2x^2 + x + 1 with disjoint holdout
        tr = [(x, 2 * x * x + x + 1) for x in (0, 1, 2, 3, 4)]
        va = [(x, 2 * x * x + x + 1) for x in (5, 6, 7)]
        res = solve_rational_pattern(tr, va, [8, 9], max_degree=3, method="newton")
        self.assertTrue(res["fitted"] and res["verified_holdout"])
        self.assertEqual(res["model"]["degree"], 2)
        self.assertEqual(res["model"]["predictions"][0]["y"], [2 * 64 + 8 + 1, 1])

        # Tampered holdout must fail independent verifier
        bad_va = [(5, 56), (6, 79), (7, 9999)]
        ok_bad, _ = verify_rational_pattern(tr, bad_va, [8, 9], res["model"])
        self.assertFalse(ok_bad)

    def test_water_filling_q14_ece_genetic_chains_cli_and_zero_static(self) -> None:
        """Verify water-filling simplex, decision-invariant int8 gate, Q14 policy, ECE, chains, CLI & AST policy."""
        # 1. Water-filling simplex projection preserves sum == 1 and floor
        proj = water_filling_simplex_project({"a": 100.0, "b": 0.0, "c": 0.0, "d": 1.0}, floor=0.1)
        self.assertAlmostEqual(sum(proj.values()), 1.0, places=9)
        for v in proj.values():
            self.assertGreaterEqual(v, 0.1 - 1e-9)

        # 2. WaterFillingComboRouter + decision-invariant int8 quantization + bounded weight-write gate
        router = WaterFillingComboRouter(registry=("brent_rho", "squfof", "pm1", "siqs"))
        router.set_layer_preference("study", "b48", ["squfof", "brent_rho", "pm1", "siqs"])
        router.set_layer_preference("byte_tree", "b48", ["squfof", "pm1", "brent_rho", "siqs"])
        router.observe_verified_winner("b48", "squfof")
        q_res = router.quantize_decision_invariant()
        self.assertTrue(q_res["admitted"] and q_res["decision_invariant"])
        self.assertEqual(q_res["quantized_bytes"], 4)
        # Small non-flipping delta accepted; huge delta (> 0.5) rejected
        ok_upd = router.propose_gated_weight_update("study", 0.05)
        self.assertTrue(ok_upd["accepted"])
        bad_upd = router.propose_gated_weight_update("study", 0.9)
        self.assertFalse(bad_upd["accepted"])

        # 3. Q14 signed int16 residue policy + reserved holdout isolation
        q14 = Q14ResiduePolicy()
        q14.reserve_evaluation([9999999967])
        blocked = q14.observe(9999999967, "mod16_24", 1.0, 2.0, verified=True, split="training")
        self.assertFalse(blocked["updated"])
        self.assertEqual(blocked["reason"], "reserved_evaluation_input")
        for n_tr in (100003 * 100019, 100043 * 100049, 100057 * 100069):
            obs = q14.observe(n_tr, "mod16_24", 0.8, 2.0, verified=True, split="training")
            self.assertTrue(obs["updated"])
            self.assertGreater(obs["changed_bitcount"], 0)
            self.assertEqual(obs["packed_bytes"], 40)  # 20 int16 features (1+8+8+3) = 40 bytes!
        pick = q14.choose(100103 * 100109)
        self.assertEqual(pick["view"], "mod16_24")

        # 4. Honest ECE calibration
        overconf = [(0.9, 1 if i < 6 else 0) for i in range(24)]  # 0.9 conf vs 0.25 acc -> ECE = 0.65
        cal = suggest_honest_calibration(overconf)
        self.assertGreater(cal["ece_before"], 0.5)
        self.assertLess(cal["ece_after"], 0.1)
        self.assertLess(cal["shift"], 0.0)

        # 5. Genetic factor-chain evolution
        n_ch = 100003 * 100019
        ev = evolve_factor_chains(
            n_ch,
            {
                "squfof": lambda x, _b: squfof_factor(x),
                "lehman": lambda x, _b: lehman_factor(x),
            },
            generations=2,
            population=4,
            seed=7,
        )
        self.assertIsNotNone(ev["champion"])
        self.assertTrue(ev["champion"]["fully_factored"])
        self.assertEqual(ev["champion"]["factors"], [100003, 100019])

        # 6. Hardened CLI Round 14 ops
        cli = HomonculusHubCLI(seed=0)
        r_shor = cli.handle_request({"op": "shor_factor", "n": 3233})
        self.assertTrue(r_shor["ok"] and r_shor["verified"] and r_shor["factors"] == [53, 61])
        r_pat = cli.handle_request({"op": "solve_pattern", "training": [[0, 1], [1, 4], [2, 11], [3, 22], [4, 37]], "validation": [[5, 56], [6, 79], [7, 106]], "predict_x": [8]})
        self.assertTrue(r_pat["ok"] and r_pat["verified_holdout"])
        r_ecm = cli.handle_request({"op": "batched_ecm", "mod": 1000003 * 1009, "a": 4, "b1": 256, "seeds": [7, 8, 9, 10]})
        self.assertTrue(r_ecm["ok"] and r_ecm["bit_identical_to_ref"])
        r_cal = cli.handle_request({"op": "calibrate", "pairs": [[0.9, 0]] * 20})
        self.assertTrue(r_cal["ok"] and r_cal["ece_before"] > 0.8)

        # 7. Strict Zero-Static AST Policy Audit on all Round 14 touched modules!
        pkg = Path(__file__).resolve().parent
        for mod_name in (
            "helix_gnfs_and_meta.py",
            "helix_math_bridge.py",
            "quadratic_sieve_portfolio.py",
            "unified_hub.py",
            "hub_cli.py",
        ):
            rep = audit_zero_static_policy(pkg / mod_name, {"a": 1.0}, {"a": 2.0})
            self.assertEqual(rep["static_uppercase_numeric_globals_found"], [], f"Static global found in {mod_name}")
            self.assertTrue(rep["passed"], f"Zero-static audit failed on {mod_name}")


if __name__ == "__main__":
    unittest.main()
