"""Round 16 — Unit, Mathematical Equivalence, Tamper & Zero-Static Tests for:
  1. 116-Discriminant Weber Class Polynomial ECPP (h=7 D=-71 & h=10 D=-119 + unstructured 300b + 4423b M4423),
  2. Vectorized NumPy `uint64` SGE-Core GF(2) Nullspace (`n_surv >= 512` path),
  3. 61-Byte Packed 2-Bit (`int2`, 31.87x compression) Neural Soul on read-only `demo-v1`,
  4. Zero-Static AST Policy Audit on all upgraded Round 16 modules.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import random
import unittest

import numpy as np

from homonculus.curvature_consolidation import (
    dequantize_mlp_2bit,
    load_organism_unified_weights_readonly,
    predict_tanh_mlp,
    quantize_mlp_2bit_calibrated,
)
from homonculus.genome import audit_zero_static_policy
from homonculus.helix_math_bridge import (
    _ecpp_single_step,
    ecpp_prove_prime,
    verify_ecpp_certificate,
)
from homonculus.quadratic_sieve_portfolio import is_probable_prime, sieve_primes_upto
from homonculus.siqs_engine import _gf2_nullspace


class TestRound16WeberUint64Int2(unittest.TestCase):
    def test_weber_h7_h10_unstructured_300b_and_m4423(self) -> None:
        """Verify Weber degree-7 (D=-71), degree-10 (D=-119), unstructured 300-bit prime & 4,423-bit M4423."""
        small_p = sieve_primes_upto(40000)
        for d_web, p_val in ((-71, 4722366500461831274567), (-119, 4722366493040127776219)):
            self.assertTrue(is_probable_prime(p_val))
            st = _ecpp_single_step(p_val, small_p, (d_web,), None)
            self.assertIsNotNone(st)
            assert st is not None
            self.assertEqual(st["status"], "step_proven")
            self.assertEqual(st["d"], d_web)
            st["step_type"] = "ecpp_gk"
            sub = ecpp_prove_prime(int(st["q"]), time_budget_s=8.0)
            self.assertTrue(sub["proven"])
            cert = {"n": str(p_val), "proven": True, "method": f"weber_{d_web}", "steps": [st] + sub["steps"]}
            self.assertTrue(verify_ecpp_certificate(p_val, cert))
            bad = deepcopy(cert)
            bad["steps"][0]["order_m"] = int(bad["steps"][0]["order_m"]) + 2
            self.assertFalse(verify_ecpp_certificate(p_val, bad))

        # Unstructured 300-bit prime (91 digits) proven by pure 116-discriminant recursive ECPP
        p300 = (1 << 299) + 2718281828459045235360287471352662497757
        while not is_probable_prime(p300):
            p300 += 2
        c300 = ecpp_prove_prime(p300, max_depth=32, time_budget_s=20.0)
        self.assertTrue(c300["proven"])
        self.assertTrue(verify_ecpp_certificate(p300, c300))

        # 4,423-bit Mersenne prime M4423 (1,332 digits!)
        m4423 = (1 << 4423) - 1
        c4423 = ecpp_prove_prime(m4423, time_budget_s=15.0)
        self.assertTrue(c4423["proven"])
        self.assertTrue(verify_ecpp_certificate(m4423, c4423))

    def test_uint64_vectorized_sge_gf2_exact_core(self) -> None:
        """Force `n_surv >= 512` to exercise the exact SIMD uint64 GF(2) elimination path."""
        rng = random.Random(1616)
        n_cols = 580
        n_rows = 660
        rows: list[int] = []
        # High-enough column degree (weight ~14) so virtually all 660 rows survive SGE -> triggers uint64 core!
        for _ in range(n_rows):
            m = 0
            for _ in range(14):
                m ^= 1 << rng.randrange(n_cols)
            rows.append(m)
        deps = _gf2_nullspace(rows)
        self.assertGreaterEqual(len(deps), 60)
        for dep in deps[:40]:
            self.assertGreater(dep, 0)
            acc = 0
            tmp = dep
            while tmp:
                lsb = tmp & -tmp
                acc ^= rows[lsb.bit_length() - 1]
                tmp ^= lsb
            self.assertEqual(acc, 0, "uint64 vectorized GF(2) emitted non-zero dependency!")

    def test_61byte_int2_neural_soul_demo_v1_and_zero_static(self) -> None:
        """Verify 61-byte 2-bit packed MLP (31.87x compression) achieves R^2 > 0.97 on read-only demo-v1."""
        root = Path(__file__).resolve().parents[1]
        demo_path = root / "organism_unified" / "artifacts" / "demo-v1" / "factor_profile.weights.json"
        bundle = load_organism_unified_weights_readonly(
            demo_path,
            expected_sha256="f9180cbc45a07093965f00b1c5e1d7112ed65b5909755db10620aa7550dec014",
        )
        w_ref = bundle["tensors"]
        rng = np.random.default_rng(16)
        x_cal = rng.uniform(-1.0, 1.0, size=(1200, 6))
        x_te = rng.uniform(-1.0, 1.0, size=(1200, 6))
        y_te = predict_tanh_mlp(w_ref, x_te)

        pkg = quantize_mlp_2bit_calibrated(w_ref, x_cal, None, polish_passes=2)
        self.assertEqual(pkg["weight_bytes_int2"], 61)
        deq = dequantize_mlp_2bit(pkg)
        pred = predict_tanh_mlp(deq, x_te)
        nmse = float(np.mean((pred - y_te) ** 2) / np.var(y_te))
        r2 = 1.0 - nmse
        self.assertGreater(r2, 0.97, f"61B int2 R^2 dropped too low: {r2}")

        # Zero-Static AST Policy Audit on all Round 16 upgraded files
        pkg_dir = Path(__file__).resolve().parent
        for mod_name in (
            "siqs_engine.py",
            "helix_math_bridge.py",
            "curvature_consolidation.py",
            "quadratic_sieve_portfolio.py",
        ):
            rep = audit_zero_static_policy(pkg_dir / mod_name, {"a": 1.0}, {"a": 2.0})
            self.assertEqual(rep["static_uppercase_numeric_globals_found"], [], f"Static global in {mod_name}")
            self.assertTrue(rep["passed"], f"Zero-static audit failed on {mod_name}")


if __name__ == "__main__":
    unittest.main()
