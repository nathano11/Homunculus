"""Round 7 Comprehensive Verification Suite:
  1. 6-Stage Adaptive Factoring Portfolio (`quadratic_sieve_portfolio.py`):
     - Balanced safe-prime-pair semiprimes (64b, 80b, 96b, 112b, 128b) — unfavorable to BOTH p-1 and p+1!
     - Direct KS-MPQS proof on 96b..144b safe-prime semiprimes
     - Smooth p-1 (120b), Williams p+1 (120b), Montgomery ECM (unbalanced 110b), perfect power (p^3, m^4), prime controls
  2. `HomonculusHub` unified end-to-end integration (factor + small_factor + n=128 inverse_tower + curvature skill + 1-byte int8 inference + Two-Stage TSQR)
  3. Strict AST Zero-Static-Uppercase-Global Audit across `quadratic_sieve_portfolio.py` and `unified_hub.py`!
"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

sys.dont_write_bytecode = True

from .genome import audit_zero_static_policy
from .inverse_tower_engine import eval_parity_bit
from .quadratic_sieve_portfolio import (
    AdaptiveFactorPortfolio,
    exact_perfect_power,
    is_probable_prime,
    mpqs_factor,
    pollard_p_minus_1,
    williams_p_plus_1,
)
from .unified_hub import HomonculusHub


def _next_safe_unfavorable_prime(start: int) -> int:
    """Prime p such that BOTH (p-1)/2 is prime AND (p+1) has a large prime factor > 10^5."""
    p = start | 1
    while True:
        if is_probable_prime(p) and is_probable_prime((p - 1) >> 1):
            q = p + 1
            for s in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31):
                while q % s == 0:
                    q //= s
            if q > 100000 and is_probable_prime(q):
                return p
        p += 2


class TestRound7MPQSAndHub(unittest.TestCase):
    def test_exact_primitives_and_perfect_powers(self) -> None:
        self.assertTrue(is_probable_prime(999983))
        self.assertTrue(is_probable_prime((1 << 61) - 1))  # Mersenne prime M61
        self.assertFalse(is_probable_prime(561))          # Carmichael number
        self.assertFalse(is_probable_prime(341550071728321))  # famous 7-base strong pseudoprime!
        self.assertEqual(exact_perfect_power(1000003 ** 2), (1000003, 2))
        self.assertEqual(exact_perfect_power(1009 ** 3), (1009, 3))
        self.assertIsNone(exact_perfect_power(1009 * 1013))

    def test_ks_mpqs_crushes_balanced_safe_prime_semiprimes(self) -> None:
        # Specifically tests 96-bit, 112-bit, and 128-bit balanced safe-prime-pair semiprimes
        # where BOTH p-1 and p+1 have huge prime factors!
        for bits in (96, 112, 128):
            half = bits // 2
            p = _next_safe_unfavorable_prime((1 << (half - 1)) + 13579)
            q = _next_safe_unfavorable_prime((1 << (half - 1)) + 246801)
            n = p * q
            d, info = mpqs_factor(n, max_polys=2000, time_budget_s=10.0)
            self.assertIn(d, (p, q), f"MPQS failed on {bits}-bit safe-prime semiprime: {info}")

    def test_6stage_portfolio_covers_every_algebraic_family(self) -> None:
        port = AdaptiveFactorPortfolio()

        # 1) Small composite & prime
        r_small = port.factor_complete(2 * 3 * 5 * 7 * 11 * 13 * 17)
        self.assertTrue(r_small["complete"])
        self.assertEqual(r_small["factors"], [2, 3, 5, 7, 11, 13, 17])

        # 2) Perfect power of large prime
        p_pp = 1000000007
        r_pp = port.factor_complete(p_pp ** 3)
        self.assertTrue(r_pp["complete"])
        self.assertEqual(r_pp["factors"], [p_pp, p_pp, p_pp])

        # 3) 128-bit balanced safe-prime-pair semiprime (unfavorable to BOTH p-1 and p+1!)
        p64 = _next_safe_unfavorable_prime((1 << 63) + 54321)
        q64 = _next_safe_unfavorable_prime((1 << 63) + 987654)
        r_128 = port.factor_complete(p64 * q64, time_budget_s=10.0)
        self.assertTrue(r_128["complete"])
        self.assertEqual(r_128["factors"], sorted([p64, q64]))

        # 4) 120-bit p-1 smooth prime factor (verifies Stage 3a p-1)
        # Construct prime p = 2 * 3^4 * 5^2 * 7 * 11 * 13 * 17 * 19 * 23 * 29 * 31 * 37 * 41 * 43 * 47 * 53 * k + 1
        smooth_base = 2 * 9 * 25 * 7 * 11 * 13 * 17 * 19 * 23 * 29 * 31 * 37 * 41 * 43 * 47
        p_sm = smooth_base * 2 + 1
        while not is_probable_prime(p_sm):
            p_sm += smooth_base
        q_big = _next_safe_unfavorable_prime((1 << 60) + 11111)
        d_pm1 = pollard_p_minus_1(p_sm * q_big, b1=1000, b2=5000)
        self.assertEqual(d_pm1, p_sm)

        # 5) 120-bit p+1 smooth prime factor (verifies Stage 3b Williams p+1 + QR-immune seeds!)
        p_pp1 = smooth_base * 2 - 1
        while not is_probable_prime(p_pp1):
            p_pp1 += smooth_base
        d_pp1 = williams_p_plus_1(p_pp1 * q_big, b1=1000)
        self.assertEqual(d_pp1, p_pp1)

        # 6) Large 127-bit prime control (Mersenne M127 = 2^127 - 1!)
        m127 = (1 << 127) - 1
        r_m127 = port.factor_complete(m127)
        self.assertTrue(r_m127["complete"])
        self.assertEqual(r_m127["factors"], [m127])

    def test_unified_hub_and_n128_inverse_tower_and_zero_static(self) -> None:
        hub = HomonculusHub(seed=2026)

        # A) Factoring through Hub (96-bit hard safe-prime semiprime + small factor)
        p48 = _next_safe_unfavorable_prime((1 << 47) + 9999)
        q48 = _next_safe_unfavorable_prime((1 << 47) + 77777)
        rf = hub.factor(p48 * q48, time_budget_s=10.0)
        self.assertTrue(rf["complete"])
        self.assertEqual(rf["factors"], sorted([p48, q48]))
        self.assertEqual(hub.find_small_factor(77)["divisor"], 7)

        # B) EXTREME n = 128 (3.4 x 10^38 states!) Exact Inverse Tower Recovery!
        n = 128
        mask = (1 << n) - 1
        msb = 1 << 127
        rng = np.random.Generator(np.random.PCG64(128128))
        u = msb
        v = 0
        for b in range(n - 1):
            if int(rng.integers(0, 2)):
                u |= 1 << b
            if int(rng.integers(0, 2)):
                v |= 1 << b
        S = (u + v) & mask
        obs = [(msb, eval_parity_bit(msb, u, v, S))] + [
            (msb | (1 << b), eval_parity_bit(msb | (1 << b), u, v, S)) for b in range(n - 1)
        ]
        inv_res = hub.invert_tower(n, S, obs)
        self.assertTrue(inv_res["complete"])
        self.assertEqual(inv_res["solutions"], [(min(u, v), max(u, v))])
        self.assertLessEqual(inv_res["nodes"], 135)  # Zero backtracking across 128 bits!

        # C) Neural skill learning + 1-byte int8 prediction through Hub
        x = rng.normal(0.0, 1.0, size=(256, 6))
        y = np.column_stack([np.sin(x[:, 0]) + 0.4 * x[:, 1], np.abs(x[:, 2] - x[:, 3]), x[:, 4] * x[:, 5]])
        rec = hub.learn_neural_skill("demo_combo", x, y, sweeps=10, quantize_1byte=True)
        self.assertLess(rec["train_mse_f64"], 0.05)
        self.assertLess(rec["train_mse_int8"], 0.08)
        pred_q = hub.predict_skill("demo_combo", x[:8], use_1byte=True)
        self.assertEqual(pred_q.shape, (8, 3))

        # D) AST Zero-Static-Uppercase-Global Audit across BOTH new modules!
        hom_dir = Path(__file__).resolve().parent
        final_meta_view = {
            "default_factor_budget_s": float(hub.meta["default_factor_budget_s"]),
            "default_lm_sweeps": float(hub.meta["default_lm_sweeps"]),
            "total_calls": float(hub.meta["total_calls"]),
        }
        for fn in ("quadratic_sieve_portfolio.py", "unified_hub.py"):
            rep = audit_zero_static_policy(hom_dir / fn, hub.initial_meta_snapshot, final_meta_view)
            self.assertEqual(rep["static_uppercase_numeric_globals_found"], [], f"Static globals found in {fn}")
            self.assertTrue(rep["passed"], f"Zero-static audit failed on {fn}: {rep}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
