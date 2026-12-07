"""Round 9 Unit & Integrity Tests: Entropic Dissolution 4-Bit Cure, Strange-Loop Fixed Point,
Sierpinski-Walsh Duality, Riemann 30-Zero Resonance, Modular Beating & Zero-Static Audit.
"""
from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from homonculus.curvature_consolidation import (
    AdaptiveCurvatureConsolidator,
    dequantize_mlp_4bit,
    load_organism_unified_weights_readonly,
    predict_tanh_mlp,
    quantize_mlp_4bit,
)
from homonculus.fractal_soul_engine import (
    EntropicCurvatureAnnealer,
    four_strand_hologram_spectrum,
    modular_orbit_resonance,
    riemann_prime_resonance,
    strange_loop_self_distill_chain,
    verify_sierpinski_walsh_duality,
)
from homonculus.genome import audit_zero_static_policy


class TestRound9FractalSoul(unittest.TestCase):
    def test_entropic_dissolution_cures_4bit_shattering_and_zero_static(self) -> None:
        rng = np.random.Generator(np.random.PCG64(20261205))
        x_tr = rng.uniform(-1.0, 1.0, size=(384, 6))
        x_te = rng.uniform(-1.0, 1.0, size=(384, 6))

        def target_fn(x: np.ndarray) -> np.ndarray:
            return np.stack(
                [
                    np.sin(2.0 * x[:, 0]) + 0.5 * x[:, 1] * x[:, 2] - 0.3 * x[:, 3],
                    np.abs(x[:, 0] - x[:, 4]) + 0.4 * np.cos(1.5 * x[:, 5]),
                    0.6 * x[:, 1] ** 2 - 0.5 * x[:, 2] * x[:, 5] + 0.25 * x[:, 3],
                ],
                axis=1,
            )

        y_tr = target_fn(x_tr)
        y_te = target_fn(x_te)
        var_te = float(np.var(y_te))

        cons = AdaptiveCurvatureConsolidator(seed=7)
        init_w = {
            "encoder": rng.normal(0.0, 0.35, size=(6, 24)),
            "bias": np.zeros(24, dtype=np.float64),
            "head": rng.normal(0.0, 0.2, size=(24, 3)),
            "offset": np.zeros(3, dtype=np.float64),
        }
        rigid_w, _ = cons.fit_curvature_tree_lm(init_w, x_tr, y_tr, sweeps=14)
        q4_naive = quantize_mlp_4bit(rigid_w, mse_optimal_clip=False)
        nmse_naive = float(np.mean((predict_tanh_mlp(dequantize_mlp_4bit(q4_naive), x_te) - y_te) ** 2)) / var_te

        annealer = EntropicCurvatureAnnealer(seed=108)
        cured = annealer.entropic_soul_distill_4bit(rigid_w, x_tr, y_tr, dissolve_sweeps=5, reintegrate_sweeps=12)
        nmse_cured = float(np.mean((predict_tanh_mlp(cured["weights_int4_deq"], x_te) - y_te) ** 2)) / var_te

        self.assertEqual(cured["weight_bytes_int4"], 122)
        self.assertGreater(cured["norm_dissolution_ratio"], 5.0)
        self.assertLess(nmse_cured, 0.025)
        self.assertLess(nmse_cured * 10.0, nmse_naive)

        src = Path(__file__).resolve().parent / "fractal_soul_engine.py"
        rep = audit_zero_static_policy(src, annealer.initial_meta_snapshot, annealer.meta)
        self.assertEqual(rep["static_uppercase_numeric_globals_found"], [])
        self.assertTrue(rep["passed"], f"Zero-static audit failed: {rep}")

    def test_strange_loop_autopoietic_fixed_point_demo_v1(self) -> None:
        w_path = Path(__file__).resolve().parents[1] / "organism_unified" / "artifacts" / "demo-v1" / "factor_profile.weights.json"
        if not w_path.exists():
            self.skipTest("demo-v1 weights absent")
        loaded = load_organism_unified_weights_readonly(
            w_path,
            expected_sha256="f9180cbc45a07093965f00b1c5e1d7112ed65b5909755db10620aa7550dec014",
        )
        rng = np.random.Generator(np.random.PCG64(999))
        x_eval = rng.normal(0.0, 1.0, size=(512, 6))
        chain = strange_loop_self_distill_chain(
            loaded["tensors"], x_eval, generations=5, n_dream_samples=384, seed=42, ridge=1e-4
        )
        self.assertEqual(len(chain), 5)
        self.assertEqual(chain[-1]["weight_bytes_int4"], 122)
        self.assertGreater(chain[-1]["r2_soul_invariance"], 0.995)
        self.assertLess(chain[-1]["step_nmse_drift"], 1e-6)

    def test_sierpinski_walsh_duality_and_4strand_hologram(self) -> None:
        for u in (0, 1, 7, 85, 170, 219, 255):
            res = verify_sierpinski_walsh_duality(8, u)
            self.assertTrue(res["duality_exact"])
            self.assertEqual(res["uncertainty_product"], 256)

        h_cancel = four_strand_hologram_spectrum(8, 0b10000000, 0b10000000)
        self.assertEqual(h_cancel["nonzero_walsh_modes"], 0)
        self.assertEqual(h_cancel["normalized_spectral_entropy"], 0.0)

        h_turb = four_strand_hologram_spectrum(8, 0b10110110, 0b01101101)
        self.assertGreater(h_turb["normalized_spectral_entropy"], 0.5)

    def test_riemann_30zero_resonance_and_modular_orbit(self) -> None:
        r = riemann_prime_resonance(x_max=100, n_zeros=30)
        self.assertGreater(r["mean_prime_power_wave"], 3.0)
        self.assertLess(r["mean_composite_wave"], -1.0)
        self.assertGreater(r["prime_power_rank_auc"], 0.85)

        orb = modular_orbit_resonance(101, 211, c=1, steps=512)
        self.assertEqual(orb["period_mod_p"], 9)
        self.assertEqual(orb["period_mod_q"], 6)
        self.assertGreater(orb["fft_peak_to_mean_ratio"], 8.0)


if __name__ == "__main__":
    unittest.main()
