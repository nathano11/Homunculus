"""Round 20 - Learner <-> engine integration tests.

Covers: engine capability report (Rust kernels / 242 Weber discriminants / IBDWT),
packed int2 skill export with honest lossy metrics, int2 inference, rolling-CRC32
learner checkpoints with fail-closed tamper rejection, the extended 280+ bit
portfolio envelope, and the JSONL engine_report / frontier_prove ops.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from homonculus.genome import audit_zero_static_policy
from homonculus.hub_cli import HomonculusHubCLI
from homonculus.quadratic_sieve_portfolio import AdaptiveFactorPortfolio
from homonculus.unified_hub import HomonculusHub


class TestRound20LearnerEngineIntegration(unittest.TestCase):
    def test_engine_report_capabilities(self) -> None:
        hub = HomonculusHub()
        report = hub.engine_report()
        self.assertEqual(report["weber_extended_polynomials"], 126)
        self.assertEqual(report["weber_total_discriminants"], 242)
        self.assertIsInstance(report["rust_kernels_active"], bool)
        self.assertTrue(report["ibdwt_fft"])
        self.assertEqual(report["checkpoint_guard"], "rolling_crc32")
        self.assertEqual(report["skills_registered"], 0)

    def test_int2_skill_export_and_inference(self) -> None:
        hub = HomonculusHub()
        rng = np.random.default_rng(7)
        x = rng.uniform(-1.0, 1.0, size=(160, 6))
        y = np.sin(1.3 * x[:, :1]) + 0.5 * np.tanh(x[:, 1:2])
        rec = hub.learn_neural_skill("r20", x, y, sweeps=3, quantize_2bit=True)
        self.assertIsNotNone(rec["weights_int2"])
        metrics = rec["int2_metrics"]
        self.assertTrue(metrics["lossy"])
        self.assertFalse(metrics["decision_invariant"])
        self.assertLessEqual(metrics["weight_bytes_int2"], 200)
        self.assertLess(metrics["calibration_r2"], 1.0)
        self.assertIsNotNone(rec["train_mse_int2"])
        pred = hub.predict_skill("r20", x[:5], precision="int2")
        self.assertEqual(pred.shape, (5, 1))
        refreshed = hub.quantize_skill_int2("r20", x, y)
        self.assertEqual(refreshed["name"], "r20")
        self.assertGreater(refreshed["compression_vs_f64"], 1.0)

    def test_rolling_checkpoint_restores_and_rejects_tamper(self) -> None:
        hub = HomonculusHub()
        rng = np.random.default_rng(11)
        x = rng.uniform(-1.0, 1.0, size=(80, 4))
        y = np.cos(x[:, :1])
        hub.learn_neural_skill("ckpt", x, y, sweeps=2)
        before = hub.predict_skill("ckpt", x[:7], precision="float64")
        with tempfile.TemporaryDirectory() as td:
            path = str(Path(td) / "learner_state")
            info = hub.save_learner_state(path)
            self.assertGreaterEqual(info["tensors"], 4)
            restored = HomonculusHub()
            loaded = restored.load_learner_state(path)
            self.assertEqual(loaded["names"], ["ckpt"])
            after = restored.predict_skill("ckpt", x[:7], precision="float64")
            self.assertTrue(np.array_equal(before, after))
            meta_path = Path(path + ".meta.json")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["crc32"] = int(meta["crc32"]) ^ 1
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaises(ValueError):
                restored.load_learner_state(path)

    def test_frontier_envelope_extended_to_340_bits(self) -> None:
        portfolio = AdaptiveFactorPortfolio()
        polys_303, budget_303 = portfolio._frontier_qs_params(303, 1800.0)
        self.assertGreaterEqual(polys_303, 3_000_000)
        self.assertLessEqual(budget_303, 1800.0)
        polys_279, budget_279 = portfolio._frontier_qs_params(279, 900.0)
        self.assertGreaterEqual(polys_279, 1_800_000)
        self.assertLessEqual(budget_279, 900.0)
        polys_small, _ = portfolio._frontier_qs_params(120, 20.0)
        self.assertEqual(polys_small, portfolio.meta["mpqs_max_polys"])
        polys_315, budget_315 = portfolio._frontier_qs_params(315, 1800.0)
        self.assertGreaterEqual(polys_315, 4_500_000)
        self.assertLessEqual(budget_315, 1800.0)

    def test_cli_engine_report_and_frontier_prove(self) -> None:
        cli = HomonculusHubCLI()
        report = cli.handle_request({"op": "engine_report"})
        self.assertTrue(report["ok"])
        self.assertEqual(report["report"]["weber_total_discriminants"], 242)
        proof = cli.handle_request({
            "op": "frontier_prove",
            "n": "633825300114114700748353858799",
            "budget_s": 10.0,
        })
        self.assertTrue(proof["ok"])
        self.assertTrue(proof["proven"])
        self.assertTrue(proof["certificate_verified"])

    def test_zero_static_policy_round20_modules(self) -> None:
        pkg = Path(__file__).resolve().parent
        for name in ("learner_engines.py", "unified_hub.py", "hub_cli.py", "quadratic_sieve_portfolio.py"):
            report = audit_zero_static_policy(pkg / name, {"a": 1.0}, {"a": 2.0})
            self.assertEqual(report["static_uppercase_numeric_globals_found"], [])
            self.assertTrue(report["passed"])


if __name__ == "__main__":
    unittest.main()
