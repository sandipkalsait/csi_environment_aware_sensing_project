"""Unit & Integration Tests for End-to-End Pipeline."""

import unittest
from pathlib import Path
import numpy as np

from pipeline import run_csi_sensing_pipeline
from data.loaders.esp32_loader import ESP32Loader


class TestPipeline(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.clean_csi = 15.0 + self.rng.normal(0, 0.2, (200, 32))
        self.noisy_csi = self.rng.normal(0, 10.0, (200, 32))

    def test_pipeline_clean_csi(self):
        res = run_csi_sensing_pipeline(self.clean_csi, reliability_threshold=0.60, use_ml=True)

        self.assertIn("quality_score", res)
        self.assertIn("confidence", res)
        self.assertIn("reliability_score", res)
        self.assertIn("prediction", res)
        self.assertIn("dashboard", res)
        self.assertGreaterEqual(res["quality_score"], 0.0)

    def test_pipeline_noisy_csi_suppression(self):
        res = run_csi_sensing_pipeline(self.noisy_csi, reliability_threshold=0.60, use_ml=True)

        self.assertIn("dashboard", res)
        # Extreme noise should result in suppressed output or lower reliability
        if not res["dashboard"]["show_result"]:
            self.assertTrue(res["dashboard"]["suppressed_result"])
            self.assertGreater(len(res["dashboard"]["suppression_reasons"]), 0)

    def test_pipeline_on_esp32_sample_file(self):
        sample_path = Path("data/raw/esp32/test")
        sample_dirs = [d for d in sample_path.glob("*") if d.is_dir()]
        if sample_dirs:
            csv_path = sample_dirs[0] / "csi_raw.csv"
            loader = ESP32Loader()
            session = loader.load_session(csv_path)
            res = run_csi_sensing_pipeline(session.amplitude, reliability_threshold=0.60, use_ml=True)
            self.assertIsNotNone(res["prediction"])
            self.assertIn(res["reliability_check"]["decision"], ["RELIABLE", "UNRELIABLE"])


if __name__ == "__main__":
    unittest.main()
