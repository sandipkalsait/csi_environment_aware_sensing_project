"""Unit Tests for Trained ML Models & Inference Interfaces."""

import unittest
import numpy as np

from quality_model.predict import predict_quality_score, get_quality_model
from sensing_model.predict import predict_activity, get_activity_model
from reliability.reliability_score import calculate_reliability, reliability_check, get_reliability_model


class TestMLModels(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.sample_csi = 15.0 + self.rng.normal(0, 0.2, (100, 32))

    def test_quality_model_loaded(self):
        q_model = get_quality_model()
        self.assertIsNotNone(q_model)
        self.assertTrue(q_model.is_trained)

    def test_predict_quality_score_range(self):
        score = predict_quality_score(self.sample_csi, use_ml_model=True)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_activity_model_loaded(self):
        act_model = get_activity_model()
        self.assertIsNotNone(act_model)
        self.assertTrue(act_model.is_trained)

    def test_predict_activity_output(self):
        res = predict_activity(self.sample_csi, use_ml=True)
        self.assertIn("activity", res)
        self.assertIn("confidence", res)
        self.assertIn("class_probabilities", res)
        self.assertGreaterEqual(res["confidence"], 0.0)
        self.assertLessEqual(res["confidence"], 1.0)
        self.assertEqual(res["model_type"], "Trained Random Forest Classifier")

    def test_reliability_model_loaded(self):
        rel_model = get_reliability_model()
        self.assertIsNotNone(rel_model)
        self.assertTrue(rel_model.is_trained)

    def test_calculate_reliability_range(self):
        score = calculate_reliability(quality_score=0.85, confidence=0.92, use_ml=True)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)

        check = reliability_check(score, threshold=0.60)
        self.assertIn(check["decision"], ["RELIABLE", "UNRELIABLE"])


if __name__ == "__main__":
    unittest.main()
