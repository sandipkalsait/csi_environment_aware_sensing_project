"""CSI Reliability Model Wrapper.

Trained Calibrated Selective Classifier predicting the probability that a sensing prediction is correct.
"""

from pathlib import Path
from typing import Dict, Any, Union, Tuple, Optional
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class CSIReliabilityModel:
    """Data-driven ML reliability and selective decision model."""

    def __init__(self, threshold: float = 0.65):
        self.scaler = StandardScaler()
        self.classifier = LogisticRegression(C=1.0, random_state=42)
        self.threshold: float = threshold
        self.is_trained: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray, threshold: float = 0.65) -> "CSIReliabilityModel":
        """Fit scaler and logistic regression meta-model on validation set."""
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=int)

        X_scaled = self.scaler.fit_transform(X_arr)
        self.classifier.fit(X_scaled, y_arr)
        self.threshold = threshold
        self.is_trained = True
        return self

    def predict_reliability_score(self, X: np.ndarray) -> np.ndarray:
        """Predict continuous reliability score P(prediction_is_correct) in [0, 1]."""
        if not self.is_trained:
            raise RuntimeError("CSIReliabilityModel is not trained.")
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = np.expand_dims(X_arr, axis=0)

        X_scaled = self.scaler.transform(X_arr)
        # Probability of class 1 (correct prediction)
        probs = self.classifier.predict_proba(X_scaled)[:, 1]
        return np.clip(probs, 0.0, 1.0)

    def evaluate_reliability(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return (reliability_scores, is_reliable_decisions).
        is_reliable = reliability_score >= threshold
        """
        scores = self.predict_reliability_score(X)
        decisions = scores >= self.threshold
        return scores, decisions

    def save(self, path: Union[str, Path]) -> None:
        """Save reliability model artifact."""
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        artifact = {
            "scaler": self.scaler,
            "classifier": self.classifier,
            "threshold": self.threshold,
            "is_trained": self.is_trained,
        }
        joblib.dump(artifact, file_path)
        print(f"[Reliability Model] Saved model artifact to {file_path}")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "CSIReliabilityModel":
        """Load reliability model artifact."""
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"Reliability model artifact not found at {file_path}")
        artifact = joblib.load(file_path)
        model = cls()
        model.scaler = artifact["scaler"]
        model.classifier = artifact["classifier"]
        model.threshold = artifact.get("threshold", 0.65)
        model.is_trained = artifact.get("is_trained", True)
        return model
