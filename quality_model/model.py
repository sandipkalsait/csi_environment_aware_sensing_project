"""CSI Signal Quality ML Model Wrapper.

Trained Random Forest / Gradient Boosting regressor predicting signal quality in range [0, 1].
"""

from pathlib import Path
from typing import Dict, Any, Union, Optional
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from quality_model.feature_extraction import QUALITY_FEATURE_NAMES


class CSIQualityModel:
    """Data-driven ML signal quality scoring model."""

    def __init__(self, n_estimators: int = 100, max_depth: int = 10, random_state: int = 42):
        self.scaler = StandardScaler()
        self.regressor = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
        )
        self.is_trained: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CSIQualityModel":
        """Fit scaler and regression model on training features X and targets y."""
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)

        X_scaled = self.scaler.fit_transform(X_arr)
        self.regressor.fit(X_scaled, y_arr)
        self.is_trained = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict 0-1 signal quality score."""
        if not self.is_trained:
            raise RuntimeError("Model is not trained. Fit the model or load saved weights first.")
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = np.expand_dims(X_arr, axis=0)

        X_scaled = self.scaler.transform(X_arr)
        preds = self.regressor.predict(X_scaled)
        return np.clip(preds, 0.0, 1.0)

    def save(self, path: Union[str, Path]) -> None:
        """Save model artifact to disk."""
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        artifact = {
            "scaler": self.scaler,
            "regressor": self.regressor,
            "is_trained": self.is_trained,
            "feature_names": QUALITY_FEATURE_NAMES,
        }
        joblib.dump(artifact, file_path)
        print(f"[Quality Model] Saved model artifact to {file_path}")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "CSIQualityModel":
        """Load model artifact from disk."""
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"Quality model artifact not found at {file_path}")
        artifact = joblib.load(file_path)
        model = cls()
        model.scaler = artifact["scaler"]
        model.regressor = artifact["regressor"]
        model.is_trained = artifact.get("is_trained", True)
        return model
