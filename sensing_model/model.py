"""CSI Activity ML Model Wrapper.

Trained Random Forest / Neural Net Classifier predicting activity class
and computing genuine model confidence from output softmax/class probabilities.
"""

from pathlib import Path
from typing import Dict, Any, Union, List, Tuple, Optional
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder

from sensing_model.feature_extraction import FEATURE_NAMES


class CSIActivityModel:
    """Data-driven ML Activity Recognition sensing model."""

    def __init__(self, n_estimators: int = 150, max_depth: int = 12, random_state: int = 42):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.classifier = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
        )
        self.is_trained: bool = False
        self.classes_: List[str] = []

    def fit(self, X: np.ndarray, y: List[str]) -> "CSIActivityModel":
        """Fit scaler, label encoder, and classifier on training dataset."""
        X_arr = np.asarray(X, dtype=float)
        y_encoded = self.label_encoder.fit_transform(y)
        self.classes_ = self.label_encoder.classes_.tolist()

        X_scaled = self.scaler.fit_transform(X_arr)
        self.classifier.fit(X_scaled, y_encoded)
        self.is_trained = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return probability matrix across all activity classes."""
        if not self.is_trained:
            raise RuntimeError("CSIActivityModel is not trained.")
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = np.expand_dims(X_arr, axis=0)

        X_scaled = self.scaler.transform(X_arr)
        return self.classifier.predict_proba(X_scaled)

    def predict(self, X: np.ndarray) -> Tuple[List[str], np.ndarray, List[Dict[str, float]]]:
        """
        Predict activity label, confidence (max class probability), and full per-class probabilities.
        Returns:
            predictions: List of class label strings
            confidence: Array of float values max(probs)
            class_probs: List of dicts mapping class name -> probability
        """
        probs = self.predict_proba(X)
        pred_indices = np.argmax(probs, axis=1)
        confidences = np.max(probs, axis=1)
        predictions = self.label_encoder.inverse_transform(pred_indices).tolist()

        per_class_probs = []
        for p in probs:
            p_dict = {str(self.classes_[i]): float(p[i]) for i in range(len(self.classes_))}
            per_class_probs.append(p_dict)

        return predictions, confidences, per_class_probs

    def save(self, path: Union[str, Path]) -> None:
        """Save trained model artifact."""
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        artifact = {
            "scaler": self.scaler,
            "label_encoder": self.label_encoder,
            "classifier": self.classifier,
            "is_trained": self.is_trained,
            "classes": self.classes_,
            "feature_names": FEATURE_NAMES,
        }
        joblib.dump(artifact, file_path)
        print(f"[Activity Model] Saved model artifact to {file_path}")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "CSIActivityModel":
        """Load trained model artifact."""
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"Activity model artifact not found at {file_path}")
        artifact = joblib.load(file_path)
        model = cls()
        model.scaler = artifact["scaler"]
        model.label_encoder = artifact["label_encoder"]
        model.classifier = artifact["classifier"]
        model.is_trained = artifact.get("is_trained", True)
        model.classes_ = artifact.get("classes", [])
        return model
