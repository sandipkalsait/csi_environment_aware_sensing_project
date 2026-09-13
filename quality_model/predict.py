"""Quality Model Prediction Interface.

Loads trained quality model artifact from models/quality/quality_model.joblib
and predicts signal quality score in range [0, 1].
"""

from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np

from quality_model.feature_extraction import calculate_quality_features, extract_quality_feature_vector
from quality_model.model import CSIQualityModel

_CACHED_MODEL: Optional[CSIQualityModel] = None
DEFAULT_MODEL_PATH = Path("models/quality/quality_model.joblib")


def get_quality_model(model_path: Path = DEFAULT_MODEL_PATH) -> Optional[CSIQualityModel]:
    """Retrieve or load cached trained quality model."""
    global _CACHED_MODEL
    if _CACHED_MODEL is not None:
        return _CACHED_MODEL

    if model_path.exists():
        try:
            _CACHED_MODEL = CSIQualityModel.load(model_path)
            return _CACHED_MODEL
        except Exception as e:
            print(f"[Quality Model Predict] Warning loading model: {e}")
            return None
    return None


def calculate_baseline_quality_score(features: Dict[str, float]) -> float:
    """BASELINE / RULE-BASED quality score formula."""
    packet_score = 1.0 - features["packet_loss_ratio"]
    missing_score = 1.0 - features["missing_csi_ratio"]
    score = (
        0.25 * features["snr_score"]
        + 0.20 * features["noise_score"]
        + 0.20 * features["stability"]
        + 0.15 * packet_score
        + 0.10 * missing_score
        + 0.10 * features["variance_score"]
    )
    return round(max(0.0, min(1.0, score)), 4)


def predict_quality_score(
    csi: np.ndarray,
    raw_csi: Optional[np.ndarray] = None,
    metadata: Optional[Dict[str, Any]] = None,
    use_ml_model: bool = True,
) -> float:
    """Predict 0-1 quality score using trained ML model (or fallback baseline if untrained)."""
    features = calculate_quality_features(csi, raw_csi=raw_csi, metadata=metadata)

    if use_ml_model:
        model = get_quality_model()
        if model is not None and model.is_trained:
            feat_vec = extract_quality_feature_vector(csi, raw_csi=raw_csi, metadata=metadata)
            pred = float(model.predict(feat_vec)[0])
            return round(max(0.0, min(1.0, pred)), 4)

    return calculate_baseline_quality_score(features)
