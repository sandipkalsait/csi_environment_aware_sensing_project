"""Reliability Score Module.

Provides both ML-trained selective risk prediction and baseline reliability scoring.
"""

from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import numpy as np

from reliability.model import CSIReliabilityModel

_CACHED_RELIABILITY_MODEL: Optional[CSIReliabilityModel] = None
DEFAULT_RELIABILITY_MODEL_PATH = Path("models/reliability/reliability_model.joblib")


def get_reliability_model(model_path: Path = DEFAULT_RELIABILITY_MODEL_PATH) -> Optional[CSIReliabilityModel]:
    """Retrieve or load cached trained reliability model."""
    global _CACHED_RELIABILITY_MODEL
    if _CACHED_RELIABILITY_MODEL is not None:
        return _CACHED_RELIABILITY_MODEL

    if model_path.exists():
        try:
            _CACHED_RELIABILITY_MODEL = CSIReliabilityModel.load(model_path)
            return _CACHED_RELIABILITY_MODEL
        except Exception as e:
            print(f"[Reliability Model Predict] Warning loading model: {e}")
            return None
    return None


def calculate_baseline_reliability(quality_score: float, confidence: float, context: Optional[Dict[str, Any]] = None) -> float:
    """BASELINE / RULE-BASED reliability formula."""
    context = context or {}
    context_score = float(context.get("context_score", context.get("stability", 0.5)))
    interference = float(context.get("dynamic_interference", 0.0))
    score = (
        0.45 * float(quality_score)
        + 0.35 * float(confidence)
        + 0.20 * context_score
        - 0.05 * max(interference - 0.70, 0.0)
    )
    return round(float(max(0.0, min(1.0, score))), 4)


def calculate_reliability(
    quality_score: float,
    confidence: float,
    context: Optional[Dict[str, Any]] = None,
    quality_features: Optional[Dict[str, Any]] = None,
    use_ml: bool = True,
) -> float:
    """Calculate 0-1 reliability score using trained ML meta-model or baseline formula."""
    if use_ml:
        model = get_reliability_model()
        if model is not None and model.is_trained:
            q_feat = quality_features or {}
            feat_vec = np.array([[
                float(quality_score),
                float(confidence),
                float(q_feat.get("noise", 0.0)),
                float(q_feat.get("stability", 0.5)),
                float(q_feat.get("packet_loss_ratio", 0.0)),
                float(q_feat.get("missing_csi_ratio", 0.0)),
            ]])
            score = float(model.predict_reliability_score(feat_vec)[0])
            return round(float(score), 4)

    return calculate_baseline_reliability(quality_score, confidence, context=context)


def reliability_check(reliability_score: float, threshold: float = 0.60) -> Dict[str, Any]:
    """Perform final reliable vs unreliable decision check."""
    reliable = reliability_score >= threshold
    return {
        "score": round(float(reliability_score), 4),
        "threshold": round(float(threshold), 4),
        "reliable": reliable,
        "decision": "RELIABLE" if reliable else "UNRELIABLE",
        "action": "SHOW_RESULT" if reliable else "SUPPRESS_RESULT",
    }
