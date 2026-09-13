"""Sensing Model Prediction Interface.

Loads trained activity model artifact from models/sensing/activity_model.joblib
and outputs data-driven activity prediction, true model confidence (max class probability),
and per-class probability distribution.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from typing import Dict, Any, Tuple, Optional
import numpy as np

from sensing_model.feature_extraction import extract_window_features
from sensing_model.model import CSIActivityModel

_CACHED_ACTIVITY_MODEL: Optional[CSIActivityModel] = None
DEFAULT_ACTIVITY_MODEL_PATH = Path("models/sensing/activity_model.joblib")


def get_activity_model(model_path: Path = DEFAULT_ACTIVITY_MODEL_PATH) -> Optional[CSIActivityModel]:
    """Retrieve or load cached trained activity sensing model."""
    global _CACHED_ACTIVITY_MODEL
    if _CACHED_ACTIVITY_MODEL is not None:
        return _CACHED_ACTIVITY_MODEL

    if model_path.exists():
        try:
            _CACHED_ACTIVITY_MODEL = CSIActivityModel.load(model_path)
            return _CACHED_ACTIVITY_MODEL
        except Exception as e:
            print(f"[Activity Model Predict] Warning loading model: {e}")
            return None
    return None


def predict_activity(
    csi_window: np.ndarray,
    fs: float = 20.0,
    use_ml: bool = True,
) -> Dict[str, Any]:
    """
    Predict activity class and confidence from CSI window matrix (n_frames, n_subcarriers).
    Returns dictionary with:
    - prediction: activity string
    - confidence: float max(probabilities)
    - class_probabilities: dict mapping class -> prob
    """
    win = np.asarray(csi_window, dtype=float)
    if win.ndim != 2:
        raise ValueError("csi_window must be 2D array: n_frames x n_subcarriers.")

    feat_vec = extract_window_features(win, fs=fs)

    if use_ml:
        model = get_activity_model()
        if model is not None and model.is_trained:
            preds, confs, per_class_probs = model.predict(feat_vec)
            top_class = preds[0]
            top_conf = float(confs[0])
            probs_dict = per_class_probs[0]

            return {
                "activity": top_class,
                "confidence": round(top_conf, 4),
                "class_probabilities": {k: round(v, 4) for k, v in probs_dict.items()},
                "model_type": "Trained Random Forest Classifier",
            }

    # Baseline rule-based fallback if ML artifact is absent
    change_rate = float(np.mean(np.abs(np.diff(win, axis=0)))) if len(win) > 1 else 0.0
    if change_rate < 0.15:
        activity = "Stationary"
        conf = 0.60
    elif change_rate < 0.60:
        activity = "Slow movement"
        conf = 0.55
    else:
        activity = "Active movement"
        conf = 0.50

    return {
        "activity": activity,
        "confidence": conf,
        "class_probabilities": {activity: conf},
        "model_type": "BASELINE / RULE-BASED",
    }
