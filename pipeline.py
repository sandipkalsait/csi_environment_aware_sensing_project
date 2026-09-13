"""Master End-to-End CSI Environment-Aware Wi-Fi Sensing Pipeline.

Orchestrates complete data-driven architecture:
1. RAW WI-FI CSI Acquisition & Data Abstraction
2. CSI Preprocessing (Filtering, Normalization, Subcarrier Selection, Phase Processing)
3. ML Signal Quality Model -> Signal Quality Score [0-1]
4. Human + Environment Context Model
5. Data-Driven ML Sensing Model -> Activity Recognition, Confidence & Class Probabilities
6. Calibrated ML Reliability Model -> Reliable vs Unreliable Decision
7. Dashboard Output / Suppression
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from typing import Dict, Any, Optional, Union
import numpy as np

from preprocessing.pipeline import preprocess_csi
from quality_model.quality_features import calculate_quality_features
from quality_model.predict import predict_quality_score, calculate_baseline_quality_score
from context_model.environment_context import detect_human_environment_context
from sensing_model.sensing_model import run_sensing_model
from reliability.reliability_score import calculate_reliability, reliability_check, calculate_baseline_reliability
from reliability.suppression import should_suppress, get_suppression_reasons


ARCHITECTURE_STAGES = [
    "RAW WI-FI CSI",
    "1. PREPROCESSING",
    "2. SIGNAL QUALITY MODEL",
    "SIGNAL QUALITY SCORE (0-1)",
    "3. HUMAN + ENVIRONMENT MODEL",
    "4. SENSING MODEL",
    "PREDICTION + CONFIDENCE",
    "5. RELIABILITY MODEL",
    "RELIABILITY CHECK",
    "DASHBOARD",
]


def run_csi_sensing_pipeline(
    raw_csi: np.ndarray,
    metadata: Optional[Dict[str, Any]] = None,
    fs: float = 20.0,
    max_subcarriers: int = 32,
    reliability_threshold: float = 0.60,
    include_arrays: bool = False,
    use_ml: bool = True,
) -> Dict[str, Any]:
    """Run the complete end-to-end CSI sensing pipeline."""
    # 1. Preprocessing
    preprocessing = preprocess_csi(raw_csi, max_subcarriers=max_subcarriers)
    processed_csi = preprocessing["selected"]

    # 2. Signal Quality Features & Quality Model
    quality_features = calculate_quality_features(
        processed_csi,
        raw_csi=preprocessing["amplitude"],
        metadata=metadata,
    )
    quality_score = predict_quality_score(
        processed_csi,
        raw_csi=preprocessing["amplitude"],
        metadata=metadata,
        use_ml_model=use_ml,
    )
    baseline_quality_score = calculate_baseline_quality_score(quality_features)

    # 3. Context Model
    context = detect_human_environment_context(
        processed_csi,
        quality_features=quality_features,
    )

    # 4. Sensing Model (Activity Recognition + Real Model Confidence)
    sensing = run_sensing_model(processed_csi, context=context, fs=fs, use_ml=use_ml)
    prediction = sensing["prediction"]
    confidence = float(sensing["confidence"])

    # 5. Reliability Model
    reliability_score = calculate_reliability(
        quality_score,
        confidence,
        context=context,
        quality_features=quality_features,
        use_ml=use_ml,
    )
    baseline_reliability_score = calculate_baseline_reliability(
        baseline_quality_score,
        confidence,
        context=context,
    )

    check = reliability_check(reliability_score, threshold=reliability_threshold)
    suppressed = should_suppress(reliability_score, threshold=reliability_threshold)
    suppression_reasons = get_suppression_reasons(
        quality_score,
        confidence,
        reliability_score,
        threshold=reliability_threshold,
        quality_features=quality_features,
    )

    display_result = prediction if not suppressed else None

    result = {
        "architecture": ARCHITECTURE_STAGES,
        "preprocessing": {
            "steps": [
                "Noise removal",
                "Filtering",
                "Normalization",
                "Phase processing",
                "Subcarrier selection",
            ],
            "diagnostics": preprocessing["diagnostics"],
            "selected_indices": preprocessing["selected_indices"],
        },
        "quality": {
            "score": quality_score,
            "baseline_score": baseline_quality_score,
            "features": quality_features,
            "model_type": "Trained Random Forest Regressor" if use_ml else "BASELINE / RULE-BASED",
        },
        "human_environment": context,
        "sensing": sensing,
        "prediction": prediction,
        "confidence": confidence,
        "reliability": {
            "score": reliability_score,
            "baseline_score": baseline_reliability_score,
            "threshold": reliability_threshold,
            "check": check,
            "model_type": "Trained Calibrated Selective Classifier" if use_ml else "BASELINE / RULE-BASED",
        },
        "reliability_check": check,
        "dashboard": {
            "show_result": not suppressed,
            "result": display_result,
            "suppressed_result": suppressed,
            "suppression_reasons": suppression_reasons,
        },
        "processed_samples": int(processed_csi.shape[0]),
        "processed_subcarriers": int(processed_csi.shape[1]),

        # Backward-compatible fields
        "quality_features": quality_features,
        "quality_score": quality_score,
        "context": context,
        "vitals": sensing["vitals"],
        "activity": sensing["activity"],
        "reliability_score": reliability_score,
        "suppressed": suppressed,
    }

    if include_arrays:
        result["signals"] = {
            "raw": preprocessing["raw"],
            "processed": processed_csi,
            "phase": preprocessing["phase"],
        }

    return result
