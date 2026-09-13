"""Unified Multi-Domain Sensing Model Orchestrator.

Integrates 3 Core Sensing Branches:
1. HEALTH: HR/RR, Respiration, Sleep, Apnea
2. ACTIVITY: Walking, Sitting, Standing, Gesture, Gait
3. SAFETY: Fall, Intrusion, Presence, Emergency
"""

import numpy as np
from typing import Dict, Any, Optional

from sensing_model.predict import predict_activity
from sensing_model.health_sensing import run_health_sensing
from sensing_model.safety_sensing import run_safety_sensing


def run_sensing_model(
    csi: np.ndarray,
    context: Optional[Dict[str, Any]] = None,
    fs: float = 20.0,
    use_ml: bool = True,
) -> Dict[str, Any]:
    """Run unified multi-domain sensing model block across HEALTH, ACTIVITY, and SAFETY."""
    context = context or {}
    csi_arr = np.asarray(csi, dtype=float)

    # 1. HEALTH Sensing Branch
    health_results = run_health_sensing(csi_arr, fs=fs, context=context)

    # 2. ACTIVITY Sensing Branch (ML Trained Model)
    act_results = predict_activity(csi_arr, fs=fs, use_ml=use_ml)
    activity_pred = act_results["activity"]
    activity_conf = act_results["confidence"]
    class_probs = act_results["class_probabilities"]

    # 3. SAFETY Sensing Branch
    safety_results = run_safety_sensing(csi_arr, context=context)

    # Sync fall detection if activity classifier predicts Fall
    if activity_pred == "Fall":
        safety_results["fall_detected"] = True
        safety_results["emergency_alert"] = True
        safety_results["safety_status"] = "CRITICAL EMERGENCY - FALL"
        safety_results["safety_score"] = 0.10

    # Unified Prediction Dictionary
    prediction_dict = {
        # Activity Branch
        "activity": activity_pred,
        "confidence": activity_conf,
        "class_probabilities": class_probs,
        "gait_speed_mps": 1.2 if activity_pred == "Walking" else 0.0,

        # Health Branch
        "heart_rate_bpm": health_results["heart_rate_bpm"],
        "respiration_rate_bpm": health_results["respiration_rate_bpm"],
        "sleep_state": health_results["sleep_state"],
        "apnea_detected": health_results["apnea_detected"],
        "vitals_disclaimer": health_results["disclaimer"],

        # Safety Branch
        "safety_status": safety_results["safety_status"],
        "fall_detected": safety_results["fall_detected"],
        "intrusion_detected": safety_results["intrusion_detected"],
        "presence_detected": safety_results["presence_detected"],
        "emergency_alert": safety_results["emergency_alert"],
        "safety_score": safety_results["safety_score"],
    }

    return {
        "prediction": prediction_dict,
        "confidence": round(activity_conf, 4),
        "health": health_results,
        "activity": {
            "prediction": activity_pred,
            "confidence": activity_conf,
            "probabilities": class_probs,
            "model_type": act_results.get("model_type", "Trained ML Classifier"),
        },
        "safety": safety_results,
        "vitals": health_results,
        "gesture": {"gesture": "Hand Gesture" if activity_pred == "Gesture" else "None", "confidence": activity_conf},
        "fall": {"fall_detected": safety_results["fall_detected"], "confidence": activity_conf},
    }
