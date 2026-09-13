"""SAFETY Sensing Domain Module.

Processes CSI time series for safety and security monitoring:
- Fall detection (high-energy impact burst detection)
- Intrusion detection (unauthorized motion / variance shift)
- Presence detection (human entry & spatial presence)
- Emergency alert trigger (combined high-risk event detection)
"""

import numpy as np
from typing import Dict, Any, Tuple


def _clip01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def run_safety_sensing(csi: np.ndarray, context: Dict[str, Any] = None) -> Dict[str, Any]:
    """Execute SAFETY sensing domain algorithms."""
    csi_arr = np.asarray(csi, dtype=float)
    context = context or {}

    if len(csi_arr) < 2:
        return {
            "fall_detected": False,
            "intrusion_detected": False,
            "presence_detected": False,
            "emergency_alert": False,
            "safety_score": 1.0,
        }

    # 1. Fall Detection
    frame_energy = np.mean(np.abs(np.diff(csi_arr, axis=0)), axis=1)
    peak_energy = float(np.percentile(frame_energy, 98))
    baseline_energy = float(np.median(frame_energy) + 1e-9)
    burst_ratio = peak_energy / baseline_energy

    fall_detected = burst_ratio > 4.5 and float(np.mean(frame_energy[-20:])) < baseline_energy * 1.2 if len(frame_energy) > 20 else (burst_ratio > 5.0)
    fall_score = _clip01((burst_ratio - 4.5) / 8.0)

    # 2. Intrusion Detection (Sudden shift in variance/energy when room expected empty or restricted)
    temporal_var = float(np.mean(np.var(csi_arr, axis=0)))
    change_rate = float(np.mean(np.abs(np.diff(csi_arr, axis=0))))
    intrusion_detected = (temporal_var > 0.8 and change_rate > 0.4)
    intrusion_score = _clip01(temporal_var / 1.5)

    # 3. Presence Detection
    presence_score = float(context.get("human_presence_score", _clip01(temporal_var / 1.0)))
    presence_detected = presence_score >= 0.35

    # 4. Emergency Alert Trigger
    emergency_alert = fall_detected or (intrusion_detected and presence_detected) or (burst_ratio > 7.0)

    # Compute overall safety status score (1.0 = completely safe, 0.0 = high risk)
    if emergency_alert or fall_detected:
        safety_status = "CRITICAL EMERGENCY"
        safety_score = 0.10
    elif intrusion_detected:
        safety_status = "INTRUSION WARNING"
        safety_score = 0.35
    elif presence_detected:
        safety_status = "HUMAN PRESENT - NORMAL"
        safety_score = 0.90
    else:
        safety_status = "SECURE & EMPTY"
        safety_score = 1.0

    return {
        "safety_status": safety_status,
        "safety_score": round(safety_score, 4),
        "fall_detected": fall_detected,
        "fall_score": round(fall_score, 4),
        "intrusion_detected": intrusion_detected,
        "intrusion_score": round(intrusion_score, 4),
        "presence_detected": presence_detected,
        "presence_score": round(presence_score, 4),
        "emergency_alert": emergency_alert,
    }
