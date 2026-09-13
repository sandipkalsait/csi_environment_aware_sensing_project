import numpy as np


def _clip01(value):
    return float(max(0.0, min(1.0, value)))


def classify_activity(csi, context=None):
    """Simple activity heuristic; replace with trained ML classifier later."""
    variation = float(np.mean(np.std(csi, axis=0)))
    slope = float(np.mean(np.abs(np.diff(csi, axis=0))))
    movement_score = _clip01((context or {}).get("human_movement_score", slope * 5.0))

    if movement_score < 0.15:
        activity = "Stationary"
    elif movement_score < 0.45:
        activity = "Slow movement"
    else:
        activity = "Active movement"

    confidence = _clip01(0.45 + abs(movement_score - 0.45))
    return {
        "activity": activity,
        "variation": round(variation, 4),
        "change_rate": round(slope, 4),
        "movement_score": round(movement_score, 4),
        "confidence": round(confidence, 4),
    }


def detect_gesture(csi, context=None):
    csi = np.asarray(csi, dtype=float)
    if len(csi) < 2:
        return {"gesture": "None", "confidence": 0.0}

    frame_energy = np.mean(np.abs(np.diff(csi, axis=0)), axis=1)
    median_energy = float(np.median(frame_energy) + 1e-9)
    peak_energy = float(np.percentile(frame_energy, 95))
    burst_ratio = peak_energy / median_energy
    movement_score = float((context or {}).get("human_movement_score", _clip01(np.mean(frame_energy) * 5.0)))

    if movement_score < 0.20:
        gesture = "None"
        confidence = 0.65
    elif burst_ratio > 4.0:
        gesture = "Sharp hand/body gesture"
        confidence = _clip01(0.55 + min((burst_ratio - 4.0) / 8.0, 0.35))
    elif burst_ratio > 2.0:
        gesture = "Repeated small gesture"
        confidence = _clip01(0.50 + min((burst_ratio - 2.0) / 6.0, 0.30))
    else:
        gesture = "General motion"
        confidence = 0.45

    return {
        "gesture": gesture,
        "burst_ratio": round(float(burst_ratio), 4),
        "confidence": round(confidence, 4),
    }


def detect_fall(csi, context=None):
    csi = np.asarray(csi, dtype=float)
    if len(csi) < 4:
        return {"fall_detected": False, "fall_score": 0.0, "confidence": 0.0}

    frame_energy = np.mean(np.abs(np.diff(csi, axis=0)), axis=1)
    peak = float(np.percentile(frame_energy, 98))
    baseline = float(np.median(frame_energy) + 1e-9)
    burst_ratio = peak / baseline
    movement_score = float((context or {}).get("human_movement_score", _clip01(np.mean(frame_energy) * 5.0)))
    fall_score = _clip01((burst_ratio - 5.0) / 8.0 + movement_score * 0.20)

    return {
        "fall_detected": fall_score >= 0.65,
        "fall_score": round(fall_score, 4),
        "peak_motion_ratio": round(float(burst_ratio), 4),
        "confidence": round(_clip01(0.35 + fall_score * 0.65), 4),
    }
