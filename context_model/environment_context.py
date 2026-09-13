import numpy as np


def _clip01(value):
    return float(max(0.0, min(1.0, value)))


def _movement_label(score):
    if score < 0.15:
        return "No visible movement"
    if score < 0.40:
        return "Subtle movement"
    if score < 0.70:
        return "Moderate movement"
    return "Active movement"


def detect_human_environment_context(csi, quality_features=None):
    """Estimate human presence and environment state from processed CSI."""
    csi = np.asarray(csi, dtype=float)
    if csi.ndim != 2:
        raise ValueError("CSI must be a 2-D array: samples x subcarriers.")

    finite = np.where(np.isfinite(csi), csi, 0.0)
    temporal_variance = float(np.mean(np.var(finite, axis=0)))
    channel_spread = float(np.mean(np.std(finite, axis=1)))
    change_rate = float(np.mean(np.abs(np.diff(finite, axis=0)))) if len(finite) > 1 else 0.0

    presence_score = _clip01(
        0.45 * min(temporal_variance / 1.2, 1.0)
        + 0.35 * min(channel_spread / 1.2, 1.0)
        + 0.20 * min(change_rate * 4.0, 1.0)
    )
    movement_score = _clip01(change_rate * 5.0)
    human_presence = presence_score >= 0.35

    if not human_presence:
        person_count = 0
    elif channel_spread > 0.85 and movement_score > 0.55:
        person_count = 2
    else:
        person_count = 1

    energy = np.var(finite, axis=0)
    if np.sum(energy) <= 1e-9 or finite.shape[1] == 1:
        centroid = 0.5
    else:
        centroid = float(np.average(np.arange(finite.shape[1]), weights=energy) / (finite.shape[1] - 1))

    if centroid < 0.33:
        location = "Left CSI zone"
    elif centroid < 0.66:
        location = "Center CSI zone"
    else:
        location = "Right CSI zone"

    split = max(1, finite.shape[1] // 2)
    left_energy = float(np.mean(energy[:split]))
    right_energy = float(np.mean(energy[split:])) if split < len(energy) else left_energy
    orientation_delta = right_energy - left_energy
    if abs(orientation_delta) < 0.05:
        orientation = "Balanced / broadside"
    elif orientation_delta > 0:
        orientation = "Right-oriented multipath"
    else:
        orientation = "Left-oriented multipath"

    quality_features = quality_features or {}
    stability = float(quality_features.get("stability", _clip01(1.0 / (1.0 + 4.0 * change_rate))))
    noise = float(quality_features.get("noise", 0.0))
    packet_loss = float(quality_features.get("packet_loss_ratio", 0.0))
    missing = float(quality_features.get("missing_csi_ratio", 0.0))
    interference_score = _clip01(noise * 1.5 + packet_loss * 2.0 + missing * 2.0 + movement_score * 0.2)

    if packet_loss > 0.05 or missing > 0.05:
        environment_condition = "Incomplete CSI stream"
    elif stability >= 0.75 and interference_score < 0.30:
        environment_condition = "Stable environment"
    elif interference_score >= 0.65:
        environment_condition = "Dynamic interference"
    else:
        environment_condition = "Moderate environment variation"

    context_score = _clip01(0.45 * stability + 0.25 * (1.0 - interference_score) + 0.30 * presence_score)

    return {
        "label": environment_condition,
        "human_presence": human_presence,
        "human_presence_score": round(presence_score, 4),
        "human_movement": _movement_label(movement_score),
        "human_movement_score": round(movement_score, 4),
        "person_count": person_count,
        "location": location,
        "orientation": orientation,
        "location_orientation": f"{location}; {orientation}",
        "environment_condition": environment_condition,
        "dynamic_interference": round(interference_score, 4),
        "stability": round(stability, 4),
        "context_score": round(context_score, 4),
        "features": {
            "temporal_variance": round(temporal_variance, 4),
            "channel_spread": round(channel_spread, 4),
            "change_rate": round(change_rate, 4),
            "energy_centroid": round(centroid, 4),
        },
    }


def detect_environment_context(csi, quality_features=None):
    """Backward-compatible wrapper around the human/environment model."""
    return detect_human_environment_context(csi, quality_features=quality_features)
