"""Suppression Module.

Decides whether to show or suppress the sensing result and provides clear diagnostic reasons.
"""

from typing import Dict, Any, List, Optional


def should_suppress(reliability_score: float, threshold: float = 0.60) -> bool:
    """Return True if prediction should be suppressed."""
    return float(reliability_score) < float(threshold)


def get_suppression_reasons(
    quality_score: float,
    confidence: float,
    reliability_score: float,
    threshold: float = 0.60,
    quality_features: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Generate list of human-readable suppression reasons if reliability is insufficient."""
    reasons = []
    if reliability_score < threshold:
        reasons.append(f"Low overall reliability score ({reliability_score:.2f} < threshold {threshold:.2f})")

    if quality_score < 0.50:
        reasons.append(f"Poor CSI signal quality score ({quality_score:.2f} < 0.50)")

    if confidence < 0.60:
        reasons.append(f"Low model prediction confidence ({confidence:.2f} < 0.60)")

    q_feat = quality_features or {}
    if q_feat.get("packet_loss_ratio", 0.0) > 0.10:
        reasons.append(f"Excessive packet loss ratio ({q_feat['packet_loss_ratio']:.2%})")

    if q_feat.get("missing_csi_ratio", 0.0) > 0.10:
        reasons.append(f"Corrupted / missing CSI stream ({q_feat['missing_csi_ratio']:.2%})")

    if not reasons:
        reasons.append("Sensing prediction meets all quality and reliability criteria.")

    return reasons
