def _clip01(value):
    return float(max(0.0, min(1.0, value)))


def calculate_confidence(quality_score=None, stability=None, sensing_confidence=None, context=None):
    """Calculate or adjust sensing confidence on a 0-1 scale."""
    if sensing_confidence is None:
        quality_score = float(quality_score or 0.0)
        stability = float(stability or 0.0)
        return round(_clip01(quality_score * 0.7 + stability * 0.3), 4)

    context = context or {}
    presence = float(context.get("human_presence_score", 0.0))
    context_stability = float(context.get("stability", stability if stability is not None else 0.0))
    confidence = 0.70 * sensing_confidence + 0.15 * presence + 0.15 * context_stability
    return round(_clip01(confidence), 4)
