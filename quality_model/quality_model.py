"""Signal Quality Model Module.

Provides both ML-trained quality score prediction and baseline rule-based scoring.
"""

from quality_model.predict import calculate_baseline_quality_score, predict_quality_score


def calculate_quality_score(features_or_csi, raw_csi=None, metadata=None, use_ml=True):
    """
    Return a 0-1 signal quality score.
    If passed a features dict, returns baseline score or predicts from feature dict.
    If passed CSI array, returns ML-trained prediction.
    """
    if isinstance(features_or_csi, dict):
        return calculate_baseline_quality_score(features_or_csi)
    return predict_quality_score(features_or_csi, raw_csi=raw_csi, metadata=metadata, use_ml_model=use_ml)
