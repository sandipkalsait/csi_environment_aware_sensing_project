"""Reliability Model Meta-Dataset Builder.

Generates selective risk dataset from validation set windows:
Inputs: [quality_score, sensing_confidence, noise_level, stability, packet_loss, missing_ratio]
Target: is_prediction_correct (1 if ML activity prediction matches ground truth, 0 otherwise)
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from typing import Tuple, List
import numpy as np

from data.loaders.esp32_loader import ESP32Loader
from preprocessing.window_builder import CSIWindowBuilder
from quality_model.degradation import apply_controlled_degradation
from quality_model.feature_extraction import calculate_quality_features, extract_quality_feature_vector
from quality_model.predict import get_quality_model, calculate_baseline_quality_score
from sensing_model.predict import get_activity_model
from sensing_model.feature_extraction import extract_window_features


def build_reliability_dataset(
    data_dir: Path = Path("data/raw/esp32"),
    split: str = "validation",
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build reliability training dataset from a given data split.
    Returns: X_reliability, y_correct
    """
    loader = ESP32Loader()
    window_builder = CSIWindowBuilder(window_size=100, stride=100)
    rng = np.random.default_rng(seed)

    act_model = get_activity_model()
    q_model = get_quality_model()

    split_dir = data_dir / split
    if not split_dir.exists():
        return np.empty((0, 6)), np.empty(0)

    X_list = []
    y_list = []

    session_dirs = [d for d in split_dir.glob("*") if d.is_dir()]
    for sess_dir in session_dirs:
        csv_path = sess_dir / "csi_raw.csv"
        if not csv_path.exists():
            continue

        session = loader.load_session(csv_path)
        true_label = session.activity_label
        windows, _ = window_builder.create_session_windows(session)

        for win in windows:
            degradations = [
                (0.0, 0.0, 0.0, 0.0),
                (0.4, 0.0, 0.0, 0.0),
                (1.2, 0.04, 0.10, 0.04),
                (2.2, 0.08, 0.25, 0.08),
            ]

            for noise, outlier, drop, miss in degradations:
                corrupted, _, _ = apply_controlled_degradation(
                    win,
                    noise_level=noise,
                    outlier_prob=outlier,
                    packet_drop_prob=drop,
                    missing_ratio=miss,
                    seed=rng.integers(1, 100000),
                )

                q_features = calculate_quality_features(corrupted, raw_csi=corrupted)
                if q_model and q_model.is_trained:
                    q_vec = extract_quality_feature_vector(corrupted, raw_csi=corrupted)
                    quality_score = float(q_model.predict(q_vec)[0])
                else:
                    quality_score = calculate_baseline_quality_score(q_features)

                if act_model and act_model.is_trained:
                    act_vec = extract_window_features(corrupted)
                    preds, confs, _ = act_model.predict(act_vec)
                    pred_label = preds[0]
                    confidence = float(confs[0])
                else:
                    pred_label = "Stationary"
                    confidence = 0.50

                is_correct = 1.0 if pred_label == true_label else 0.0

                feat_vec = [
                    quality_score,
                    confidence,
                    q_features["noise"],
                    q_features["stability"],
                    q_features["packet_loss_ratio"],
                    q_features["missing_csi_ratio"],
                ]

                X_list.append(feat_vec)
                y_list.append(is_correct)

    if X_list:
        return np.array(X_list, dtype=float), np.array(y_list, dtype=float)
    return np.empty((0, 6)), np.empty(0)
