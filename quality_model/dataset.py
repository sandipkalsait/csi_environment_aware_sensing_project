"""Quality Model Dataset Builder.

Loads clean ESP32 CSI session recordings, applies controlled degradation,
and extracts tabular feature matrix X and ground-truth quality score vector y.
Ensures zero data leakage across train, validation, and test splits.
"""

from pathlib import Path
from typing import Tuple, Dict, Any, List
import numpy as np

from data.loaders.esp32_loader import ESP32Loader
from preprocessing.window_builder import CSIWindowBuilder
from quality_model.degradation import apply_controlled_degradation
from quality_model.feature_extraction import extract_quality_feature_vector, QUALITY_FEATURE_NAMES


def build_quality_dataset(
    data_dir: Path = Path("data/raw/esp32"),
    seed: int = 42,
) -> Tuple[
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
]:
    """
    Build quality regression dataset from raw ESP32 data splits.
    Returns: (X_train, y_train), (X_val, y_val), (X_test, y_test)
    """
    loader = ESP32Loader()
    window_builder = CSIWindowBuilder(window_size=100, stride=50)
    rng = np.random.default_rng(seed)

    splits = ["train", "validation", "test"]
    dataset_dict = {}

    for split in splits:
        split_dir = data_dir / split
        if not split_dir.exists():
            continue

        X_list = []
        y_list = []

        session_dirs = [d for d in split_dir.glob("*") if d.is_dir()]
        for sess_dir in session_dirs:
            csv_path = sess_dir / "csi_raw.csv"
            if not csv_path.exists():
                continue

            session = loader.load_session(csv_path)
            windows, _ = window_builder.create_session_windows(session)

            for win in windows:
                # Apply multiple levels of controlled degradation per clean window
                degradations = [
                    (0.0, 0.0, 0.0, 0.0),       # Clean window (quality = 1.0)
                    (0.3, 0.0, 0.0, 0.0),       # Mild noise
                    (0.8, 0.02, 0.05, 0.02),    # Moderate corruption
                    (1.5, 0.05, 0.15, 0.05),    # Severe corruption
                    (2.5, 0.10, 0.30, 0.10),    # Extremely poor stream
                ]

                for noise, outlier, drop, miss in degradations:
                    corrupted, true_quality, _ = apply_controlled_degradation(
                        win,
                        noise_level=noise,
                        outlier_prob=outlier,
                        packet_drop_prob=drop,
                        missing_ratio=miss,
                        seed=rng.integers(1, 100000),
                    )

                    feat_vector = extract_quality_feature_vector(corrupted, raw_csi=corrupted)
                    X_list.append(feat_vector)
                    y_list.append(true_quality)

        if X_list:
            dataset_dict[split] = (np.array(X_list, dtype=float), np.array(y_list, dtype=float))
        else:
            dataset_dict[split] = (np.empty((0, len(QUALITY_FEATURE_NAMES))), np.empty(0))

    return (
        dataset_dict.get("train", (np.empty((0, 13)), np.empty(0))),
        dataset_dict.get("validation", (np.empty((0, 13)), np.empty(0))),
        dataset_dict.get("test", (np.empty((0, 13)), np.empty(0))),
    )
