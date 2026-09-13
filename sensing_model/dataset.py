"""Activity Sensing Dataset Builder.

Loads raw ESP32 session recordings across train, validation, and test splits.
Applies windowing and feature extraction to generate X feature matrices
and y categorical activity labels.
"""

from pathlib import Path
from typing import Tuple, List, Dict, Any
import numpy as np

from data.loaders.esp32_loader import ESP32Loader
from preprocessing.window_builder import CSIWindowBuilder
from sensing_model.feature_extraction import extract_window_features, FEATURE_NAMES


def build_activity_dataset(
    data_dir: Path = Path("data/raw/esp32"),
    window_size: int = 100,
    stride: int = 25,
) -> Tuple[
    Tuple[np.ndarray, List[str]],
    Tuple[np.ndarray, List[str]],
    Tuple[np.ndarray, List[str]],
]:
    """
    Build activity recognition dataset splits.
    Returns: (X_train, y_train), (X_val, y_val), (X_test, y_test)
    """
    loader = ESP32Loader()
    window_builder = CSIWindowBuilder(window_size=window_size, stride=stride)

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
            activity_label = session.activity_label

            windows, _ = window_builder.create_session_windows(session)
            for win in windows:
                feat = extract_window_features(win)
                X_list.append(feat)
                y_list.append(activity_label)

        if X_list:
            dataset_dict[split] = (np.array(X_list, dtype=float), y_list)
        else:
            dataset_dict[split] = (np.empty((0, len(FEATURE_NAMES))), [])

    return (
        dataset_dict.get("train", (np.empty((0, len(FEATURE_NAMES))), [])),
        dataset_dict.get("validation", (np.empty((0, len(FEATURE_NAMES))), [])),
        dataset_dict.get("test", (np.empty((0, len(FEATURE_NAMES))), [])),
    )
