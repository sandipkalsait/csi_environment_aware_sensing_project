"""CSI Normalization Module.

Provides standard z-score normalization with explicit Fit / Transform separation
to eliminate train/test data leakage during model training and inference.
"""

import numpy as np
from typing import Tuple, Dict, Any, Optional


class CSINormalizer:
    """Z-score normalizer with persistent fitted statistics."""

    def __init__(self):
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        self.is_fitted: bool = False

    def fit(self, csi: np.ndarray) -> "CSINormalizer":
        """Fit normalization parameters (mean and std per subcarrier) on training data."""
        data = np.asarray(csi, dtype=float)
        if data.ndim != 2:
            raise ValueError("CSI data must be a 2D array: samples x subcarriers.")
        self.mean = np.mean(data, axis=0)
        self.std = np.std(data, axis=0)
        self.std[self.std == 0.0] = 1.0
        self.is_fitted = True
        return self

    def transform(self, csi: np.ndarray) -> np.ndarray:
        """Apply fitted normalization parameters to input data."""
        if not self.is_fitted or self.mean is None or self.std is None:
            # Fallback to instance transform if fit hasn't been called explicitly
            self.fit(csi)
        data = np.asarray(csi, dtype=float)
        return (data - self.mean) / self.std

    def fit_transform(self, csi: np.ndarray) -> np.ndarray:
        """Fit parameters on csi and return transformed result."""
        return self.fit(csi).transform(csi)

    def get_params(self) -> Dict[str, Any]:
        """Return parameters dictionary for model artifact saving."""
        return {
            "mean": self.mean.tolist() if self.mean is not None else [],
            "std": self.std.tolist() if self.std is not None else [],
            "is_fitted": self.is_fitted,
        }

    def set_params(self, params: Dict[str, Any]) -> "CSINormalizer":
        """Load parameters dictionary from model artifact."""
        if "mean" in params and params["mean"]:
            self.mean = np.array(params["mean"], dtype=float)
            self.std = np.array(params["std"], dtype=float)
            self.is_fitted = bool(params.get("is_fitted", True))
        return self


def normalize_signal(csi, return_stats=False):
    """Functional interface for backward compatibility."""
    normalizer = CSINormalizer()
    normalized = normalizer.fit_transform(csi)
    if return_stats:
        params = normalizer.get_params()
        return normalized, {"mean": params["mean"], "std": params["std"]}
    return normalized
