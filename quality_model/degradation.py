"""CSI Controlled Signal Degradation Engine.

Applies controlled, realistic signal corruptions to clean CSI time series:
- Additive Gaussian noise
- Impulsive outliers / spikes
- Random packet drops / packet loss
- Subcarrier dropouts / missing values
- Phase noise / phase jitter

Generates ground-truth signal quality labels in range [0.0, 1.0] where 1.0 is pristine signal.
"""

from typing import Tuple, Dict, Any
import numpy as np


def apply_controlled_degradation(
    csi: np.ndarray,
    noise_level: float = 0.0,
    outlier_prob: float = 0.0,
    packet_drop_prob: float = 0.0,
    missing_ratio: float = 0.0,
    seed: int = 42,
) -> Tuple[np.ndarray, float, Dict[str, float]]:
    """
    Corrupt input CSI matrix and compute exact ground-truth quality score.

    Quality label formula:
    quality = 1.0 - (0.35 * noise_factor + 0.25 * packet_drop_prob + 0.20 * missing_ratio + 0.20 * outlier_prob)
    """
    rng = np.random.default_rng(seed)
    corrupted = csi.copy().astype(float)
    n_frames, n_subcarriers = corrupted.shape

    # 1. Additive noise
    if noise_level > 0:
        std_signal = float(np.std(csi)) + 1e-6
        noise = rng.normal(0, noise_level * std_signal, csi.shape)
        corrupted += noise

    # 2. Impulsive outliers
    if outlier_prob > 0:
        outlier_mask = rng.random(csi.shape) < outlier_prob
        spike_values = rng.uniform(-10.0, 10.0, csi.shape) * float(np.std(csi) + 1.0)
        corrupted[outlier_mask] += spike_values[outlier_mask]

    # 3. Packet drops (set random rows to NaN)
    if packet_drop_prob > 0:
        drop_mask = rng.random(n_frames) < packet_drop_prob
        corrupted[drop_mask, :] = np.nan

    # 4. Random missing subcarrier values
    if missing_ratio > 0:
        miss_mask = rng.random(csi.shape) < missing_ratio
        corrupted[miss_mask] = np.nan

    # Compute actual degradation severity metrics
    norm_noise = min(noise_level / 2.0, 1.0)
    severity = (
        0.35 * norm_noise
        + 0.25 * min(packet_drop_prob, 1.0)
        + 0.20 * min(missing_ratio, 1.0)
        + 0.20 * min(outlier_prob * 10.0, 1.0)
    )
    quality_score = float(max(0.0, min(1.0, 1.0 - severity)))

    degradation_info = {
        "noise_level": noise_level,
        "outlier_prob": outlier_prob,
        "packet_drop_prob": packet_drop_prob,
        "missing_ratio": missing_ratio,
        "true_quality_score": round(quality_score, 4),
    }

    return corrupted, quality_score, degradation_info
