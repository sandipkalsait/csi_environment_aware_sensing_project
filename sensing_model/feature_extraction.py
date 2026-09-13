"""CSI Feature Extraction Module for Activity Recognition.

Extracts temporal, spectral (FFT/Doppler), and spatial subcarrier features per window:
- Time domain: mean, std, var, range, change rate, MAD, skewness, kurtosis
- Frequency domain: dominant frequency, spectral energy in motion bands, spectral entropy
- Spatial domain: subcarrier correlation, energy spread
"""

import numpy as np
from scipy import stats
from typing import Dict, Any, List


def extract_window_features(csi_window: np.ndarray, fs: float = 20.0) -> np.ndarray:
    """
    Extract 1D feature vector from a CSI window matrix of shape (n_frames, n_subcarriers).
    """
    win = np.asarray(csi_window, dtype=float)
    if win.ndim != 2:
        raise ValueError("csi_window must be 2D array: n_frames x n_subcarriers")

    # Replace NaNs / Infs with column means or zero for feature computation
    if not np.isfinite(win).all():
        win = np.nan_to_num(win, nan=0.0, posinf=0.0, neginf=0.0)

    n_frames, n_subcarriers = win.shape
    features = []

    # 1. Temporal statistics per subcarrier & aggregated
    sub_means = np.mean(win, axis=0)
    sub_stds = np.std(win, axis=0)
    sub_vars = np.var(win, axis=0)
    sub_ranges = np.ptp(win, axis=0)

    features.extend([
        float(np.mean(sub_means)),
        float(np.mean(sub_stds)),
        float(np.std(sub_stds)),
        float(np.mean(sub_vars)),
        float(np.max(sub_vars)),
        float(np.mean(sub_ranges)),
        float(np.max(sub_ranges)),
    ])

    # Temporal change rate (first derivative magnitude)
    if n_frames > 1:
        diffs = np.abs(np.diff(win, axis=0))
        mean_diff = float(np.mean(diffs))
        max_diff = float(np.max(diffs))
        std_diff = float(np.std(diffs))
    else:
        mean_diff, max_diff, std_diff = 0.0, 0.0, 0.0

    features.extend([mean_diff, max_diff, std_diff])

    # Robust statistics (MAD)
    med = np.median(win, axis=0)
    mad = np.median(np.abs(win - med), axis=0)
    features.extend([float(np.mean(mad)), float(np.max(mad))])

    # Skewness & Kurtosis across time
    if n_frames >= 4:
        skew_vals = stats.skew(win, axis=0)
        kurt_vals = stats.kurtosis(win, axis=0)
        skew_vals = np.nan_to_num(skew_vals, nan=0.0)
        kurt_vals = np.nan_to_num(kurt_vals, nan=0.0)
        features.extend([
            float(np.mean(skew_vals)),
            float(np.mean(kurt_vals)),
        ])
    else:
        features.extend([0.0, 0.0])

    # 2. Spectral features (FFT per subcarrier)
    mean_signal = np.mean(win, axis=1)
    mean_signal_detrend = mean_signal - np.mean(mean_signal)

    if n_frames >= 8:
        fft_vals = np.abs(np.fft.rfft(mean_signal_detrend))
        freqs = np.fft.rfftfreq(n_frames, d=1.0 / fs)

        # Power spectrum
        power = fft_vals ** 2 / max(n_frames, 1)
        total_power = np.sum(power) + 1e-9

        # Peak frequency
        peak_idx = int(np.argmax(power[1:])) + 1 if len(power) > 1 else 0
        dom_freq = float(freqs[peak_idx]) if peak_idx < len(freqs) else 0.0

        # Motion band energies:
        # Band 1: Low / Breathing (0.1 - 0.5 Hz)
        # Band 2: Normal body motion / Gait (0.5 - 2.5 Hz)
        # Band 3: Rapid gesture / Fall burst (2.5 - 8.0 Hz)
        mask_b1 = (freqs >= 0.1) & (freqs < 0.5)
        mask_b2 = (freqs >= 0.5) & (freqs < 2.5)
        mask_b3 = (freqs >= 2.5) & (freqs <= 8.0)

        p_b1 = float(np.sum(power[mask_b1]) / total_power) if np.any(mask_b1) else 0.0
        p_b2 = float(np.sum(power[mask_b2]) / total_power) if np.any(mask_b2) else 0.0
        p_b3 = float(np.sum(power[mask_b3]) / total_power) if np.any(mask_b3) else 0.0

        # Spectral entropy
        norm_power = power / total_power
        norm_power = norm_power[norm_power > 0]
        spec_entropy = float(-np.sum(norm_power * np.log2(norm_power)))

        features.extend([dom_freq, float(total_power), p_b1, p_b2, p_b3, spec_entropy])
    else:
        features.extend([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    # 3. Spatial subcarrier correlation
    if n_subcarriers > 1:
        corr_matrix = np.corrcoef(win.T)
        corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)
        n = n_subcarriers
        off_diag = corr_matrix[~np.eye(n, dtype=bool)]
        mean_spatial_corr = float(np.mean(off_diag)) if len(off_diag) > 0 else 1.0
    else:
        mean_spatial_corr = 1.0

    features.append(mean_spatial_corr)
    return np.array(features, dtype=float)


FEATURE_NAMES = [
    "sub_means_avg", "sub_stds_avg", "sub_stds_std", "sub_vars_avg", "sub_vars_max",
    "sub_ranges_avg", "sub_ranges_max", "mean_diff", "max_diff", "std_diff",
    "mad_avg", "mad_max", "skew_avg", "kurt_avg", "dom_freq", "total_power",
    "p_band1_breathing", "p_band2_gait", "p_band3_burst", "spectral_entropy", "mean_spatial_corr"
]
