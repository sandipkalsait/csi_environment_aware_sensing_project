import numpy as np


def fill_missing_csi(csi):
    """Interpolate missing CSI values column by column."""
    csi = np.asarray(csi, dtype=float)
    if csi.ndim != 2:
        raise ValueError("CSI must be a 2-D array: samples x subcarriers.")

    filled = csi.copy()
    for column in range(filled.shape[1]):
        values = filled[:, column]
        finite = np.isfinite(values)
        if finite.all():
            continue
        if not finite.any():
            filled[:, column] = 0.0
            continue

        x = np.arange(len(values))
        filled[:, column] = np.interp(x, x[finite], values[finite])
    return filled


def remove_noise(csi, z_threshold=4.0):
    """Clip impulsive outliers using a median/MAD estimate."""
    csi = fill_missing_csi(csi)
    median = np.median(csi, axis=0)
    mad = np.median(np.abs(csi - median), axis=0)
    robust_std = 1.4826 * mad
    robust_std[robust_std == 0] = np.std(csi[:, robust_std == 0], axis=0) if np.any(robust_std == 0) else 1.0
    robust_std = np.where(robust_std == 0, 1.0, robust_std)

    lower = median - z_threshold * robust_std
    upper = median + z_threshold * robust_std
    return np.clip(csi, lower, upper)


def smooth_signal(csi, window=11, polyorder=2):
    csi = np.asarray(csi, dtype=float)
    if len(csi) < window:
        return csi.copy()
    if window % 2 == 0:
        window += 1
    window = min(window, len(csi) if len(csi) % 2 == 1 else len(csi) - 1)
    if window <= polyorder:
        return csi.copy()
    pad = window // 2
    padded = np.pad(csi, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(window) / window
    return np.vstack([
        np.convolve(padded[:, column], kernel, mode="valid")
        for column in range(csi.shape[1])
    ]).T
