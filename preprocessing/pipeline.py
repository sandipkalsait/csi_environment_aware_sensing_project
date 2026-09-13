import numpy as np

from .filtering import fill_missing_csi, remove_noise, smooth_signal
from .normalization import normalize_signal
from .phase_processing import detrend_phase, unwrap_phase
from .subcarrier_selection import select_subcarriers


def _amplitude_matrix(raw_csi):
    raw = np.asarray(raw_csi)
    if raw.ndim != 2:
        raise ValueError("CSI must be a 2-D array: samples x subcarriers.")
    if np.iscomplexobj(raw):
        return np.abs(raw).astype(float)
    return raw.astype(float)


def preprocess_csi(raw_csi, max_subcarriers=16, filter_window=11):
    """Run the architecture's preprocessing block.

    Order:
    noise/missing handling -> filtering -> normalization -> phase processing
    -> subcarrier selection.
    """
    raw = np.asarray(raw_csi)
    amplitude = _amplitude_matrix(raw)
    missing_ratio = float(np.mean(~np.isfinite(amplitude)))

    cleaned = fill_missing_csi(amplitude)
    noise_removed = remove_noise(cleaned)
    filtered = smooth_signal(noise_removed, window=filter_window)
    normalized, normalization_stats = normalize_signal(filtered, return_stats=True)

    phase = unwrap_phase(raw)
    phase_available = bool(np.iscomplexobj(raw))
    if phase.shape == amplitude.shape:
        phase = fill_missing_csi(phase)
        phase = detrend_phase(phase)
    else:
        phase = np.zeros_like(normalized)

    selected, selected_indices = select_subcarriers(
        normalized,
        max_subcarriers=max_subcarriers,
        return_indices=True,
    )
    selected_phase = phase[:, selected_indices]
    mean = np.asarray(normalization_stats["mean"], dtype=float)
    std = np.asarray(normalization_stats["std"], dtype=float)

    return {
        "raw": raw,
        "amplitude": amplitude,
        "cleaned": cleaned,
        "noise_removed": noise_removed,
        "filtered": filtered,
        "normalized": normalized,
        "selected": selected,
        "phase": selected_phase,
        "selected_indices": selected_indices.tolist(),
        "diagnostics": {
            "raw_samples": int(amplitude.shape[0]),
            "raw_subcarriers": int(amplitude.shape[1]),
            "selected_subcarriers": int(selected.shape[1]),
            "missing_csi_ratio": round(missing_ratio, 4),
            "phase_available": phase_available,
            "normalization": {
                "mean_min": round(float(np.min(mean)), 4),
                "mean_max": round(float(np.max(mean)), 4),
                "std_min": round(float(np.min(std)), 4),
                "std_max": round(float(np.max(std)), 4),
            },
        },
    }
