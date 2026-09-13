"""Signal Quality Feature Extraction Module.

Extracts objective physical and statistical signal metrics from raw & preprocessed CSI:
- SNR (dB) and SNR proxy
- Residual noise power
- Signal variance and stability
- Packet loss ratio
- Missing CSI ratio
- Temporal change rate
- Amplitude mean and MAD
"""

import numpy as np
from typing import Dict, Any, Tuple, Optional


def _safe_clip01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def _metadata_column(metadata, names):
    if metadata is None:
        return None
    wanted = {name.lower() for name in names}
    if hasattr(metadata, "columns"):
        for column in metadata.columns:
            if str(column).lower() in wanted:
                return metadata[column].to_numpy()
        return None
    if isinstance(metadata, dict):
        for key, value in metadata.items():
            if str(key).lower() in wanted:
                return np.asarray(value)
    return None


def _estimate_packet_loss(metadata, n_frames: int) -> float:
    packet_id = _metadata_column(
        metadata,
        ["packet_id", "packet_index", "sequence", "seq", "seq_no"],
    )
    if packet_id is not None:
        packet_id = np.asarray(packet_id, dtype=float)
        packet_id = packet_id[np.isfinite(packet_id)]
        if len(packet_id) > 1:
            diffs = np.diff(packet_id)
            losses = np.sum(np.maximum(diffs - 1.0, 0.0))
            expected = max(packet_id[-1] - packet_id[0] + 1.0, len(packet_id))
            return _safe_clip01(losses / expected)
    return 0.0


def _rolling_mean(csi: np.ndarray, window: int = 9) -> np.ndarray:
    if len(csi) < 3:
        return csi.copy()
    window = min(window, len(csi) if len(csi) % 2 == 1 else len(csi) - 1)
    if window < 3:
        return csi.copy()
    if window % 2 == 0:
        window -= 1

    pad = window // 2
    padded = np.pad(csi, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(window) / window
    return np.vstack([
        np.convolve(padded[:, column], kernel, mode="valid")
        for column in range(csi.shape[1])
    ]).T


def calculate_quality_features(csi: np.ndarray, raw_csi: Optional[np.ndarray] = None, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, float]:
    """Extract signal quality features as a dictionary."""
    csi_arr = np.asarray(csi, dtype=float)
    raw = np.asarray(raw_csi if raw_csi is not None else csi_arr)

    # Missing CSI ratio
    missing_ratio = float(np.mean(~np.isfinite(raw)))

    # Clean missing for temporal stats
    finite_csi = np.where(np.isfinite(csi_arr), csi_arr, 0.0)
    baseline = _rolling_mean(finite_csi)
    residual = finite_csi - baseline

    signal_power = float(np.mean(np.square(finite_csi)))
    noise_power = float(np.mean(np.square(residual)))
    noise_level = float(np.sqrt(noise_power))

    rssi = _metadata_column(metadata, ["rssi"])
    noise_floor = _metadata_column(metadata, ["noise_floor", "noise", "nf"])
    if rssi is not None and noise_floor is not None:
        rssi_arr = np.asarray(rssi, dtype=float)
        nf_arr = np.asarray(noise_floor, dtype=float)
        usable = np.isfinite(rssi_arr) & np.isfinite(nf_arr)
        snr_db = float(np.mean(rssi_arr[usable] - nf_arr[usable])) if np.any(usable) else 0.0
    else:
        snr_db = float(10.0 * np.log10((signal_power + 1e-9) / (noise_power + 1e-9)))

    change_rate = float(np.mean(np.abs(np.diff(finite_csi, axis=0)))) if len(finite_csi) > 1 else 0.0
    stability = _safe_clip01(1.0 / (1.0 + 4.0 * change_rate + 2.0 * noise_level))
    variance = float(np.mean(np.var(finite_csi, axis=0)))
    packet_loss_ratio = _estimate_packet_loss(metadata, len(finite_csi))

    snr_score = _safe_clip01((snr_db + 5.0) / 35.0)
    noise_score = _safe_clip01(1.0 - (noise_power / (signal_power + noise_power + 1e-9)))
    variance_score = _safe_clip01(np.exp(-max(variance - 1.5, 0.0) / 2.5))

    return {
        "snr_db": round(snr_db, 4),
        "snr_score": round(snr_score, 4),
        "noise": round(noise_level, 4),
        "noise_power": round(noise_power, 6),
        "noise_score": round(noise_score, 4),
        "stability": round(stability, 4),
        "packet_loss_ratio": round(packet_loss_ratio, 4),
        "missing_csi_ratio": round(missing_ratio, 4),
        "variance": round(variance, 4),
        "variance_score": round(variance_score, 4),
        "mean_amplitude": round(float(np.mean(np.abs(finite_csi))), 4),
        "signal_power": round(signal_power, 6),
        "change_rate": round(change_rate, 4),
    }


QUALITY_FEATURE_NAMES = [
    "snr_db",
    "snr_score",
    "noise",
    "noise_power",
    "noise_score",
    "stability",
    "packet_loss_ratio",
    "missing_csi_ratio",
    "variance",
    "variance_score",
    "mean_amplitude",
    "signal_power",
    "change_rate",
]


def extract_quality_feature_vector(csi: np.ndarray, raw_csi: Optional[np.ndarray] = None, metadata: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Extract ordered 1D numerical feature vector for ML quality model."""
    feat_dict = calculate_quality_features(csi, raw_csi=raw_csi, metadata=metadata)
    return np.array([feat_dict[k] for k in QUALITY_FEATURE_NAMES], dtype=float)
