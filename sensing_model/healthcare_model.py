import numpy as np


def _clip01(value):
    return float(max(0.0, min(1.0, value)))


def _dominant_frequency(signal, low_hz, high_hz, fs=30.0):
    signal = np.asarray(signal, dtype=float)
    if len(signal) < 3:
        return 0.0, 0.0
    signal = signal - np.mean(signal)
    f = np.fft.rfftfreq(len(signal), d=1.0 / fs)
    p = np.abs(np.fft.rfft(signal)) ** 2 / max(len(signal), 1)
    mask = (f >= low_hz) & (f <= high_hz)
    if not np.any(mask):
        return 0.0, 0.0

    band_power = p[mask]
    peak_index = int(np.argmax(band_power))
    peak_power = float(band_power[peak_index])
    background = float(np.mean(band_power) + 1e-9)
    confidence = _clip01((peak_power / background - 1.0) / 8.0)
    return float(f[mask][peak_index]), confidence


def estimate_vitals(csi, fs=30.0):
    """Estimate respiration/heart-rate candidates from signal periodicity.

    This is a research/demo estimator and must NOT be used for diagnosis.
    """
    signal = np.mean(csi, axis=1)
    respiration_hz, respiration_confidence = _dominant_frequency(signal, 0.10, 0.50, fs)
    heart_hz, heart_confidence = _dominant_frequency(signal, 0.80, 2.00, fs)

    return {
        "respiration_rate_bpm": round(respiration_hz * 60, 2),
        "heart_rate_bpm": round(heart_hz * 60, 2),
        "respiration_confidence": round(respiration_confidence, 4),
        "heart_confidence": round(heart_confidence, 4),
        "confidence": round((respiration_confidence + heart_confidence) / 2.0, 4),
        "status": "Prototype estimate - not medical diagnosis",
    }
