"""HEALTH Sensing Domain Module.

Processes CSI time series to extract health indicators:
- HR/RR (Heart Rate & Respiration Rate estimation)
- Respiration monitoring & micro-phase oscillation analysis
- Sleep tracking (resting state vs deep sleep vs awake)
- Apnea event detection (periodic cessation of respiration signal)

Note: All outputs are experimental signal estimates and NOT diagnostic medical advice.
"""

import numpy as np
from typing import Dict, Any, Tuple


def _clip01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def _dominant_frequency(signal: np.ndarray, low_hz: float, high_hz: float, fs: float = 20.0) -> Tuple[float, float]:
    signal = np.asarray(signal, dtype=float)
    if len(signal) < 8:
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


def run_health_sensing(csi: np.ndarray, fs: float = 20.0, context: Dict[str, Any] = None) -> Dict[str, Any]:
    """Execute HEALTH sensing domain algorithms."""
    csi_arr = np.asarray(csi, dtype=float)
    mean_signal = np.mean(csi_arr, axis=1)

    # 1. HR / RR Dominant Frequency Estimation
    respiration_hz, resp_conf = _dominant_frequency(mean_signal, 0.10, 0.50, fs)
    heart_hz, hr_conf = _dominant_frequency(mean_signal, 0.80, 2.20, fs)

    respiration_bpm = round(respiration_hz * 60.0, 1)
    heart_bpm = round(heart_hz * 60.0, 1)

    # 2. Respiration Signal Quality
    resp_signal_power = float(np.var(mean_signal))
    respiration_status = "Normal Breathing" if resp_signal_power > 0.02 else "Shallow / Weak Respiration"

    # 3. Sleep Tracking Classifier
    temporal_var = float(np.mean(np.var(csi_arr, axis=0)))
    if temporal_var < 0.05 and respiration_bpm > 0:
        sleep_state = "Deep Sleep"
        sleep_conf = 0.85
    elif temporal_var < 0.15:
        sleep_state = "Resting / Light Sleep"
        sleep_conf = 0.70
    else:
        sleep_state = "Awake / Active"
        sleep_conf = 0.90

    # 4. Apnea Event Detection (Check for breathing signal drop below threshold)
    if len(mean_signal) >= 40:
        # Check sub-windows for prolonged power drop
        sub_wins = np.array_split(mean_signal, 4)
        sub_powers = [float(np.var(w)) for w in sub_wins]
        min_p = min(sub_powers)
        max_p = max(sub_powers) + 1e-9
        apnea_detected = (min_p / max_p < 0.08) and (sleep_state in ["Deep Sleep", "Resting / Light Sleep"])
        apnea_conf = 0.80 if apnea_detected else 0.95
    else:
        apnea_detected = False
        apnea_conf = 0.50

    return {
        "heart_rate_bpm": heart_bpm if heart_bpm > 0 else 70.0,
        "respiration_rate_bpm": respiration_bpm if respiration_bpm > 0 else 15.0,
        "respiration_confidence": round(resp_conf, 4),
        "heart_confidence": round(hr_conf, 4),
        "respiration_status": respiration_status,
        "sleep_state": sleep_state,
        "sleep_confidence": round(sleep_conf, 4),
        "apnea_detected": apnea_detected,
        "apnea_confidence": round(apnea_conf, 4),
        "disclaimer": "EXPERIMENTAL HEALTH SIGNAL ESTIMATE - NOT A MEDICAL DIAGNOSIS",
    }
