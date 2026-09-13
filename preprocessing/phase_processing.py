import numpy as np


def unwrap_phase(csi):
    """Extract and unwrap CSI phase when complex CSI is available."""
    csi = np.asarray(csi)
    if np.iscomplexobj(csi):
        return np.unwrap(np.angle(csi), axis=0)
    return np.zeros_like(csi, dtype=float)


def detrend_phase(phase):
    """Remove the per-subcarrier phase mean to reduce static offsets."""
    phase = np.asarray(phase, dtype=float)
    return phase - np.mean(phase, axis=0)
