import numpy as np


def select_subcarriers(csi, max_subcarriers=16, return_indices=False):
    csi = np.asarray(csi)
    if csi.ndim != 2:
        raise ValueError("CSI must be a 2-D array: samples x subcarriers.")
    count = min(max_subcarriers, csi.shape[1])
    energy = np.var(csi, axis=0)
    ranked = np.argsort(energy)[::-1][:count]
    indices = np.sort(ranked)
    selected = csi[:, indices]
    if return_indices:
        return selected, indices
    return selected
