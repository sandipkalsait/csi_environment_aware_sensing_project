import numpy as np
import pandas as pd


def load_csi_csv(path):
    """Load CSI CSV and return timestamp, RSSI and CSI matrix."""
    df = pd.read_csv(path)
    csi_columns = [c for c in df.columns if str(c).lower().startswith("csi_")]
    if not csi_columns:
        raise ValueError("No csi_* columns found in CSV.")
    csi = df[csi_columns].astype(float).to_numpy()
    return df, csi


def save_csi_csv(path, csi, rssi=None):
    """Save a CSI matrix in the project's simple CSV format."""
    data = {f"csi_{i}": csi[:, i] for i in range(csi.shape[1])}
    if rssi is not None:
        data["rssi"] = rssi
    pd.DataFrame(data).to_csv(path, index=False)


def generate_demo_csi(samples=300, subcarriers=32, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 1, (samples, subcarriers))
