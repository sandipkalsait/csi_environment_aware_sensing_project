import numpy as np
import json

from pipeline import run_csi_sensing_pipeline


def make_demo_csi(n=300, subcarriers=32):
    rng = np.random.default_rng(42)
    t = np.linspace(0, 10, n)
    data = []
    for i in range(subcarriers):
        breathing = 0.15 * np.sin(2 * np.pi * 0.25 * t + i * 0.04)
        movement = 0.05 * np.sin(2 * np.pi * 1.2 * t + i * 0.08)
        noise = rng.normal(0, 0.03, n)
        data.append(1.0 + breathing + movement + noise)
    return np.array(data).T


def run_pipeline(csi, metadata=None, include_arrays=False, reliability_threshold=0.60):
    return run_csi_sensing_pipeline(
        csi,
        metadata=metadata,
        include_arrays=include_arrays,
        reliability_threshold=reliability_threshold,
    )


if __name__ == "__main__":
    csi = make_demo_csi()
    result = run_pipeline(csi)
    print("\n=== CSI SENSING DEMO ===")
    print(json.dumps(result, indent=2))
