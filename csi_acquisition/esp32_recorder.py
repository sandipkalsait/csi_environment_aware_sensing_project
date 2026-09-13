"""ESP32 Data Collection and Recording Tool.

Supports starting, stopping, labeling, and saving raw ESP32 CSI recordings
along with session metadata. Preserves raw CSI data without destructive modification.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
import numpy as np
import pandas as pd


class ESP32CSIRecorder:
    """Utility for acquiring, labeling, and storing ESP32 raw CSI streams."""

    def __init__(
        self,
        output_dir: Union[str, Path] = "data/raw/esp32",
        device_id: str = "esp32_01",
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device_id = device_id
        self.is_recording: bool = False
        self.current_session_id: Optional[str] = None
        self.packets_buffer: List[Dict[str, Any]] = []
        self.session_metadata: Dict[str, Any] = {}

    def start_session(
        self,
        subject_id: str = "P01",
        environment_id: str = "Room_A",
        activity_label: str = "Stationary",
        session_id: Optional[str] = None,
        notes: str = "",
    ) -> str:
        """Start a new CSI recording session."""
        if self.is_recording:
            raise RuntimeError(f"Session {self.current_session_id} is already in progress.")

        timestamp_str = time.strftime("%Y%m%d_%H%M%S")
        self.current_session_id = session_id or f"session_{timestamp_str}_{subject_id}_{activity_label}"
        self.is_recording = True
        self.packets_buffer.clear()

        self.session_metadata = {
            "session_id": self.current_session_id,
            "device_id": self.device_id,
            "subject_id": subject_id,
            "environment_id": environment_id,
            "activity": activity_label,
            "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "recording_timestamp": timestamp_str,
            "notes": notes,
        }
        print(f"[ESP32 Recorder] Started session: {self.current_session_id}")
        return self.current_session_id

    def add_packet(
        self,
        csi_values: Union[List[float], np.ndarray],
        timestamp: Optional[float] = None,
        packet_id: Optional[int] = None,
        rssi: float = -50.0,
        noise_floor: float = -90.0,
    ) -> None:
        """Append a single CSI packet to the current recording buffer."""
        if not self.is_recording:
            raise RuntimeError("Cannot add packet: No active recording session.")

        pkt_id = packet_id if packet_id is not None else len(self.packets_buffer)
        ts = timestamp if timestamp is not None else time.time()
        csi_arr = np.asarray(csi_values, dtype=float)

        row_dict = {
            "timestamp": ts,
            "packet_id": pkt_id,
            "rssi": rssi,
            "noise_floor": noise_floor,
        }
        for i, val in enumerate(csi_arr):
            row_dict[f"csi_{i}"] = val

        self.packets_buffer.append(row_dict)

    def stop_session(self) -> Dict[str, Any]:
        """Stop current session and save raw CSV and metadata.json files."""
        if not self.is_recording or self.current_session_id is None:
            raise RuntimeError("No active recording session to stop.")

        self.is_recording = False
        duration = len(self.packets_buffer)

        session_dir = self.output_dir / self.current_session_id
        session_dir.mkdir(parents=True, exist_ok=True)

        csv_path = session_dir / "csi_raw.csv"
        meta_path = session_dir / "metadata.json"

        if self.packets_buffer:
            df = pd.DataFrame(self.packets_buffer)
            df.to_csv(csv_path, index=False)
            csi_cols = [c for c in df.columns if c.startswith("csi_")]
            n_subcarriers = len(csi_cols)
        else:
            df = pd.DataFrame(columns=["timestamp", "packet_id", "rssi", "noise_floor"])
            df.to_csv(csv_path, index=False)
            n_subcarriers = 0

        self.session_metadata["end_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.session_metadata["total_packets"] = len(self.packets_buffer)
        self.session_metadata["subcarrier_count"] = n_subcarriers
        self.session_metadata["raw_csv_file"] = csv_path.name

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(self.session_metadata, f, indent=2)

        print(f"[ESP32 Recorder] Stopped session: {self.current_session_id}")
        print(f"  Raw CSV saved to: {csv_path}")
        print(f"  Metadata saved to: {meta_path}")

        result_info = {
            "session_id": self.current_session_id,
            "csv_path": str(csv_path),
            "metadata_path": str(meta_path),
            "packets_recorded": len(self.packets_buffer),
        }
        self.current_session_id = None
        return result_info


def main():
    parser = argparse.ArgumentParser(description="ESP32 CSI Recording CLI Utility")
    parser.add_argument("--outdir", type=str, default="data/raw/esp32", help="Output raw data directory")
    parser.add_argument("--subject", type=str, default="P01", help="Subject ID e.g. P01")
    parser.add_argument("--environment", type=str, default="Room_A", help="Environment ID e.g. Room_A")
    parser.add_argument("--activity", type=str, default="Standing", help="Activity label e.g. Standing, Walking")
    parser.add_argument("--duration", type=int, default=10, help="Recording duration in seconds (demo mode)")
    args = parser.parse_args()

    recorder = ESP32CSIRecorder(output_dir=args.outdir)
    session_id = recorder.start_session(
        subject_id=args.subject,
        environment_id=args.environment,
        activity_label=args.activity,
        notes="CLI session recording",
    )

    print(f"Simulating ESP32 CSI acquisition for {args.duration} seconds...")
    start_t = time.time()
    packet_cnt = 0
    rng = np.random.default_rng(42)

    while time.time() - start_t < args.duration:
        # Generate representative 64-subcarrier CSI packet
        sample_csi = 10.0 + rng.normal(0, 0.5, 64)
        recorder.add_packet(csi_values=sample_csi, rssi=-45.0, noise_floor=-92.0)
        packet_cnt += 1
        time.sleep(0.05)  # 20 Hz simulation

    info = recorder.stop_session()
    print(f"Session finished successfully: {info}")


if __name__ == "__main__":
    main()
