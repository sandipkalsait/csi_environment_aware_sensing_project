"""Sliding Window Generator for CSI Time Series.

Segments continuous CSI streams into fixed-duration overlapping windows
for temporal ML feature extraction and model inference.
"""

from typing import List, Tuple, Dict, Any, Optional
import numpy as np
from data.common_csi import CSISession


class CSIWindowBuilder:
    """Configurable sliding window builder for CSI session matrices."""

    def __init__(self, window_size: int = 100, stride: int = 25):
        """
        Args:
            window_size: Number of CSI frames per window.
            stride: Step size (stride) in frames between window start positions.
        """
        if window_size <= 0 or stride <= 0:
            raise ValueError("window_size and stride must be positive integers.")
        self.window_size = window_size
        self.stride = stride

    def create_windows(self, csi_matrix: np.ndarray) -> np.ndarray:
        """
        Segment 2D CSI matrix (n_frames, n_subcarriers) into 3D array
        (n_windows, window_size, n_subcarriers).
        """
        csi = np.asarray(csi_matrix, dtype=float)
        if csi.ndim != 2:
            raise ValueError("csi_matrix must be a 2D array: n_frames x n_subcarriers.")

        n_frames, n_subcarriers = csi.shape
        if n_frames < self.window_size:
            # If total frames is shorter than window_size, pad using edge mode
            pad_length = self.window_size - n_frames
            padded = np.pad(csi, ((0, pad_length), (0, 0)), mode="edge")
            return np.expand_dims(padded, axis=0)

        n_windows = (n_frames - self.window_size) // self.stride + 1
        windows = np.zeros((n_windows, self.window_size, n_subcarriers), dtype=float)

        for i in range(n_windows):
            start = i * self.stride
            end = start + self.window_size
            windows[i] = csi[start:end]

        return windows

    def create_session_windows(
        self, session: CSISession
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """
        Generate window arrays and matching metadata list for a CSISession.
        Returns:
            windows: Array of shape (n_windows, window_size, n_subcarriers)
            window_metadata: List of dicts containing session_id, subject_id, activity_label, etc.
        """
        amplitude = session.amplitude
        windows = self.create_windows(amplitude)
        
        meta_list = []
        for i in range(len(windows)):
            start_frame = i * self.stride
            end_frame = min(start_frame + self.window_size, session.n_packets)
            ts_start = float(session.timestamps[start_frame]) if len(session.timestamps) > start_frame else float(start_frame)
            ts_end = float(session.timestamps[end_frame - 1]) if len(session.timestamps) >= end_frame and end_frame > 0 else float(end_frame)
            
            meta_list.append({
                "session_id": session.session_id,
                "subject_id": session.subject_id,
                "environment_id": session.environment_id,
                "activity_label": session.activity_label,
                "window_index": i,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "start_timestamp": ts_start,
                "end_timestamp": ts_end,
            })
            
        return windows, meta_list
