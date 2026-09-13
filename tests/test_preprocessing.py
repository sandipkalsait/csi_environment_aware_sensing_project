"""Unit Tests for CSI Preprocessing & Window Building."""

import unittest
import numpy as np

from preprocessing.filtering import fill_missing_csi, remove_noise, smooth_signal
from preprocessing.normalization import CSINormalizer
from preprocessing.phase_processing import unwrap_phase, detrend_phase
from preprocessing.subcarrier_selection import select_subcarriers
from preprocessing.window_builder import CSIWindowBuilder


class TestCSIPreprocessing(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.raw_csi = self.rng.normal(10.0, 1.0, (200, 32))

    def test_fill_missing_csi(self):
        corrupted = self.raw_csi.copy()
        corrupted[10:15, 2] = np.nan
        filled = fill_missing_csi(corrupted)
        self.assertFalse(np.isnan(filled).any())
        self.assertEqual(filled.shape, (200, 32))

    def test_remove_noise(self):
        corrupted = self.raw_csi.copy()
        corrupted[50, 5] = 1000.0  # Impulsive spike
        cleaned = remove_noise(corrupted, z_threshold=4.0)
        self.assertLess(cleaned[50, 5], 100.0)

    def test_smooth_signal(self):
        smoothed = smooth_signal(self.raw_csi, window=11)
        self.assertEqual(smoothed.shape, self.raw_csi.shape)

    def test_csi_normalizer_fit_transform(self):
        normalizer = CSINormalizer()
        normalizer.fit(self.raw_csi[:100])
        self.assertTrue(normalizer.is_fitted)

        transformed = normalizer.transform(self.raw_csi[100:])
        self.assertEqual(transformed.shape, (100, 32))

    def test_phase_processing(self):
        complex_csi = self.raw_csi * np.exp(1j * self.rng.uniform(-np.pi, np.pi, self.raw_csi.shape))
        unwrapped = unwrap_phase(complex_csi)
        detrended = detrend_phase(unwrapped)
        self.assertEqual(unwrapped.shape, (200, 32))
        self.assertEqual(detrended.shape, (200, 32))

    def test_subcarrier_selection(self):
        selected, indices = select_subcarriers(self.raw_csi, max_subcarriers=16, return_indices=True)
        self.assertEqual(selected.shape, (200, 16))
        self.assertEqual(len(indices), 16)

    def test_window_builder(self):
        builder = CSIWindowBuilder(window_size=50, stride=25)
        windows = builder.create_windows(self.raw_csi)
        # For 200 frames, window=50, stride=25 -> (200 - 50) // 25 + 1 = 7 windows
        self.assertEqual(windows.shape, (7, 50, 32))


if __name__ == "__main__":
    unittest.main()
