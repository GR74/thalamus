"""Tests for phase-amplitude coupling (PAC) module."""

import numpy as np
import pandas as pd
import pytest
import mne

from src.spectral.pac import (
    _modulation_index_tort,
    compute_pac,
    aggregate_pac_to_roi,
    PACResult,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_coupled_signals(sfreq: float = 1000.0, duration: float = 2.0):
    """Create theta-gamma coupled signals for testing.

    A 6 Hz theta signal modulates the amplitude envelope of an 80 Hz gamma
    signal. The modulation index should be clearly above zero.
    """
    t = np.arange(0, duration, 1.0 / sfreq)
    theta = np.sin(2 * np.pi * 6 * t)
    gamma_envelope = 1.0 + 0.8 * theta  # amplitude modulation
    gamma = gamma_envelope * np.sin(2 * np.pi * 80 * t)
    return theta, gamma


def _make_raw(n_channels: int = 3, sfreq: float = 512.0, duration: float = 4.0):
    """Create a minimal MNE Raw object with random data."""
    n_samples = int(duration * sfreq)
    rng = np.random.default_rng(42)
    data = rng.standard_normal((n_channels, n_samples)) * 1e-6
    ch_names = [f"CH{i + 1}" for i in range(n_channels)]
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="seeg")
    return mne.io.RawArray(data, info, verbose=False)


# ---------------------------------------------------------------------------
# Tests for _modulation_index_tort
# ---------------------------------------------------------------------------

class TestModulationIndexTort:

    def test_mi_coupled_signals(self):
        """Coupled theta-gamma signals should produce MI significantly > 0."""
        theta, gamma = _make_coupled_signals(sfreq=1000.0, duration=2.0)
        mi = _modulation_index_tort(theta, gamma, n_bins=18)
        assert mi > 0.01, (
            f"MI for coupled signals should be > 0.01, got {mi:.6f}"
        )

    def test_mi_uncoupled_signals(self):
        """Independent random signals should produce MI near zero."""
        rng = np.random.default_rng(123)
        n = 2000
        phase_signal = rng.standard_normal(n)
        amp_signal = rng.standard_normal(n)
        mi = _modulation_index_tort(phase_signal, amp_signal, n_bins=18)
        assert mi < 0.05, (
            f"MI for uncoupled signals should be < 0.05, got {mi:.6f}"
        )

    def test_mi_nonnegative(self):
        """MI values should be non-negative regardless of input."""
        rng = np.random.default_rng(77)
        for seed in range(5):
            phase = rng.standard_normal(1000)
            amp = rng.standard_normal(1000)
            mi = _modulation_index_tort(phase, amp)
            assert mi >= 0.0, f"MI should be >= 0, got {mi}"

    def test_mi_zero_amplitude(self):
        """All-zero amplitude signal should return MI = 0."""
        phase = np.sin(2 * np.pi * 6 * np.arange(0, 1, 0.001))
        amp = np.zeros_like(phase)
        mi = _modulation_index_tort(phase, amp)
        assert mi == 0.0


# ---------------------------------------------------------------------------
# Tests for compute_pac
# ---------------------------------------------------------------------------

class TestComputePAC:

    def test_compute_pac_shape(self):
        """MI matrix should be (n_channels, n_channels)."""
        raw = _make_raw(n_channels=3, sfreq=512.0, duration=4.0)
        result = compute_pac(raw, tmin=0.0, tmax=4.0)
        assert isinstance(result, PACResult)
        assert result.mi_matrix.shape == (3, 3)

    def test_pac_ch_names(self):
        """Channel names should match the input Raw."""
        raw = _make_raw(n_channels=3, sfreq=512.0, duration=4.0)
        result = compute_pac(raw, tmin=0.0, tmax=4.0)
        assert result.ch_names == ["CH1", "CH2", "CH3"]

    def test_pac_mi_nonneg(self):
        """All MI values in the matrix should be non-negative."""
        raw = _make_raw(n_channels=3, sfreq=512.0, duration=4.0)
        result = compute_pac(raw, tmin=0.0, tmax=4.0)
        assert np.all(result.mi_matrix >= 0), (
            "MI matrix should contain only non-negative values"
        )

    def test_pac_stores_bands(self):
        """PACResult should store the phase and amplitude bands used."""
        raw = _make_raw(n_channels=2, sfreq=512.0, duration=4.0)
        result = compute_pac(
            raw, tmin=0.0, tmax=4.0,
            phase_band=(4, 8), amp_band=(30, 100),
        )
        assert result.phase_band == (4, 8)
        assert result.amp_band == (30, 100)
        assert result.method == "tort"


# ---------------------------------------------------------------------------
# Tests for aggregate_pac_to_roi
# ---------------------------------------------------------------------------

class TestAggregatePACToROI:

    def test_aggregate_pac_to_roi(self):
        """ROI aggregation should produce expected columns and ROI pairs."""
        mi_matrix = np.array([
            [0.10, 0.20, 0.05],
            [0.15, 0.08, 0.12],
            [0.03, 0.07, 0.09],
        ])
        pac = PACResult(
            mi_matrix=mi_matrix,
            ch_names=["A1", "A2", "B1"],
            phase_band=(4, 8),
            amp_band=(30, 100),
            method="tort",
        )
        roi_mapping = {
            "ROI_A": ["A1", "A2"],
            "ROI_B": ["B1"],
        }
        df = aggregate_pac_to_roi(pac, roi_mapping)

        assert isinstance(df, pd.DataFrame)
        assert "phase_roi" in df.columns
        assert "amp_roi" in df.columns
        assert "mean_mi" in df.columns

        # 2 ROIs -> 2x2 = 4 rows (all pairs including self-pairs)
        assert len(df) == 4

    def test_aggregate_pac_correct_values(self):
        """ROI aggregation should compute correct mean MI for known values."""
        mi_matrix = np.array([
            [0.10, 0.20, 0.05],
            [0.15, 0.08, 0.12],
            [0.03, 0.07, 0.09],
        ])
        pac = PACResult(
            mi_matrix=mi_matrix,
            ch_names=["A1", "A2", "B1"],
            phase_band=(4, 8),
            amp_band=(30, 100),
            method="tort",
        )
        roi_mapping = {
            "ROI_A": ["A1", "A2"],
            "ROI_B": ["B1"],
        }
        df = aggregate_pac_to_roi(pac, roi_mapping)

        # ROI_A phase -> ROI_A amp: mean of mi[0,0], mi[0,1], mi[1,0], mi[1,1]
        row_aa = df[(df["phase_roi"] == "ROI_A") & (df["amp_roi"] == "ROI_A")]
        expected_aa = np.mean([0.10, 0.20, 0.15, 0.08])
        np.testing.assert_almost_equal(row_aa["mean_mi"].values[0], expected_aa)

        # ROI_A phase -> ROI_B amp: mean of mi[0,2], mi[1,2]
        row_ab = df[(df["phase_roi"] == "ROI_A") & (df["amp_roi"] == "ROI_B")]
        expected_ab = np.mean([0.05, 0.12])
        np.testing.assert_almost_equal(row_ab["mean_mi"].values[0], expected_ab)

        # ROI_B phase -> ROI_A amp: mean of mi[2,0], mi[2,1]
        row_ba = df[(df["phase_roi"] == "ROI_B") & (df["amp_roi"] == "ROI_A")]
        expected_ba = np.mean([0.03, 0.07])
        np.testing.assert_almost_equal(row_ba["mean_mi"].values[0], expected_ba)

    def test_aggregate_pac_missing_channels(self):
        """ROI mapping with channels not in PACResult should not crash."""
        mi_matrix = np.array([[0.10, 0.20], [0.15, 0.08]])
        pac = PACResult(
            mi_matrix=mi_matrix,
            ch_names=["A1", "A2"],
            phase_band=(4, 8),
            amp_band=(30, 100),
            method="tort",
        )
        roi_mapping = {
            "ROI_A": ["A1"],
            "ROI_B": ["MISSING_CH"],
        }
        df = aggregate_pac_to_roi(pac, roi_mapping)
        assert len(df) == 4
        # ROI_B has no valid channels, so ROI_A->ROI_B should be 0.0
        row_ab = df[(df["phase_roi"] == "ROI_A") & (df["amp_roi"] == "ROI_B")]
        assert row_ab["mean_mi"].values[0] == 0.0
