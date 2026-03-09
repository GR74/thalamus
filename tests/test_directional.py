"""Tests for directional connectivity (Phase Slope Index) module."""

import numpy as np
import pandas as pd
import pytest
import mne

from src.connectivity.directional import (
    compute_psi,
    compute_psi_dynamic,
    DirectionalConnectivityResult,
)


@pytest.fixture()
def small_raw():
    """Create a minimal 4-channel SEEG Raw object for PSI tests."""
    sfreq = 512.0
    n_samples = int(4 * sfreq)  # 4 seconds
    n_channels = 4
    rng = np.random.default_rng(42)
    data = rng.standard_normal((n_channels, n_samples)) * 1e-6
    ch_names = ["CH1", "CH2", "CH3", "CH4"]
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="seeg")
    raw = mne.io.RawArray(data, info, verbose=False)
    return raw


@pytest.fixture()
def roi_mapping():
    """ROI mapping for the 4-channel setup: 2 channels per ROI."""
    return {"ROI_A": ["CH1", "CH2"], "ROI_B": ["CH3", "CH4"]}


@pytest.fixture()
def psi_result(small_raw, roi_mapping):
    """Compute PSI once and reuse across tests."""
    return compute_psi(
        small_raw, tmin=0.0, tmax=4.0, roi_mapping=roi_mapping,
        band=(30, 100), n_fft=512,
    )


def test_psi_matrix_shape(psi_result):
    """PSI matrix shape should be (n_rois, n_rois)."""
    assert psi_result.psi_matrix.shape == (2, 2)


def test_psi_antisymmetric(psi_result):
    """PSI should be antisymmetric: psi[i,j] ~ -psi[j,i]."""
    mat = psi_result.psi_matrix
    np.testing.assert_allclose(mat, -mat.T, atol=1e-12)


def test_psi_diagonal_zero(psi_result):
    """PSI diagonal entries should be exactly zero."""
    diag = np.diag(psi_result.psi_matrix)
    np.testing.assert_array_equal(diag, 0.0)


def test_net_direction_columns(psi_result):
    """net_direction DataFrame should have expected columns."""
    expected_cols = ["roi_from", "roi_to", "psi_value", "direction_label"]
    assert list(psi_result.net_direction.columns) == expected_cols


def test_psi_result_type(psi_result):
    """Result should be a DirectionalConnectivityResult dataclass."""
    assert isinstance(psi_result, DirectionalConnectivityResult)


def test_psi_roi_names_sorted(psi_result):
    """ROI names should be sorted alphabetically."""
    assert psi_result.roi_names == sorted(psi_result.roi_names)


def test_psi_band_stored(psi_result):
    """The frequency band should be stored in the result."""
    assert psi_result.band == (30, 100)


def test_psi_net_direction_no_self_pairs(psi_result):
    """net_direction should not contain self-pairs (roi_from == roi_to)."""
    df = psi_result.net_direction
    if len(df) > 0:
        assert not (df["roi_from"] == df["roi_to"]).any()


def test_psi_channels_filtered(small_raw):
    """Channels not in roi_mapping should be excluded from computation."""
    # Create mapping that only includes 2 of 4 channels
    partial_mapping = {"ROI_X": ["CH1"], "ROI_Y": ["CH3"]}
    result = compute_psi(
        small_raw, tmin=0.0, tmax=4.0, roi_mapping=partial_mapping,
        band=(30, 100), n_fft=512,
    )
    assert result.psi_matrix.shape == (2, 2)
    assert len(result.roi_names) == 2


def test_psi_dynamic_returns_list_and_times(small_raw, roi_mapping):
    """compute_psi_dynamic should return a list of results and time array."""
    # Use a long enough Raw for at least one window
    sfreq = 512.0
    n_samples = int(10 * sfreq)  # 10 seconds
    rng = np.random.default_rng(99)
    data = rng.standard_normal((4, n_samples)) * 1e-6
    ch_names = ["CH1", "CH2", "CH3", "CH4"]
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="seeg")
    raw_long = mne.io.RawArray(data, info, verbose=False)

    results, times = compute_psi_dynamic(
        raw_long, tmin=0.0, tmax=10.0, roi_mapping=roi_mapping,
        band=(30, 100), window_sec=4.0, overlap=0.75,
    )
    assert isinstance(results, list)
    assert len(results) > 0
    assert isinstance(results[0], DirectionalConnectivityResult)
    assert isinstance(times, np.ndarray)
    assert len(times) == len(results)


def test_psi_dynamic_single_window_fallback(small_raw, roi_mapping):
    """When data is shorter than one window, should still return one result."""
    # 4s data with a 4s window should produce at least one result
    results, times = compute_psi_dynamic(
        small_raw, tmin=0.0, tmax=4.0, roi_mapping=roi_mapping,
        band=(30, 100), window_sec=4.0, overlap=0.75,
    )
    assert len(results) >= 1
    assert len(times) >= 1


def test_psi_dynamic_all_windows_consistent_shape(small_raw, roi_mapping):
    """All windows from dynamic PSI should have the same matrix shape."""
    sfreq = 512.0
    n_samples = int(12 * sfreq)
    rng = np.random.default_rng(7)
    data = rng.standard_normal((4, n_samples)) * 1e-6
    ch_names = ["CH1", "CH2", "CH3", "CH4"]
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="seeg")
    raw_long = mne.io.RawArray(data, info, verbose=False)

    results, times = compute_psi_dynamic(
        raw_long, tmin=0.0, tmax=12.0, roi_mapping=roi_mapping,
        band=(30, 100), window_sec=4.0, overlap=0.75,
    )
    for r in results:
        assert r.psi_matrix.shape == (2, 2)
        assert r.roi_names == results[0].roi_names
