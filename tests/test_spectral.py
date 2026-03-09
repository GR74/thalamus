"""Tests for spectral analysis modules."""

import numpy as np
import pytest

from src.preprocessing.pipeline import preprocess
from src.spectral.tfr import compute_tfr
from src.spectral.gamma import extract_band_power, compute_gamma_timecourse
from src.spectral.onset import detect_gamma_onset, detect_all_onsets, OnsetResult


@pytest.fixture(scope="module")
def preproc_raw(synthetic_result, config):
    contacts = synthetic_result.contacts
    return preprocess(synthetic_result.raw.copy(), contacts, config)


@pytest.fixture(scope="module")
def tfr_result(preproc_raw, synthetic_result, config):
    sz = synthetic_result.seizures.iloc[0]
    tmin = max(0, sz["onset_time"] - 15)
    tmax = min(preproc_raw.raw.times[-1], sz["end_time"] + 5)
    baseline_window = (tmin, sz["onset_time"] - 3)
    return compute_tfr(preproc_raw.raw, tmin, tmax, config, baseline_window=baseline_window)


def test_tfr_shape(tfr_result, preproc_raw, config):
    n_ch = len(preproc_raw.raw.ch_names)
    assert tfr_result.power.shape[0] == n_ch
    assert tfr_result.power.shape[1] == len(tfr_result.freqs)
    assert tfr_result.power.shape[2] == len(tfr_result.times)


def test_tfr_frequencies(tfr_result):
    assert tfr_result.freqs[0] >= 1.0
    assert tfr_result.freqs[-1] <= 260.0
    assert len(tfr_result.freqs) > 10


def test_tfr_not_all_zeros(tfr_result):
    assert np.any(tfr_result.power != 0)


def test_extract_band_power(tfr_result):
    gamma = extract_band_power(tfr_result, (30, 100))
    assert gamma.shape[0] == tfr_result.power.shape[0]
    assert gamma.shape[1] == tfr_result.power.shape[2]


def test_gamma_timecourse(tfr_result, config):
    gamma = compute_gamma_timecourse(tfr_result, config)
    assert gamma.shape[0] == tfr_result.power.shape[0]
    assert gamma.shape[1] == tfr_result.power.shape[2]


def test_onset_detection_returns_result(config):
    rng = np.random.default_rng(42)
    n = 5000
    gamma_power = rng.normal(0, 1, n)
    # Add a burst above threshold
    gamma_power[3000:3500] = 5.0
    times = np.arange(n) / 1000.0

    result = detect_gamma_onset(gamma_power, times, "test_ch", (0, 2.0), config)
    assert isinstance(result, OnsetResult)
    assert result.channel == "test_ch"


def test_onset_detection_finds_sustained(config):
    n = 5000
    gamma_power = np.zeros(n)
    gamma_power[2000:2500] = 10.0  # 500ms burst, well above any threshold
    times = np.arange(n) / 1000.0

    result = detect_gamma_onset(gamma_power, times, "test_ch", (0, 1.0), config)
    assert result.sustained is True
    assert result.onset_time is not None
    assert 1.8 < result.onset_time < 2.5


def test_onset_detection_rejects_short_burst(config):
    n = 5000
    gamma_power = np.zeros(n)
    gamma_power[2000:2050] = 10.0  # Only 50ms burst
    times = np.arange(n) / 1000.0

    result = detect_gamma_onset(gamma_power, times, "test_ch", (0, 1.0), config)
    assert result.sustained is False


def test_detect_all_onsets(tfr_result, config):
    baseline_window = (tfr_result.times[0], tfr_result.times[0] + 5)
    df = detect_all_onsets(tfr_result, baseline_window, config)
    assert len(df) == len(tfr_result.ch_names)
    assert "channel" in df.columns
    assert "sustained" in df.columns
    assert "onset_time" in df.columns
