"""Tests for configuration loading and validation."""

import pytest
from pathlib import Path

from src.config import PipelineConfig


def test_config_loads(config):
    assert config.sampling_rate == 1000
    assert config.filters.l_freq == 1.0
    assert config.filters.h_freq == 250.0


def test_config_frequency_bands(config):
    bands = config.frequency_bands.as_dict()
    assert "low_gamma" in bands
    assert "high_gamma" in bands
    assert bands["low_gamma"] == (30, 60)


def test_config_tfr_freqs(config):
    freqs = config.tfr.get_freqs()
    assert len(freqs) > 0
    assert freqs[0] >= 1.0
    assert freqs[-1] <= 250.0


def test_config_tfr_n_cycles(config):
    freqs = config.tfr.get_freqs()
    n_cycles = config.tfr.get_n_cycles(freqs)
    assert len(n_cycles) == len(freqs)
    assert all(c >= 3 for c in n_cycles)


def test_config_gamma_onset(config):
    assert config.gamma_onset.threshold_k > 0
    assert config.gamma_onset.min_duration_ms >= 100


def test_config_paths(config):
    path = config.get_path("results")
    assert isinstance(path, Path)


def test_config_invalid_yaml():
    with pytest.raises(Exception):
        PipelineConfig.from_yaml("nonexistent.yaml")
