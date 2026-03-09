"""Tests for preprocessing pipeline."""

import numpy as np

from src.preprocessing.bad_channels import detect_bad_channels
from src.preprocessing.pipeline import preprocess


def test_bad_channel_detection(synthetic_result, config):
    report = detect_bad_channels(synthetic_result.raw, config)
    assert hasattr(report, "all_bad")
    assert isinstance(report.all_bad, list)


def test_preprocessing_produces_output(synthetic_result, config):
    contacts = synthetic_result.contacts
    result = preprocess(synthetic_result.raw.copy(), contacts, config)
    assert result.raw is not None
    assert result.reference_type == "bipolar"
    assert len(result.raw.ch_names) > 0


def test_bipolar_channel_names(synthetic_result, config):
    contacts = synthetic_result.contacts
    result = preprocess(synthetic_result.raw.copy(), contacts, config)
    # Bipolar channels should have format "XX1-XX2"
    for ch in result.raw.ch_names:
        assert "-" in ch, f"Expected bipolar channel name, got {ch}"


def test_preprocessing_reduces_channels(synthetic_result, config):
    contacts = synthetic_result.contacts
    n_orig = len(synthetic_result.raw.ch_names)
    result = preprocess(synthetic_result.raw.copy(), contacts, config)
    # Bipolar re-ref reduces channels (n-1 per shaft)
    assert len(result.raw.ch_names) < n_orig


def test_preprocessing_filters_applied(synthetic_result, config):
    contacts = synthetic_result.contacts
    result = preprocess(synthetic_result.raw.copy(), contacts, config)
    assert "l_freq" in result.filters_applied
    assert "h_freq" in result.filters_applied
