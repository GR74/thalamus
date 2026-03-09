"""Tests for lagged cross-correlation between cortical and thalamic channels."""

import numpy as np
import pandas as pd
import pytest

from src.connectivity.cross_correlation import (
    compute_lagged_cross_correlation,
    LaggedCorrelationResult,
)


SFREQ = 1000.0
N_SAMPLES = 2000


def _make_times(n_samples: int = N_SAMPLES, sfreq: float = SFREQ) -> np.ndarray:
    """Create a time array in seconds."""
    return np.arange(n_samples) / sfreq


def test_identity_lag():
    """Identical signals for cortical and thalamic channels -> optimal_lag should be 0."""
    rng = np.random.default_rng(42)
    signal = np.sin(2 * np.pi * 10 * _make_times()) + 0.1 * rng.standard_normal(N_SAMPLES)

    # 1 cortical channel, 1 thalamic channel, same signal
    gamma_power = np.stack([signal, signal.copy()])
    times = _make_times()
    ch_names = ["CX1-CX2", "ANT1-ANT2"]
    roi_mapping = {
        "left_hippocampus": ["CX1-CX2"],
        "ANT": ["ANT1-ANT2"],
    }

    result = compute_lagged_cross_correlation(
        gamma_power, times, ch_names, roi_mapping,
        max_lag_ms=500.0, sfreq=SFREQ,
    )

    assert isinstance(result, LaggedCorrelationResult)
    assert len(result.correlations) == 1

    row = result.correlations.iloc[0]
    assert row["cortical_ch"] == "CX1-CX2"
    assert row["thalamic_ch"] == "ANT1-ANT2"
    assert row["thalamic_nucleus"] == "ANT"

    # Lag should be 0 for identical signals
    assert abs(row["optimal_lag_ms"]) < 5.0, (
        f"Expected lag ~0 ms for identical signals, got {row['optimal_lag_ms']}"
    )
    # Correlation should be very high
    assert row["max_corr"] > 0.9


def test_shifted_signal():
    """Shift thalamic signal by a known lag and verify detected lag matches.

    Convention: positive optimal_lag_ms means cortex leads thalamus.
    We shift the thalamic signal 50 ms later, so cortex should lead.
    """
    rng = np.random.default_rng(123)
    shift_ms = 50.0
    shift_samples = int(shift_ms / 1000.0 * SFREQ)  # 50 samples

    # Create a signal with clear structure
    t = _make_times()
    base_signal = np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 12 * t)
    noise = 0.05 * rng.standard_normal(N_SAMPLES)

    cortical_signal = base_signal + noise

    # Shift thalamic signal: thalamus is delayed by shift_samples
    thalamic_signal = np.zeros(N_SAMPLES)
    thalamic_signal[shift_samples:] = base_signal[:-shift_samples]
    thalamic_signal[:shift_samples] = base_signal[:shift_samples]  # fill start
    thalamic_signal += 0.05 * rng.standard_normal(N_SAMPLES)

    gamma_power = np.stack([cortical_signal, thalamic_signal])
    ch_names = ["CX1-CX2", "PuM1-PuM2"]
    roi_mapping = {
        "temporal": ["CX1-CX2"],
        "PuM": ["PuM1-PuM2"],
    }

    result = compute_lagged_cross_correlation(
        gamma_power, _make_times(), ch_names, roi_mapping,
        max_lag_ms=500.0, sfreq=SFREQ,
    )

    assert len(result.correlations) == 1
    row = result.correlations.iloc[0]

    # Detected lag should be close to the true shift
    assert abs(row["optimal_lag_ms"] - shift_ms) < 10.0, (
        f"Expected lag ~{shift_ms} ms, got {row['optimal_lag_ms']}"
    )
    # Cortex leads thalamus
    assert row["lag_direction"] == "cortex_leads"
    assert row["max_corr"] > 0.8


def test_uncorrelated():
    """Random uncorrelated signals should produce low correlations."""
    rng = np.random.default_rng(999)
    cortical_signal = rng.standard_normal(N_SAMPLES)
    thalamic_signal = rng.standard_normal(N_SAMPLES)

    gamma_power = np.stack([cortical_signal, thalamic_signal])
    ch_names = ["CX1-CX2", "CM1-CM2"]
    roi_mapping = {
        "frontal": ["CX1-CX2"],
        "CM": ["CM1-CM2"],
    }

    result = compute_lagged_cross_correlation(
        gamma_power, _make_times(), ch_names, roi_mapping,
        max_lag_ms=500.0, sfreq=SFREQ,
    )

    assert len(result.correlations) == 1
    row = result.correlations.iloc[0]

    # Correlation between uncorrelated signals should be low
    assert row["max_corr"] < 0.15, (
        f"Expected low correlation for uncorrelated signals, got {row['max_corr']}"
    )


def test_ranking_order():
    """Multiple cortical channels with different correlation strengths should be
    ranked correctly (highest mean correlation first)."""
    rng = np.random.default_rng(77)
    t = _make_times()
    thalamic_signal = np.sin(2 * np.pi * 8 * t)

    # Cortical channel A: highly correlated (same signal + small noise)
    cortical_a = thalamic_signal + 0.05 * rng.standard_normal(N_SAMPLES)
    # Cortical channel B: moderately correlated (scaled down + more noise)
    cortical_b = 0.5 * thalamic_signal + 0.5 * rng.standard_normal(N_SAMPLES)
    # Cortical channel C: weakly correlated (mostly noise)
    cortical_c = 0.1 * thalamic_signal + rng.standard_normal(N_SAMPLES)

    gamma_power = np.stack([cortical_a, cortical_b, cortical_c, thalamic_signal])
    ch_names = ["CXA1-CXA2", "CXB1-CXB2", "CXC1-CXC2", "MD1-MD2"]
    roi_mapping = {
        "hippocampus": ["CXA1-CXA2"],
        "temporal": ["CXB1-CXB2"],
        "frontal": ["CXC1-CXC2"],
        "MD": ["MD1-MD2"],
    }

    result = compute_lagged_cross_correlation(
        gamma_power, t, ch_names, roi_mapping,
        max_lag_ms=500.0, sfreq=SFREQ,
    )

    assert len(result.correlations) == 3  # 3 cortical x 1 thalamic

    # Check cortical ranking
    ranking = result.cortical_ranking
    assert len(ranking) == 3
    # Rank 1 should be the most correlated channel (A)
    assert ranking.iloc[0]["cortical_ch"] == "CXA1-CXA2"
    assert ranking.iloc[0]["rank"] == 1
    # Rank 2 should be B
    assert ranking.iloc[1]["cortical_ch"] == "CXB1-CXB2"
    assert ranking.iloc[1]["rank"] == 2
    # Rank 3 should be C (least correlated)
    assert ranking.iloc[2]["cortical_ch"] == "CXC1-CXC2"
    assert ranking.iloc[2]["rank"] == 3

    # Mean correlations should be in descending order
    corrs = ranking["mean_corr_to_thalamus"].values
    assert corrs[0] > corrs[1] > corrs[2]

    # Thalamic summary should point to the best cortical channel
    assert len(result.thalamic_summary) == 1
    assert result.thalamic_summary.iloc[0]["nucleus"] == "MD"
    assert result.thalamic_summary.iloc[0]["best_cortical_ch"] == "CXA1-CXA2"


def test_empty_no_thalamic():
    """roi_mapping with no thalamic channels should produce empty results."""
    rng = np.random.default_rng(55)
    gamma_power = rng.standard_normal((2, N_SAMPLES))
    ch_names = ["CX1-CX2", "CX2-CX3"]
    roi_mapping = {
        "hippocampus": ["CX1-CX2"],
        "temporal": ["CX2-CX3"],
    }

    result = compute_lagged_cross_correlation(
        gamma_power, _make_times(), ch_names, roi_mapping,
        max_lag_ms=500.0, sfreq=SFREQ,
    )

    assert isinstance(result, LaggedCorrelationResult)
    assert len(result.correlations) == 0
    assert len(result.cortical_ranking) == 0
    assert len(result.thalamic_summary) == 0
