"""Tests for HFO (high-frequency oscillation) detection in spectral/hfo.py."""

import numpy as np
import pandas as pd
import mne

from src.spectral.hfo import (
    HFOEvent,
    HFOResult,
    compute_hfo_cooccurrence,
    compute_hfo_rates,
    compute_soz_enrichment,
    detect_hfos,
)
from src.config import HFOConfig, PipelineConfig


def _make_raw(data: np.ndarray, sfreq: float, ch_names: list[str]) -> mne.io.RawArray:
    """Helper to create an MNE RawArray from numpy data."""
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="seeg")
    raw = mne.io.RawArray(data, info, verbose=False)
    return raw


# ---------------------------------------------------------------------------
# detect_hfos tests
# ---------------------------------------------------------------------------

def test_detect_hfos_with_oscillation():
    """Inject a 150 Hz burst into noise and verify a ripple is detected."""
    sfreq = 2000.0  # Must be > 2 * 250 Hz for ripple band
    duration = 5.0
    n_samples = int(sfreq * duration)
    ch_names = ["Ch1", "Ch2"]
    rng = np.random.default_rng(42)

    # Low-amplitude background noise
    data = rng.normal(0, 1e-6, size=(2, n_samples))

    # Inject a strong 150 Hz oscillation into Ch1 from 2.0s to 2.5s
    burst_start = int(2.0 * sfreq)
    burst_end = int(2.5 * sfreq)
    t_burst = np.arange(burst_end - burst_start) / sfreq
    burst_amplitude = 200e-6  # much larger than noise
    data[0, burst_start:burst_end] += burst_amplitude * np.sin(
        2 * np.pi * 150 * t_burst
    )

    raw = _make_raw(data, sfreq, ch_names)

    # Use relaxed thresholds for synthetic test data
    config = PipelineConfig()
    config.hfo.threshold_sd = 2.0
    config.hfo.min_peak_amplitude_sd = 2.0
    config.hfo.min_duration_ms = 10.0
    config.hfo.min_cycles = 2

    result = detect_hfos(raw, config=config)

    assert isinstance(result, HFOResult)
    # Should detect at least one ripple event on Ch1
    ripple_events = [e for e in result.events if e.hfo_type == "ripple"]
    ch1_ripples = [e for e in ripple_events if e.channel == "Ch1"]
    assert len(ch1_ripples) > 0, (
        f"Expected at least one ripple on Ch1, got {len(ch1_ripples)} events total: "
        f"{len(ripple_events)} ripples"
    )


def test_detect_hfos_no_events():
    """Low-amplitude noise should produce no (or very few) HFO events."""
    sfreq = 2000.0
    duration = 3.0
    n_samples = int(sfreq * duration)
    ch_names = ["Ch1", "Ch2"]
    rng = np.random.default_rng(42)

    # Very low amplitude Gaussian noise -- no oscillatory bursts
    data = rng.normal(0, 1e-7, size=(2, n_samples))

    raw = _make_raw(data, sfreq, ch_names)

    # Use strict thresholds
    config = PipelineConfig()
    config.hfo.threshold_sd = 5.0
    config.hfo.min_peak_amplitude_sd = 5.0

    result = detect_hfos(raw, config=config)

    assert isinstance(result, HFOResult)
    # With pure Gaussian noise and high threshold, should be 0 events
    assert len(result.events) == 0, (
        f"Expected 0 HFO events in pure noise, got {len(result.events)}"
    )


# ---------------------------------------------------------------------------
# compute_hfo_rates tests
# ---------------------------------------------------------------------------

def test_hfo_rates_computation():
    """Given known events, verify rates per minute are correct."""
    ch_names = ["Ch1", "Ch2", "Ch3"]
    duration_sec = 120.0  # 2 minutes

    events = [
        HFOEvent("Ch1", 10.0, 10.05, 50.0, 1e-4, 150.0, "ripple"),
        HFOEvent("Ch1", 30.0, 30.05, 50.0, 1e-4, 150.0, "ripple"),
        HFOEvent("Ch1", 50.0, 50.05, 50.0, 1e-4, 300.0, "fast_ripple"),
        HFOEvent("Ch2", 20.0, 20.05, 50.0, 1e-4, 150.0, "ripple"),
    ]

    rates = compute_hfo_rates(events, ch_names, duration_sec)

    assert len(rates) == 3  # one row per channel
    ch1_row = rates[rates["channel"] == "Ch1"].iloc[0]
    ch2_row = rates[rates["channel"] == "Ch2"].iloc[0]
    ch3_row = rates[rates["channel"] == "Ch3"].iloc[0]

    # Ch1: 2 ripples in 2 minutes = 1.0/min, 1 fast_ripple = 0.5/min
    assert abs(ch1_row["ripple_rate"] - 1.0) < 1e-6
    assert abs(ch1_row["fast_ripple_rate"] - 0.5) < 1e-6
    assert abs(ch1_row["total_rate"] - 1.5) < 1e-6

    # Ch2: 1 ripple in 2 minutes = 0.5/min
    assert abs(ch2_row["ripple_rate"] - 0.5) < 1e-6
    assert abs(ch2_row["fast_ripple_rate"] - 0.0) < 1e-6

    # Ch3: no events
    assert ch3_row["total_rate"] == 0.0


# ---------------------------------------------------------------------------
# compute_hfo_cooccurrence tests
# ---------------------------------------------------------------------------

def test_hfo_cooccurrence():
    """Two channels with simultaneous events should show co-occurrence."""
    # Two events on different channels with midpoints within 50ms of each other
    events = [
        HFOEvent("Ch1", 10.000, 10.050, 50.0, 1e-4, 150.0, "ripple"),
        HFOEvent("Ch2", 10.010, 10.060, 50.0, 1e-4, 150.0, "ripple"),
    ]

    cooc_df = compute_hfo_cooccurrence(events, max_delay_ms=50.0)

    assert len(cooc_df) > 0, "Expected at least one co-occurrence pair"
    row = cooc_df.iloc[0]
    pair = {row["channel_a"], row["channel_b"]}
    assert pair == {"Ch1", "Ch2"}
    assert row["co_occurrence_count"] >= 1


# ---------------------------------------------------------------------------
# compute_soz_enrichment tests
# ---------------------------------------------------------------------------

def test_soz_enrichment():
    """SOZ channels with higher HFO rates should show significant enrichment."""
    # Build a rates DataFrame where SOZ channels have much higher rates
    rows = []
    rng = np.random.default_rng(42)
    for i in range(10):
        is_soz = i < 5
        rate = rng.uniform(8, 12) if is_soz else rng.uniform(0, 2)
        rows.append({
            "channel": f"Ch{i}",
            "roi": "SOZ" if is_soz else "other",
            "ripple_rate": rate * 0.7,
            "fast_ripple_rate": rate * 0.3,
            "total_rate": rate,
        })
    rates_df = pd.DataFrame(rows)
    soz_channels = [f"Ch{i}" for i in range(5)]

    enrichment = compute_soz_enrichment(rates_df, soz_channels)

    assert enrichment["soz_mean_rate"] > enrichment["non_soz_mean_rate"]
    assert enrichment["n_soz"] == 5
    assert enrichment["n_non_soz"] == 5
    assert enrichment["p_value"] < 0.05, (
        f"Expected significant enrichment, got p={enrichment['p_value']}"
    )
    assert enrichment["enriched"] is True
