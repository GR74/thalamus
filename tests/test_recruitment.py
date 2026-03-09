"""Tests for the spectral recruitment module."""

import numpy as np
import pandas as pd

from src.spectral.recruitment import (
    compute_recruitment_map,
    compute_propagation_velocity,
    compute_interictal_gamma_burden,
    RecruitmentResult,
)


def test_recruitment_map_basic():
    """Create fake onsets with known times, verify sorted order and earliest channels."""
    onsets_df = pd.DataFrame({
        "channel": [
            "LH1-LH2", "LH2-LH3",       # cortical (hippocampus)
            "ANT1-ANT2", "ANT2-ANT3",     # thalamic (ANT)
            "OF1-OF2",                      # cortical (orbitofrontal)
        ],
        "onset_time": [10.0, 10.5, 11.0, 11.5, 12.0],
        "sustained": [True, True, True, True, True],
        "snr": [3.0, 3.0, 3.0, 3.0, 3.0],
        "baseline_mean": [0.0, 0.0, 0.0, 0.0, 0.0],
        "baseline_std": [1.0, 1.0, 1.0, 1.0, 1.0],
        "peak_gamma": [5.0, 5.0, 5.0, 5.0, 5.0],
    })

    roi_mapping = {
        "left_hippocampus": ["LH1-LH2", "LH2-LH3"],
        "ANT": ["ANT1-ANT2", "ANT2-ANT3"],
        "orbitofrontal": ["OF1-OF2"],
    }

    contacts_df = pd.DataFrame({
        "contact": ["LH1", "LH2", "LH3", "ANT1", "ANT2", "ANT3", "OF1", "OF2"],
        "electrode": ["LH", "LH", "LH", "ANT", "ANT", "ANT", "OF", "OF"],
        "x": [10.0, 11.0, 12.0, 20.0, 21.0, 22.0, 30.0, 31.0],
        "y": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "z": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "tissue_type": [
            "cortex", "cortex", "cortex",
            "thalamus", "thalamus", "thalamus",
            "cortex", "cortex",
        ],
        "thalamic_nucleus": [
            None, None, None,
            "ANT", "ANT", "ANT",
            None, None,
        ],
        "region": [
            "hippocampus", "hippocampus", "hippocampus",
            "ANT", "ANT", "ANT",
            "orbitofrontal", "orbitofrontal",
        ],
        "shaft_id": ["LH", "LH", "LH", "ANT", "ANT", "ANT", "OF", "OF"],
    })

    seizure_onset = 10.0

    result = compute_recruitment_map(onsets_df, roi_mapping, contacts_df, seizure_onset)

    assert isinstance(result, RecruitmentResult)

    # onset_order should be sorted by onset_time
    times = result.onset_order["onset_time"].tolist()
    assert times == sorted(times)

    # Ranks should be 1..N
    ranks = result.onset_order["rank"].tolist()
    assert ranks == list(range(1, len(ranks) + 1))

    # Earliest cortical should be LH1-LH2 (onset 10.0)
    assert result.earliest_cortical == "LH1-LH2"

    # Earliest thalamic should be ANT1-ANT2 (onset 11.0)
    assert result.earliest_thalamic == "ANT1-ANT2"

    # SOZ median onset should be median of hippocampus channels: median(10.0, 10.5) = 10.25
    assert result.soz_median_onset == 10.25

    # Thalamic onset by nucleus should include ANT
    assert "ANT" in result.thalamic_onset_by_nucleus
    assert result.thalamic_onset_by_nucleus["ANT"] == 11.25  # median(11.0, 11.5)

    # Cortical onset by region should include left_hippocampus and orbitofrontal
    assert "left_hippocampus" in result.cortical_onset_by_region
    assert "orbitofrontal" in result.cortical_onset_by_region

    # Recruitment sequence: hippocampus first, then ANT, then orbitofrontal
    assert result.recruitment_sequence == ["left_hippocampus", "ANT", "orbitofrontal"]


def test_recruitment_no_sustained():
    """All channels have sustained=False; recruitment should be empty."""
    onsets_df = pd.DataFrame({
        "channel": ["LH1-LH2", "ANT1-ANT2", "OF1-OF2"],
        "onset_time": [10.0, 11.0, 12.0],
        "sustained": [False, False, False],
        "snr": [1.0, 1.0, 1.0],
        "baseline_mean": [0.0, 0.0, 0.0],
        "baseline_std": [1.0, 1.0, 1.0],
        "peak_gamma": [2.0, 2.0, 2.0],
    })

    roi_mapping = {
        "left_hippocampus": ["LH1-LH2"],
        "ANT": ["ANT1-ANT2"],
        "orbitofrontal": ["OF1-OF2"],
    }

    contacts_df = pd.DataFrame({
        "contact": ["LH1", "ANT1", "OF1"],
        "electrode": ["LH", "ANT", "OF"],
        "x": [10.0, 20.0, 30.0],
        "y": [0.0, 0.0, 0.0],
        "z": [0.0, 0.0, 0.0],
        "tissue_type": ["cortex", "thalamus", "cortex"],
        "thalamic_nucleus": [None, "ANT", None],
        "region": ["hippocampus", "ANT", "orbitofrontal"],
        "shaft_id": ["LH", "ANT", "OF"],
    })

    seizure_onset = 10.0

    result = compute_recruitment_map(onsets_df, roi_mapping, contacts_df, seizure_onset)

    assert isinstance(result, RecruitmentResult)
    assert len(result.onset_order) == 0
    assert result.earliest_cortical is None
    assert result.earliest_thalamic is None
    assert result.thalamic_onset_by_nucleus == {}
    assert result.cortical_onset_by_region == {}
    assert result.recruitment_sequence == []
    # With no SOZ onsets, soz_median_onset falls back to seizure_onset
    assert result.soz_median_onset == seizure_onset


def test_propagation_velocity():
    """Create a RecruitmentResult with known positions and verify velocity calculations."""
    # Two channels: ch_a at (0,0,0), ch_b at (30,40,0) -> distance = 50 mm
    # onset_time: ch_a at 10.0, ch_b at 12.0 -> time_diff = 2.0s
    # velocity = 50 / 2 = 25 mm/s
    onset_order = pd.DataFrame({
        "channel": ["CH1-CH2", "CH3-CH4"],
        "roi": ["region_a", "region_b"],
        "tissue_type": ["cortex", "cortex"],
        "onset_time": [10.0, 12.0],
        "rank": [1, 2],
        "latency_rel_soz": [0.0, 2.0],
    })

    contacts_df = pd.DataFrame({
        "contact": ["CH1", "CH2", "CH3", "CH4"],
        "electrode": ["CH", "CH", "CH", "CH"],
        "x": [0.0, 1.0, 30.0, 31.0],
        "y": [0.0, 0.0, 40.0, 40.0],
        "z": [0.0, 0.0, 0.0, 0.0],
        "tissue_type": ["cortex", "cortex", "cortex", "cortex"],
        "thalamic_nucleus": [None, None, None, None],
        "region": ["a", "a", "b", "b"],
        "shaft_id": ["CH", "CH", "CH", "CH"],
    })

    recruitment = RecruitmentResult(
        onset_order=onset_order,
        earliest_cortical="CH1-CH2",
        earliest_thalamic=None,
        soz_median_onset=10.0,
        thalamic_onset_by_nucleus={},
        cortical_onset_by_region={"region_a": 10.0, "region_b": 12.0},
        recruitment_sequence=["region_a", "region_b"],
    )

    velocity_df = compute_propagation_velocity(recruitment, contacts_df)

    assert len(velocity_df) == 1
    assert velocity_df.iloc[0]["ch_from"] == "CH1-CH2"
    assert velocity_df.iloc[0]["ch_to"] == "CH3-CH4"

    # Distance: sqrt(30^2 + 40^2) = 50.0
    assert np.isclose(velocity_df.iloc[0]["distance_mm"], 50.0, atol=0.01)

    # Time difference: 12.0 - 10.0 = 2.0
    assert np.isclose(velocity_df.iloc[0]["time_diff_s"], 2.0, atol=0.01)

    # Velocity: 50.0 / 2.0 = 25.0
    assert np.isclose(velocity_df.iloc[0]["velocity_mm_per_s"], 25.0, atol=0.01)


def test_propagation_velocity_empty():
    """With fewer than 2 channels, velocity_df should be empty."""
    onset_order = pd.DataFrame({
        "channel": ["CH1-CH2"],
        "roi": ["region_a"],
        "tissue_type": ["cortex"],
        "onset_time": [10.0],
        "rank": [1],
        "latency_rel_soz": [0.0],
    })

    contacts_df = pd.DataFrame({
        "contact": ["CH1"],
        "electrode": ["CH"],
        "x": [0.0],
        "y": [0.0],
        "z": [0.0],
        "tissue_type": ["cortex"],
        "thalamic_nucleus": [None],
        "region": ["a"],
        "shaft_id": ["CH"],
    })

    recruitment = RecruitmentResult(
        onset_order=onset_order,
        earliest_cortical="CH1-CH2",
        earliest_thalamic=None,
        soz_median_onset=10.0,
        thalamic_onset_by_nucleus={},
        cortical_onset_by_region={"region_a": 10.0},
        recruitment_sequence=["region_a"],
    )

    velocity_df = compute_propagation_velocity(recruitment, contacts_df)

    assert len(velocity_df) == 0
    assert "velocity_mm_per_s" in velocity_df.columns


def test_interictal_gamma_burden():
    """Create synthetic gamma power, exclude seizure windows, verify burden stats."""
    rng = np.random.default_rng(42)
    n_channels = 3
    n_times = 10000
    sfreq = 100.0  # 100 Hz -> 100 seconds total
    times = np.arange(n_times) / sfreq

    # Gamma power: baseline noise with some channels having higher activity
    gamma_power = rng.normal(1.0, 0.5, (n_channels, n_times))
    gamma_power = np.abs(gamma_power)  # ensure positive

    # Add bursts (high gamma) in interictal period for channel 0
    # Seizure window is 40-60s, so place bursts outside that range
    burst_start = int(10.0 * sfreq)  # 10s
    burst_end = int(10.5 * sfreq)    # 10.5s (500ms burst, > 100ms threshold)
    gamma_power[0, burst_start:burst_end] = 20.0  # very high burst

    ch_names = ["LH1-LH2", "ANT1-ANT2", "OF1-OF2"]

    seizure_windows = [(40.0, 60.0)]  # one seizure from 40-60s

    roi_mapping = {
        "left_hippocampus": ["LH1-LH2"],
        "ANT": ["ANT1-ANT2"],
        "orbitofrontal": ["OF1-OF2"],
    }

    burden_df = compute_interictal_gamma_burden(
        gamma_power, times, ch_names, seizure_windows, roi_mapping
    )

    assert len(burden_df) == n_channels
    assert "channel" in burden_df.columns
    assert "roi" in burden_df.columns
    assert "mean_gamma" in burden_df.columns
    assert "max_gamma" in burden_df.columns
    assert "burst_count" in burden_df.columns
    assert "burst_rate" in burden_df.columns

    # Channel 0 should have higher mean_gamma due to the burst
    ch0_row = burden_df[burden_df["channel"] == "LH1-LH2"].iloc[0]
    ch1_row = burden_df[burden_df["channel"] == "ANT1-ANT2"].iloc[0]
    assert ch0_row["mean_gamma"] > ch1_row["mean_gamma"]

    # Channel 0 should have at least 1 burst detected
    assert ch0_row["burst_count"] >= 1
    assert ch0_row["burst_rate"] > 0

    # ROI assignment should be correct
    assert ch0_row["roi"] == "left_hippocampus"
    assert ch1_row["roi"] == "ANT"

    # Tissue type: ANT should be thalamus, hippocampus should be cortex
    assert ch1_row["tissue_type"] == "thalamus"
    assert ch0_row["tissue_type"] == "cortex"


def test_interictal_gamma_burden_all_seizure():
    """When the entire recording is within a seizure window, interictal power should be zero."""
    n_channels = 2
    n_times = 1000
    sfreq = 100.0
    times = np.arange(n_times) / sfreq  # 0-10 seconds

    gamma_power = np.ones((n_channels, n_times)) * 5.0
    ch_names = ["LH1-LH2", "OF1-OF2"]

    # Seizure covers the entire recording (with 10s buffer, covers 0-10s range)
    seizure_windows = [(0.0, 10.0)]

    roi_mapping = {
        "left_hippocampus": ["LH1-LH2"],
        "orbitofrontal": ["OF1-OF2"],
    }

    burden_df = compute_interictal_gamma_burden(
        gamma_power, times, ch_names, seizure_windows, roi_mapping
    )

    assert len(burden_df) == n_channels

    # With default 10s buffer, seizure window expands to (-10, 20), covering all times
    # All channels should have zero mean_gamma and zero bursts
    for _, row in burden_df.iterrows():
        assert row["mean_gamma"] == 0.0
        assert row["burst_count"] == 0
        assert row["burst_rate"] == 0.0
