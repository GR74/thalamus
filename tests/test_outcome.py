"""Tests for outcome prediction from thalamic network features."""

import numpy as np
import pandas as pd

from src.stats.outcome import (
    ThalamicFeatures,
    OutcomeModelResult,
    build_outcome_model,
    compute_spatial_thalamic_gradient,
)


def test_build_outcome_model_basic():
    """Build outcome model from 5 patients with mixed Engel classes."""
    features_list = []
    for i in range(5):
        features_list.append(ThalamicFeatures(
            patient_id=f"P{i:02d}",
            features={
                "mean_thal_onset_latency": float(i * 0.5),
                "earliest_thal_onset_latency": float(i * 0.3),
                "mean_thal_strength_onset": float(0.1 + i * 0.05),
            },
            engel_class="I" if i < 3 else "III",
            ilae_class="",
        ))

    result = build_outcome_model(features_list)

    assert isinstance(result, OutcomeModelResult)
    assert result.feature_matrix.shape == (5, 3)
    assert len(result.outcome_vector) == 5
    assert len(result.feature_importance) > 0
    assert "feature" in result.feature_importance.columns
    assert "importance" in result.feature_importance.columns
    assert "p_value" in result.feature_importance.columns
    # AUC-ROC should be computed (small n, no CV, but fit on all data)
    assert result.auc_roc is not None or result.coefficients is not None


def test_build_outcome_model_empty():
    """Empty features list returns empty result."""
    result = build_outcome_model([])

    assert isinstance(result, OutcomeModelResult)
    assert result.feature_matrix.empty
    assert len(result.outcome_vector) == 0
    assert result.coefficients is None
    assert result.odds_ratios is None
    assert result.auc_roc is None
    assert len(result.feature_importance) == 0
    assert list(result.feature_importance.columns) == [
        "feature", "importance", "p_value",
    ]


def test_spatial_gradient_shape():
    """Spatial gradient returns DataFrames with correct columns for thalamic contacts."""
    contacts_df = pd.DataFrame({
        "contact": ["ANT1", "ANT2", "ANT3", "LH1", "LH2"],
        "electrode": ["ANT", "ANT", "ANT", "LH", "LH"],
        "x": [10.0, 11.0, 12.0, 30.0, 31.0],
        "y": [20.0, 21.0, 22.0, 40.0, 41.0],
        "z": [30.0, 31.0, 32.0, 50.0, 51.0],
        "tissue_type": ["thalamus", "thalamus", "thalamus", "cortex", "cortex"],
        "thalamic_nucleus": ["ANT", "ANT", "ANT", "", ""],
        "region": ["ANT", "ANT", "ANT", "hippocampus", "hippocampus"],
        "shaft_id": ["ANT", "ANT", "ANT", "LH", "LH"],
    })

    onsets_df = pd.DataFrame({
        "channel": ["ANT1-ANT2", "ANT2-ANT3", "LH1-LH2"],
        "onset_time": [10.5, 11.0, 10.0],
        "sustained": [True, True, True],
        "snr": [3.0, 2.5, 4.0],
        "baseline_mean": [0.0, 0.0, 0.0],
        "baseline_std": [1.0, 1.0, 1.0],
        "peak_gamma": [5.0, 4.0, 6.0],
    })

    n_channels = 3
    n_times = 100
    rng = np.random.default_rng(42)
    gamma_power = rng.random((n_channels, n_times))
    times = np.linspace(0, 30, n_times)
    ch_names = ["ANT1-ANT2", "ANT2-ANT3", "LH1-LH2"]

    contact_df, summary_df = compute_spatial_thalamic_gradient(
        contacts_df, onsets_df, gamma_power, times, ch_names,
    )

    # contact_df should have rows for the 3 thalamic contacts
    assert len(contact_df) == 3
    expected_contact_cols = {
        "contact", "nucleus", "x", "y", "z",
        "onset_latency", "peak_gamma", "distance_to_centroid", "shaft_position",
    }
    assert set(contact_df.columns) == expected_contact_cols

    # summary_df should have rows per nucleus x metric
    expected_summary_cols = {"nucleus", "metric", "spearman_rho", "p_value"}
    assert set(summary_df.columns) == expected_summary_cols
    # ANT has 3 contacts so correlation is computed; other nuclei have 0 contacts
    ant_rows = summary_df[summary_df["nucleus"] == "ANT"]
    assert len(ant_rows) == 2  # onset_latency and peak_gamma


def test_spatial_gradient_no_thalamic():
    """No thalamic contacts returns empty DataFrames."""
    contacts_df = pd.DataFrame({
        "contact": ["LH1", "LH2"],
        "electrode": ["LH", "LH"],
        "x": [30.0, 31.0],
        "y": [40.0, 41.0],
        "z": [50.0, 51.0],
        "tissue_type": ["cortex", "cortex"],
        "thalamic_nucleus": ["", ""],
        "region": ["hippocampus", "hippocampus"],
        "shaft_id": ["LH", "LH"],
    })

    onsets_df = pd.DataFrame({
        "channel": ["LH1-LH2"],
        "onset_time": [10.0],
        "sustained": [True],
        "snr": [4.0],
        "baseline_mean": [0.0],
        "baseline_std": [1.0],
        "peak_gamma": [6.0],
    })

    gamma_power = np.random.default_rng(42).random((1, 100))
    times = np.linspace(0, 30, 100)
    ch_names = ["LH1-LH2"]

    contact_df, summary_df = compute_spatial_thalamic_gradient(
        contacts_df, onsets_df, gamma_power, times, ch_names,
    )

    assert len(contact_df) == 0
    assert len(summary_df) == 0
    assert "contact" in contact_df.columns
    assert "nucleus" in summary_df.columns
