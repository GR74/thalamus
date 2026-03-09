"""Tests for per-seizure reproducibility analysis in stats/per_seizure.py."""

import numpy as np
import pandas as pd

from src.stats.per_seizure import (
    ReproducibilityResult,
    SeizureResult,
    _compute_icc,
    compute_reproducibility,
)


def _make_seizure_result(
    seizure_idx: int = 0,
    onset_time: float = 60.0,
    end_time: float = 90.0,
    onsets_df: pd.DataFrame | None = None,
    recruitment_sequence: list[str] | None = None,
    thalamic_onset_latencies: dict[str, float] | None = None,
    mean_connectivity: dict[str, float] | None = None,
    hub_nuclei: list[str] | None = None,
) -> SeizureResult:
    """Helper to construct a SeizureResult with sensible defaults."""
    if onsets_df is None:
        onsets_df = pd.DataFrame(
            columns=["channel", "onset_time", "onset_confidence", "snr",
                      "peak_gamma", "sustained"]
        )
    return SeizureResult(
        seizure_idx=seizure_idx,
        onset_time=onset_time,
        end_time=end_time,
        onsets_df=onsets_df,
        recruitment_sequence=recruitment_sequence or [],
        thalamic_onset_latencies=thalamic_onset_latencies or {},
        mean_connectivity=mean_connectivity or {},
        hub_nuclei=hub_nuclei or [],
    )


# ---------------------------------------------------------------------------
# _compute_icc tests
# ---------------------------------------------------------------------------

def test_icc_identical():
    """All measurements identical across raters.

    If every subject has exactly the same value across all measurements,
    then there is zero between-subject variance.  ICC should be very
    low (near 0 or negative) since BMS ~ WMS.
    """
    # 4 subjects, 3 measurements each, all identical values per subject
    values = np.array([
        [5.0, 5.0, 5.0],
        [5.0, 5.0, 5.0],
        [5.0, 5.0, 5.0],
        [5.0, 5.0, 5.0],
    ])
    icc = _compute_icc(values)
    # With zero variance everywhere, BMS = WMS = 0, result is NaN
    # (denom is ~0) which is the expected edge case
    assert np.isnan(icc) or abs(icc) < 0.01, (
        f"Expected ICC near 0 or NaN for identical measurements, got {icc}"
    )


def test_icc_perfect_agreement():
    """Structured data with clear between-subject variance should give high ICC.

    Subjects differ from each other but each subject's measurements are
    consistent across occasions -- this should yield ICC close to 1.
    """
    # 5 subjects, 3 measurements each.  Large between-subject differences,
    # tiny within-subject noise.
    rng = np.random.default_rng(42)
    subject_means = np.array([1.0, 5.0, 10.0, 15.0, 20.0])
    noise = rng.normal(0, 0.01, size=(5, 3))
    values = subject_means[:, np.newaxis] + noise

    icc = _compute_icc(values)
    assert icc > 0.95, f"Expected ICC > 0.95 for consistent data, got {icc}"


# ---------------------------------------------------------------------------
# compute_reproducibility tests
# ---------------------------------------------------------------------------

def test_reproducibility_single_seizure():
    """Single seizure should return NaN for cross-seizure metrics."""
    sr = _make_seizure_result(
        seizure_idx=0,
        onset_time=60.0,
        end_time=90.0,
        thalamic_onset_latencies={"ANT": 2.0, "MD": 4.0},
        hub_nuclei=["ANT"],
    )

    result = compute_reproducibility([sr])

    assert isinstance(result, ReproducibilityResult)
    assert result.n_seizures == 1
    # With only 1 seizure, recruitment correlation is NaN
    assert np.isnan(result.recruitment_order_correlation)
    assert np.isnan(result.recruitment_order_p)
    # Thalamic latency ICC should be NaN (needs >= 2 seizures)
    for nucleus, icc_val in result.thalamic_latency_icc.items():
        assert np.isnan(icc_val), (
            f"Expected NaN for single-seizure ICC, got {icc_val} for {nucleus}"
        )


def test_reproducibility_empty():
    """Empty seizure list should return n_seizures=0."""
    result = compute_reproducibility([])

    assert isinstance(result, ReproducibilityResult)
    assert result.n_seizures == 0
    assert len(result.seizure_results) == 0
    assert result.onset_consistency.empty
    assert np.isnan(result.recruitment_order_correlation)
    assert result.summary.get("error") == "no seizures provided"
