"""Tests for FDR correction and Cohen's d effect size in permutation.py."""

import numpy as np

from src.stats.permutation import (
    PermutationResult,
    apply_fdr_correction,
    apply_fdr_to_results,
    cohens_d,
)


# ---------------------------------------------------------------------------
# Cohen's d tests
# ---------------------------------------------------------------------------

def test_cohens_d_separated_groups():
    """Two well-separated groups should yield a large effect size (d > 1.0)."""
    rng = np.random.default_rng(42)
    group1 = rng.normal(10.0, 1.0, size=50)
    group2 = rng.normal(0.0, 1.0, size=50)
    d = cohens_d(group1, group2)
    assert d > 1.0, f"Expected d > 1.0 for separated groups, got {d}"


def test_cohens_d_identical_groups():
    """Identical groups should yield d = 0.0."""
    data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    d = cohens_d(data, data.copy())
    assert d == 0.0, f"Expected d == 0.0 for identical groups, got {d}"


def test_cohens_d_small_effect():
    """Overlapping groups should yield a small effect size (0 < d < 0.5)."""
    rng = np.random.default_rng(42)
    group1 = rng.normal(0.2, 1.0, size=100)
    group2 = rng.normal(0.0, 1.0, size=100)
    d = cohens_d(group1, group2)
    assert 0.0 < abs(d) < 0.5, (
        f"Expected 0 < |d| < 0.5 for overlapping groups, got {d}"
    )


# ---------------------------------------------------------------------------
# FDR correction tests
# ---------------------------------------------------------------------------

def test_fdr_correction_all_significant():
    """All very small p-values should remain significant after FDR."""
    p_values = [0.001, 0.002, 0.003, 0.005, 0.008]
    rejected, corrected = apply_fdr_correction(p_values, alpha=0.05)

    assert len(rejected) == len(p_values)
    assert len(corrected) == len(p_values)
    assert all(rejected), (
        f"Expected all rejected for small p-values, got {rejected}"
    )
    # Corrected p-values should still be below alpha
    assert all(p < 0.05 for p in corrected), (
        f"Corrected p-values should be < 0.05, got {corrected}"
    )


def test_fdr_correction_mixed():
    """Mix of significant and non-significant p-values.

    FDR should reject fewer (or equal) hypotheses than uncorrected alpha.
    """
    p_values = [0.001, 0.01, 0.04, 0.06, 0.20, 0.50, 0.80]
    rejected_fdr, corrected = apply_fdr_correction(p_values, alpha=0.05)

    # Uncorrected: 3 out of 7 significant (0.001, 0.01, 0.04)
    n_uncorrected_sig = sum(p < 0.05 for p in p_values)
    n_fdr_sig = sum(rejected_fdr)

    assert n_fdr_sig <= n_uncorrected_sig, (
        f"FDR should reject <= uncorrected ({n_fdr_sig} vs {n_uncorrected_sig})"
    )
    # The most significant p-value (0.001) should still be rejected
    assert rejected_fdr[0], "Most significant p-value should survive FDR"
    # Corrected p-values should be monotonically bounded by 1.0
    assert all(0.0 <= p <= 1.0 for p in corrected)


def test_fdr_correction_empty():
    """Empty p-value list should return empty arrays."""
    rejected, corrected = apply_fdr_correction([])

    assert len(rejected) == 0
    assert len(corrected) == 0
    assert rejected.dtype == bool
    assert corrected.dtype == float


# ---------------------------------------------------------------------------
# apply_fdr_to_results tests
# ---------------------------------------------------------------------------

def test_apply_fdr_to_results():
    """Apply FDR to a list of PermutationResult objects, verify fields set."""
    results = [
        PermutationResult(
            observed_stat=3.0,
            null_distribution=np.zeros(100),
            p_value=0.001,
            n_permutations=100,
            significant=True,
        ),
        PermutationResult(
            observed_stat=1.5,
            null_distribution=np.zeros(100),
            p_value=0.04,
            n_permutations=100,
            significant=True,
        ),
        PermutationResult(
            observed_stat=0.1,
            null_distribution=np.zeros(100),
            p_value=0.50,
            n_permutations=100,
            significant=False,
        ),
    ]

    updated = apply_fdr_to_results(results, alpha=0.05)

    assert len(updated) == 3
    # All results should now have fdr_significant and p_value_corrected set
    for r in updated:
        assert r.fdr_significant is not None
        assert r.p_value_corrected is not None
        assert 0.0 <= r.p_value_corrected <= 1.0

    # The first result (p=0.001) should still be FDR-significant
    assert updated[0].fdr_significant is True
    # The last result (p=0.50) should not be FDR-significant
    assert updated[2].fdr_significant is False
