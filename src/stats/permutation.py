"""Permutation tests for SEEG network comparisons.

Answers: "Is thalamic connectivity significantly higher during seizure onset?"

Includes FDR correction (Benjamini-Hochberg) and Cohen's d effect sizes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PermutationResult:
    observed_stat: float
    null_distribution: np.ndarray
    p_value: float
    n_permutations: int
    significant: bool  # at alpha=0.05
    effect_size: float | None = None  # Cohen's d
    fdr_significant: bool | None = None  # significant after FDR correction
    p_value_corrected: float | None = None  # BH-corrected p-value


def cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
    """Compute Cohen's d effect size (pooled standard deviation version).

    Parameters
    ----------
    group1, group2 : np.ndarray
        Two groups of observations.

    Returns
    -------
    float
        Cohen's d effect size. Positive when group1 mean > group2 mean.
    """
    n1, n2 = len(group1), len(group2)
    mean_diff = np.mean(group1) - np.mean(group2)

    # Pooled standard deviation (Hedges-style denominator)
    var1 = np.var(group1, ddof=1) if n1 > 1 else 0.0
    var2 = np.var(group2, ddof=1) if n2 > 1 else 0.0
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))

    if pooled_std == 0.0:
        return 0.0

    return float(mean_diff / pooled_std)


def apply_fdr_correction(
    p_values: list[float],
    alpha: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply Benjamini-Hochberg FDR correction to a list of p-values.

    Parameters
    ----------
    p_values : list[float]
        Raw p-values from multiple tests.
    alpha : float
        Family-wise error rate threshold (default 0.05).

    Returns
    -------
    rejected : np.ndarray of bool
        Whether each hypothesis is rejected after FDR correction.
    corrected_p_values : np.ndarray of float
        BH-adjusted p-values (capped at 1.0).
    """
    p_arr = np.asarray(p_values, dtype=float)
    m = len(p_arr)

    if m == 0:
        return np.array([], dtype=bool), np.array([], dtype=float)

    # Benjamini-Hochberg procedure: sort, adjust, unsort
    sorted_idx = np.argsort(p_arr)
    sorted_p = p_arr[sorted_idx]

    # BH adjusted p-values: p_adj[i] = min(p[i] * m / rank, 1.0)
    # Then enforce monotonicity from the bottom up
    ranks = np.arange(1, m + 1)
    adjusted = sorted_p * m / ranks
    # Enforce monotonicity: working backwards, each adjusted p must be
    # <= the one after it
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)

    # Unsort back to original order
    corrected_p_values = np.empty(m)
    corrected_p_values[sorted_idx] = adjusted

    rejected = corrected_p_values < alpha

    return rejected, corrected_p_values


def apply_fdr_to_results(
    results: list[PermutationResult],
    alpha: float = 0.05,
) -> list[PermutationResult]:
    """Apply FDR correction across a list of permutation results.

    Extracts p-values, applies Benjamini-Hochberg correction, and updates
    each result's ``fdr_significant`` and ``p_value_corrected`` fields.

    Parameters
    ----------
    results : list[PermutationResult]
        Permutation test results (e.g., from multiple ROI/metric comparisons).
    alpha : float
        Family-wise error rate threshold (default 0.05).

    Returns
    -------
    list[PermutationResult]
        Same result objects, updated in-place with FDR fields.
    """
    if not results:
        return results

    p_values = [r.p_value for r in results]
    rejected, corrected = apply_fdr_correction(p_values, alpha=alpha)

    for i, r in enumerate(results):
        r.fdr_significant = bool(rejected[i])
        r.p_value_corrected = float(corrected[i])

    return results


def permutation_test_paired(
    condition_a: np.ndarray,
    condition_b: np.ndarray,
    n_permutations: int = 5000,
    stat_func: str = "mean_diff",
    seed: int = 42,
) -> PermutationResult:
    """Paired permutation test (e.g., onset vs baseline connectivity).

    Parameters
    ----------
    condition_a, condition_b : np.ndarray
        Paired observations (same length). E.g., connectivity at onset vs baseline.
    n_permutations : int
        Number of permutations.
    stat_func : str
        'mean_diff' or 'median_diff'.

    Returns
    -------
    PermutationResult
    """
    rng = np.random.default_rng(seed)
    diffs = condition_a - condition_b
    n = len(diffs)

    if stat_func == "mean_diff":
        observed = np.mean(diffs)
    else:
        observed = np.median(diffs)

    null_dist = np.zeros(n_permutations)
    for i in range(n_permutations):
        signs = rng.choice([-1, 1], size=n)
        perm_diffs = diffs * signs
        if stat_func == "mean_diff":
            null_dist[i] = np.mean(perm_diffs)
        else:
            null_dist[i] = np.median(perm_diffs)

    p_value = np.mean(np.abs(null_dist) >= np.abs(observed))

    # Compute Cohen's d between the two paired conditions
    d = cohens_d(condition_a, condition_b)

    return PermutationResult(
        observed_stat=float(observed),
        null_distribution=null_dist,
        p_value=float(p_value),
        n_permutations=n_permutations,
        significant=p_value < 0.05,
        effect_size=d,
    )


def permutation_test_stages(
    metrics_df: pd.DataFrame,
    roi: str,
    metric: str,
    stage_a: str,
    stage_b: str,
    n_permutations: int = 5000,
    seizure_onset: float | None = None,
    seizure_end: float | None = None,
) -> PermutationResult:
    """Test whether a network metric differs between two seizure stages.

    Uses actual seizure-relative timing for stage assignment when
    seizure_onset and seizure_end are provided.

    Stage boundaries (relative to seizure duration):
      - pre-onset: t < seizure_onset
      - onset: 0-20% of seizure duration
      - propagation: 20-80% of seizure duration
      - termination: 80-100% of seizure duration

    Parameters
    ----------
    metrics_df : pd.DataFrame
        Dynamic metrics table (from compute_dynamic_metrics).
    roi : str
        ROI to test (e.g., 'ANT').
    metric : str
        Metric name (e.g., 'node_strength').
    stage_a, stage_b : str
        Stage labels to compare.
    seizure_onset : float, optional
        Seizure onset time in seconds. If provided, uses seizure-relative staging.
    seizure_end : float, optional
        Seizure end time in seconds.

    Returns
    -------
    PermutationResult
    """
    df = metrics_df[
        (metrics_df["roi"] == roi) & (metrics_df["metric"] == metric)
    ].copy()

    times = sorted(df["time"].unique())
    if not times:
        return PermutationResult(0.0, np.array([]), 1.0, 0, False)

    # Assign stages based on seizure-relative timing
    if seizure_onset is not None and seizure_end is not None:
        sz_duration = seizure_end - seizure_onset
        stage_map = {}
        for t in times:
            if t < seizure_onset:
                stage_map[t] = "pre-onset"
            else:
                rel = (t - seizure_onset) / sz_duration
                if rel < 0.2:
                    stage_map[t] = "onset"
                elif rel < 0.8:
                    stage_map[t] = "propagation"
                else:
                    stage_map[t] = "termination"
    else:
        # Fallback: use time quartiles
        n_times = len(times)
        stage_size = max(1, n_times // 4)
        stage_map = {}
        labels = ["pre-onset", "onset", "propagation", "termination"]
        for i, label in enumerate(labels):
            start = i * stage_size
            end = min((i + 1) * stage_size, n_times)
            for t in times[start:end]:
                stage_map[t] = label

    df["stage"] = df["time"].map(stage_map)

    values_a = df[df["stage"] == stage_a]["value"].values
    values_b = df[df["stage"] == stage_b]["value"].values

    if len(values_a) == 0 or len(values_b) == 0:
        return PermutationResult(0.0, np.array([]), 1.0, 0, False)

    # Unpaired permutation test
    rng = np.random.default_rng(42)
    observed = np.mean(values_b) - np.mean(values_a)
    combined = np.concatenate([values_a, values_b])
    n_a = len(values_a)

    null_dist = np.zeros(n_permutations)
    for i in range(n_permutations):
        perm = rng.permutation(combined)
        null_dist[i] = np.mean(perm[n_a:]) - np.mean(perm[:n_a])

    p_value = np.mean(np.abs(null_dist) >= np.abs(observed))

    # Compute Cohen's d between the two stage groups
    d = cohens_d(values_b, values_a)

    return PermutationResult(
        observed_stat=float(observed),
        null_distribution=null_dist,
        p_value=float(p_value),
        n_permutations=n_permutations,
        significant=p_value < 0.05,
        effect_size=d,
    )
