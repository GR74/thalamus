"""Bootstrap confidence intervals for SEEG metrics.

Provides uncertainty estimates for connectivity, centrality, and onset latencies.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BootstrapCI:
    estimate: float
    ci_low: float
    ci_high: float
    confidence_level: float
    n_bootstrap: int
    bootstrap_distribution: np.ndarray


def bootstrap_ci(
    data: np.ndarray,
    stat_func: callable = np.mean,
    n_bootstrap: int = 5000,
    confidence: float = 0.95,
    seed: int = 42,
) -> BootstrapCI:
    """Compute bootstrap confidence interval for a statistic.

    Parameters
    ----------
    data : np.ndarray
        Observations.
    stat_func : callable
        Function to compute the statistic (e.g., np.mean, np.median).
    n_bootstrap : int
        Number of bootstrap resamples.
    confidence : float
        Confidence level (e.g., 0.95 for 95% CI).

    Returns
    -------
    BootstrapCI
    """
    rng = np.random.default_rng(seed)
    n = len(data)
    estimate = float(stat_func(data))

    boot_stats = np.zeros(n_bootstrap)
    for i in range(n_bootstrap):
        resample = rng.choice(data, size=n, replace=True)
        boot_stats[i] = stat_func(resample)

    alpha = 1 - confidence
    ci_low = float(np.percentile(boot_stats, 100 * alpha / 2))
    ci_high = float(np.percentile(boot_stats, 100 * (1 - alpha / 2)))

    return BootstrapCI(
        estimate=estimate,
        ci_low=ci_low,
        ci_high=ci_high,
        confidence_level=confidence,
        n_bootstrap=n_bootstrap,
        bootstrap_distribution=boot_stats,
    )


def bootstrap_onset_latency(
    onsets_df: pd.DataFrame,
    roi_mapping: dict[str, list[str]],
    soz_roi: str = "left_hippocampus",
    n_bootstrap: int = 5000,
) -> dict[str, BootstrapCI]:
    """Bootstrap CI for thalamic onset latency relative to SOZ.

    Returns dict: nucleus_name -> BootstrapCI of median latency.
    """
    # SOZ median onset
    soz_chs = roi_mapping.get(soz_roi, [])
    soz_onsets = onsets_df[
        onsets_df["channel"].isin(soz_chs) & onsets_df["sustained"]
    ]["onset_time"].dropna()

    if soz_onsets.empty:
        return {}

    soz_median = np.median(soz_onsets)

    results = {}
    thalamic_nuclei = ["ANT", "PuM", "CM", "MD"]

    for nuc in thalamic_nuclei:
        nuc_chs = roi_mapping.get(nuc, [])
        nuc_onsets = onsets_df[
            onsets_df["channel"].isin(nuc_chs) & onsets_df["sustained"]
        ]["onset_time"].dropna()

        if nuc_onsets.empty:
            continue

        latencies = (nuc_onsets - soz_median).values
        results[nuc] = bootstrap_ci(latencies, np.median, n_bootstrap)

    return results


def bootstrap_metric_by_stage(
    metrics_df: pd.DataFrame,
    roi: str,
    metric: str,
    n_stages: int = 4,
    n_bootstrap: int = 5000,
) -> list[BootstrapCI]:
    """Bootstrap CI for a network metric at each seizure stage.

    Returns list of BootstrapCI, one per stage.
    """
    df = metrics_df[
        (metrics_df["roi"] == roi) & (metrics_df["metric"] == metric)
    ].copy()

    times = sorted(df["time"].unique())
    stage_size = max(1, len(times) // n_stages)

    results = []
    for s in range(n_stages):
        start = s * stage_size
        end = min((s + 1) * stage_size, len(times))
        stage_times = times[start:end]
        values = df[df["time"].isin(stage_times)]["value"].values

        if len(values) > 0:
            results.append(bootstrap_ci(values, np.mean, n_bootstrap))
        else:
            results.append(BootstrapCI(0, 0, 0, 0.95, 0, np.array([])))

    return results
