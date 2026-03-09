"""Lagged gamma cross-correlation between cortical and thalamic channels.

Identifies cortex-to-thalamus recruitment pathways by computing the peak
cross-correlation and optimal lag for each (cortical, thalamic) channel pair.
Positive lag means cortex leads thalamus; negative means thalamus leads.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import correlate

THALAMIC_NUCLEI = {"ANT", "PuM", "CM", "MD"}


@dataclass
class LaggedCorrelationResult:
    correlations: pd.DataFrame       # cortical_ch, thalamic_ch, thalamic_nucleus, max_corr, optimal_lag_ms, lag_direction
    cortical_ranking: pd.DataFrame   # cortical_ch, cortical_region, mean_corr_to_thalamus, mean_lag_ms, rank
    thalamic_summary: pd.DataFrame   # nucleus, best_cortical_ch, best_cortical_region, max_corr, lag_ms


def _classify_channels(
    roi_mapping: dict[str, list[str]],
) -> tuple[dict[str, str], dict[str, str]]:
    """Separate channels into cortical and thalamic with their ROI labels.

    Returns
    -------
    cortical_channels : dict[str, str]
        Channel name -> cortical ROI name.
    thalamic_channels : dict[str, str]
        Channel name -> thalamic nucleus name.
    """
    cortical_channels: dict[str, str] = {}
    thalamic_channels: dict[str, str] = {}

    for roi_name, channels in roi_mapping.items():
        if roi_name in THALAMIC_NUCLEI:
            for ch in channels:
                thalamic_channels[ch] = roi_name
        else:
            for ch in channels:
                cortical_channels[ch] = roi_name

    return cortical_channels, thalamic_channels


def compute_lagged_cross_correlation(
    gamma_power: np.ndarray,
    times: np.ndarray,
    ch_names: list[str],
    roi_mapping: dict[str, list[str]],
    max_lag_ms: float = 500.0,
    sfreq: float = 1000.0,
) -> LaggedCorrelationResult:
    """Compute lagged cross-correlation between cortical and thalamic channels.

    For each (cortical, thalamic) channel pair, computes the normalized
    cross-correlation restricted to lags within [-max_lag_ms, +max_lag_ms]
    and finds the peak.

    Parameters
    ----------
    gamma_power : np.ndarray
        Shape (n_channels, n_times). Gamma band power timecourse per channel.
    times : np.ndarray
        Shape (n_times,). Time axis in seconds.
    ch_names : list[str]
        Channel names corresponding to axis 0 of gamma_power.
    roi_mapping : dict[str, list[str]]
        ROI name -> list of channel names. Thalamic ROIs are named by
        nucleus (e.g., "ANT", "PuM", "CM", "MD").
    max_lag_ms : float
        Maximum lag to consider, in milliseconds. Default 500.0.
    sfreq : float
        Sampling frequency of the gamma_power timecourses. Default 1000.0.

    Returns
    -------
    LaggedCorrelationResult
        Contains pairwise correlations, cortical ranking, and thalamic summary.
    """
    ch_to_idx = {ch: i for i, ch in enumerate(ch_names)}
    cortical_channels, thalamic_channels = _classify_channels(roi_mapping)

    # Filter to channels actually present in ch_names
    cortical_chs = [
        (ch, roi) for ch, roi in cortical_channels.items() if ch in ch_to_idx
    ]
    thalamic_chs = [
        (ch, nucleus) for ch, nucleus in thalamic_channels.items() if ch in ch_to_idx
    ]

    max_lag_samples = int(max_lag_ms / 1000.0 * sfreq)

    # ----- Pairwise correlations -----
    pair_records: list[dict[str, object]] = []

    for cort_ch, cort_roi in cortical_chs:
        cort_idx = ch_to_idx[cort_ch]
        cort_signal = gamma_power[cort_idx].copy()

        # Normalize to zero-mean, unit-variance
        cort_std = np.std(cort_signal)
        if cort_std > 0:
            cort_signal = (cort_signal - np.mean(cort_signal)) / cort_std
        else:
            cort_signal = cort_signal - np.mean(cort_signal)

        for thal_ch, thal_nucleus in thalamic_chs:
            thal_idx = ch_to_idx[thal_ch]
            thal_signal = gamma_power[thal_idx].copy()

            # Normalize to zero-mean, unit-variance
            thal_std = np.std(thal_signal)
            if thal_std > 0:
                thal_signal = (thal_signal - np.mean(thal_signal)) / thal_std
            else:
                thal_signal = thal_signal - np.mean(thal_signal)

            n = len(cort_signal)

            # Full cross-correlation: length 2*N - 1, lag 0 at index N-1
            # correlate(a, b) at lag k computes sum(a[n+k] * b[n])
            # Negative k => a is shifted left => a leads b
            full_corr = correlate(cort_signal, thal_signal, mode="full")

            # Normalize to Pearson-like scale
            full_corr = full_corr / n

            # Restrict to lags within [-max_lag_samples, +max_lag_samples]
            center = n - 1
            lag_start = max(0, center - max_lag_samples)
            lag_end = min(len(full_corr), center + max_lag_samples + 1)
            restricted_corr = full_corr[lag_start:lag_end]

            # Build corresponding lag array (in samples)
            lags = np.arange(lag_start - center, lag_end - center)

            # Find peak absolute correlation
            peak_idx = np.argmax(np.abs(restricted_corr))
            max_corr = float(np.abs(restricted_corr[peak_idx]))
            optimal_lag_raw = int(lags[peak_idx])

            # Convert raw lag to "cortex-leads-by" convention:
            # correlate(cortical, thalamic) peaks at negative k when cortex
            # leads, so we negate to get positive = cortex leads.
            optimal_lag_samples = -optimal_lag_raw
            optimal_lag_ms = optimal_lag_samples / sfreq * 1000.0

            # Positive optimal_lag_ms: cortex leads thalamus
            lag_direction = (
                "cortex_leads" if optimal_lag_samples > 0 else "thalamus_leads"
            )

            pair_records.append({
                "cortical_ch": cort_ch,
                "thalamic_ch": thal_ch,
                "thalamic_nucleus": thal_nucleus,
                "max_corr": max_corr,
                "optimal_lag_ms": optimal_lag_ms,
                "lag_direction": lag_direction,
            })

    correlations_df = pd.DataFrame(pair_records)

    # ----- Cortical ranking -----
    cortical_records: list[dict[str, object]] = []

    if not correlations_df.empty:
        grouped = correlations_df.groupby("cortical_ch", observed=False)
        for cort_ch, group in grouped:
            cort_roi = cortical_channels.get(str(cort_ch), "unknown")
            mean_corr = float(group["max_corr"].mean())
            mean_lag = float(group["optimal_lag_ms"].mean())
            cortical_records.append({
                "cortical_ch": cort_ch,
                "cortical_region": cort_roi,
                "mean_corr_to_thalamus": mean_corr,
                "mean_lag_ms": mean_lag,
                "rank": 0,  # placeholder, assigned below
            })

    cortical_ranking_df = pd.DataFrame(cortical_records)
    if not cortical_ranking_df.empty:
        cortical_ranking_df = cortical_ranking_df.sort_values(
            "mean_corr_to_thalamus", ascending=False
        ).reset_index(drop=True)
        cortical_ranking_df["rank"] = cortical_ranking_df.index + 1

    # ----- Thalamic summary -----
    thalamic_records: list[dict[str, object]] = []

    if not correlations_df.empty:
        for nucleus in sorted(THALAMIC_NUCLEI):
            nucleus_rows = correlations_df[
                correlations_df["thalamic_nucleus"] == nucleus
            ]
            if nucleus_rows.empty:
                continue
            best_idx = nucleus_rows["max_corr"].idxmax()
            best_row = nucleus_rows.loc[best_idx]
            best_cort_ch = str(best_row["cortical_ch"])
            best_cort_region = cortical_channels.get(best_cort_ch, "unknown")
            thalamic_records.append({
                "nucleus": nucleus,
                "best_cortical_ch": best_cort_ch,
                "best_cortical_region": best_cort_region,
                "max_corr": float(best_row["max_corr"]),
                "lag_ms": float(best_row["optimal_lag_ms"]),
            })

    thalamic_summary_df = pd.DataFrame(thalamic_records)

    return LaggedCorrelationResult(
        correlations=correlations_df,
        cortical_ranking=cortical_ranking_df,
        thalamic_summary=thalamic_summary_df,
    )
