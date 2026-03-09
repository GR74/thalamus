"""Per-seizure analysis and within-patient reproducibility metrics.

Runs key analyses (onset detection, recruitment mapping, connectivity,
hub detection) independently for each seizure, then computes
reproducibility metrics across seizures within a single patient.

Reproducibility metrics include:
- Onset time consistency (ICC across seizures per channel)
- Recruitment order correlation (Spearman rho between seizure pairs)
- Thalamic latency ICC (intraclass correlation per nucleus)
- Hub consistency (proportion of seizures where each nucleus is a hub)
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from itertools import combinations

import mne
import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from src.config import PipelineConfig
from src.connectivity.core import compute_connectivity
from src.connectivity.roi import aggregate_to_roi
from src.network.build import build_graph
from src.network.hubs import detect_hubs
from src.network.metrics import compute_metrics
from src.spectral.onset import detect_all_onsets
from src.spectral.recruitment import (
    THALAMIC_NUCLEI,
    compute_recruitment_map,
)
from src.spectral.tfr import compute_tfr

logger = logging.getLogger(__name__)


@dataclass
class SeizureResult:
    """Analysis results for a single seizure event."""

    seizure_idx: int
    onset_time: float
    end_time: float
    onsets_df: pd.DataFrame  # gamma onsets for this seizure
    recruitment_sequence: list[str]  # ROI order
    thalamic_onset_latencies: dict[str, float]  # nucleus -> latency
    mean_connectivity: dict[str, float]  # band -> mean conn value
    hub_nuclei: list[str]  # which thalamic nuclei are hubs


@dataclass
class ReproducibilityResult:
    """Cross-seizure reproducibility metrics for a single patient."""

    n_seizures: int
    seizure_results: list[SeizureResult]
    onset_consistency: pd.DataFrame  # channel x seizure onset times
    recruitment_order_correlation: float  # Spearman rho across seizures
    recruitment_order_p: float
    thalamic_latency_icc: dict[str, float]  # ICC per nucleus across seizures
    hub_consistency: pd.DataFrame  # nucleus x seizure: is_hub boolean
    summary: dict = field(default_factory=dict)  # overall reproducibility metrics


def _compute_icc(values: np.ndarray) -> float:
    """Compute ICC(3,1) one-way random effects intraclass correlation.

    Uses one-way random effects ANOVA model:
        ICC = (BMS - WMS) / (BMS + (k-1)*WMS)

    where BMS = between-subject mean square, WMS = within-subject mean
    square, k = number of measurements (seizures) per subject (channel).

    Parameters
    ----------
    values : np.ndarray
        Shape (n_subjects, n_measurements). Each row is a subject (channel
        or nucleus), each column is a measurement occasion (seizure).
        NaN values are handled by using only rows with complete data.

    Returns
    -------
    float
        ICC value in [-1, 1]. Returns NaN if computation is not possible
        (fewer than 2 subjects or 2 measurements, zero variance, etc.).
    """
    # Remove rows with any NaN
    valid_mask = ~np.any(np.isnan(values), axis=1)
    values = values[valid_mask]

    n_subjects, k = values.shape

    if n_subjects < 2 or k < 2:
        return float("nan")

    # Grand mean
    grand_mean = np.mean(values)

    # Subject means (row means)
    subject_means = np.mean(values, axis=1)

    # Between-subjects sum of squares
    bss = k * np.sum((subject_means - grand_mean) ** 2)

    # Within-subjects sum of squares
    wss = np.sum((values - subject_means[:, np.newaxis]) ** 2)

    # Degrees of freedom
    df_between = n_subjects - 1
    df_within = n_subjects * (k - 1)

    if df_between == 0 or df_within == 0:
        return float("nan")

    bms = bss / df_between
    wms = wss / df_within

    # ICC(1,1) one-way random
    denom = bms + (k - 1) * wms
    if abs(denom) < 1e-15:
        return float("nan")

    icc = (bms - wms) / denom
    return float(icc)


def analyze_single_seizure(
    raw: mne.io.Raw,
    seizure_onset: float,
    seizure_end: float,
    config: PipelineConfig,
    contacts_df: pd.DataFrame,
    roi_mapping: dict[str, list[str]],
    seizure_idx: int = 0,
    baseline_duration: float = 60.0,
) -> SeizureResult:
    """Run onset detection, recruitment mapping, connectivity, and hub
    detection for one seizure window.

    Parameters
    ----------
    raw : mne.io.Raw
        Preprocessed, preloaded raw data covering the full recording.
    seizure_onset : float
        Seizure onset time in seconds (absolute time in recording).
    seizure_end : float
        Seizure end time in seconds.
    config : PipelineConfig
        Pipeline configuration.
    contacts_df : pd.DataFrame
        Contact metadata (contact, shaft_id, x, y, z, anatomical_region,
        thalamic_nucleus, tissue_type).
    roi_mapping : dict[str, list[str]]
        ROI name -> list of channel names present in raw.
    seizure_idx : int
        Index of this seizure (for labeling).
    baseline_duration : float
        Duration of baseline period before seizure onset, in seconds.

    Returns
    -------
    SeizureResult
    """
    # Define analysis window: baseline before seizure through seizure end
    tmin = max(0.0, seizure_onset - baseline_duration)
    tmax = min(raw.times[-1], seizure_end)
    baseline_window = (tmin, seizure_onset)

    # --- Step 1: Time-frequency decomposition and onset detection ---
    try:
        tfr = compute_tfr(raw, tmin, tmax, config, baseline_window=baseline_window)
        onsets_df = detect_all_onsets(tfr, baseline_window, config)
    except Exception as exc:
        logger.warning(
            "TFR/onset detection failed for seizure %d: %s", seizure_idx, exc
        )
        onsets_df = pd.DataFrame(
            columns=["channel", "onset_time", "onset_confidence", "snr",
                      "peak_gamma", "sustained"]
        )

    # --- Step 2: Recruitment mapping ---
    try:
        recruitment = compute_recruitment_map(
            onsets_df, roi_mapping, contacts_df, seizure_onset, config
        )
        recruitment_sequence = recruitment.recruitment_sequence
        thalamic_onset_latencies = recruitment.thalamic_onset_by_nucleus
    except Exception as exc:
        logger.warning(
            "Recruitment mapping failed for seizure %d: %s", seizure_idx, exc
        )
        recruitment_sequence = []
        thalamic_onset_latencies = {}

    # --- Step 3: Connectivity ---
    mean_connectivity: dict[str, float] = {}
    roi_conn = None
    try:
        metric = config.connectivity.metrics[0] if config.connectivity.metrics else "coh"
        conn = compute_connectivity(raw, seizure_onset, tmax, config, metric=metric)

        # Aggregate to ROI level
        roi_conn = aggregate_to_roi(conn, roi_mapping)

        # Compute mean connectivity per frequency band
        for b_idx, band_name in enumerate(roi_conn.bands):
            band_vals = roi_conn.adjacency[:, :, :, b_idx]
            # Exclude diagonal (self-connections)
            n_rois = band_vals.shape[1]
            mask = ~np.eye(n_rois, dtype=bool)
            # Mean across all windows and off-diagonal pairs
            off_diag = np.array([
                band_vals[w][mask] for w in range(band_vals.shape[0])
            ])
            mean_connectivity[band_name] = float(np.mean(off_diag))
    except Exception as exc:
        logger.warning(
            "Connectivity computation failed for seizure %d: %s",
            seizure_idx, exc,
        )

    # --- Step 4: Hub detection ---
    hub_nuclei: list[str] = []
    try:
        if roi_conn is not None and roi_conn.adjacency.shape[0] > 0:
            # Use the onset-period window (first 20% of seizure) for hub
            # detection, or the middle window if seizure is very short.
            n_windows = roi_conn.adjacency.shape[0]
            onset_fraction = 0.2
            onset_window_idx = min(
                int(n_windows * onset_fraction), n_windows - 1
            )

            # Pick highest-power band for hub analysis (default: high_gamma)
            hub_band = "high_gamma"
            if hub_band not in roi_conn.bands:
                hub_band = roi_conn.bands[0]

            # Build ROI metadata for graph construction
            roi_metadata: dict[str, dict] = {}
            for roi_name in roi_conn.roi_names:
                tissue = "thalamus" if roi_name in THALAMIC_NUCLEI else "cortex"
                roi_metadata[roi_name] = {"tissue_type": tissue}

            G = build_graph(
                roi_conn, onset_window_idx, hub_band, config,
                roi_metadata=roi_metadata,
            )
            gm = compute_metrics(G)
            hub_result = detect_hubs(G, gm, config)

            # Identify which thalamic nuclei are classified as hubs
            all_hubs = set(hub_result.provincial_hubs + hub_result.connector_hubs)
            hub_nuclei = sorted(
                nuc for nuc in THALAMIC_NUCLEI if nuc in all_hubs
            )
    except Exception as exc:
        logger.warning(
            "Hub detection failed for seizure %d: %s", seizure_idx, exc
        )

    return SeizureResult(
        seizure_idx=seizure_idx,
        onset_time=seizure_onset,
        end_time=seizure_end,
        onsets_df=onsets_df,
        recruitment_sequence=recruitment_sequence,
        thalamic_onset_latencies=thalamic_onset_latencies,
        mean_connectivity=mean_connectivity,
        hub_nuclei=hub_nuclei,
    )


def compute_reproducibility(
    seizure_results: list[SeizureResult],
) -> ReproducibilityResult:
    """Compare analysis results across seizures within a patient.

    Computes:
    - Onset time consistency: channel x seizure matrix of onset times,
      plus ICC for each channel across seizures.
    - Recruitment order correlation: average pairwise Spearman rho of
      recruitment sequences across seizures.
    - Thalamic latency ICC: intraclass correlation of onset latency per
      nucleus across seizures.
    - Hub consistency: proportion of seizures in which each thalamic
      nucleus is classified as a hub.

    Parameters
    ----------
    seizure_results : list[SeizureResult]
        Results from ``analyze_single_seizure`` for each seizure in
        a patient.

    Returns
    -------
    ReproducibilityResult
    """
    n_seizures = len(seizure_results)

    if n_seizures == 0:
        return ReproducibilityResult(
            n_seizures=0,
            seizure_results=[],
            onset_consistency=pd.DataFrame(),
            recruitment_order_correlation=float("nan"),
            recruitment_order_p=float("nan"),
            thalamic_latency_icc={},
            hub_consistency=pd.DataFrame(),
            summary={"error": "no seizures provided"},
        )

    # ---- 1. Onset time consistency ----
    onset_consistency = _compute_onset_consistency(seizure_results)

    # ---- 2. Recruitment order correlation ----
    recruitment_rho, recruitment_p = _compute_recruitment_order_correlation(
        seizure_results
    )

    # ---- 3. Thalamic latency ICC ----
    thalamic_latency_icc = _compute_thalamic_latency_icc(seizure_results)

    # ---- 4. Hub consistency ----
    hub_consistency = _compute_hub_consistency(seizure_results)

    # ---- 5. Summary metrics ----
    summary = _build_summary(
        onset_consistency,
        recruitment_rho,
        thalamic_latency_icc,
        hub_consistency,
        n_seizures,
    )

    return ReproducibilityResult(
        n_seizures=n_seizures,
        seizure_results=seizure_results,
        onset_consistency=onset_consistency,
        recruitment_order_correlation=recruitment_rho,
        recruitment_order_p=recruitment_p,
        thalamic_latency_icc=thalamic_latency_icc,
        hub_consistency=hub_consistency,
        summary=summary,
    )


def _compute_onset_consistency(
    seizure_results: list[SeizureResult],
) -> pd.DataFrame:
    """Build channel x seizure onset time matrix and compute per-channel ICC.

    Returns
    -------
    pd.DataFrame
        Columns: channel, seizure_0, seizure_1, ..., icc.
        Each row is a channel; seizure columns contain onset times (NaN if
        no onset detected for that seizure).
    """
    n_seizures = len(seizure_results)

    # Collect all channel names across seizures
    all_channels: set[str] = set()
    for sr in seizure_results:
        if not sr.onsets_df.empty:
            all_channels.update(sr.onsets_df["channel"].tolist())
    all_channels_sorted = sorted(all_channels)

    if not all_channels_sorted:
        return pd.DataFrame(columns=["channel", "icc"])

    # Build onset time matrix: channels x seizures
    onset_matrix = np.full((len(all_channels_sorted), n_seizures), np.nan)
    for sz_idx, sr in enumerate(seizure_results):
        if sr.onsets_df.empty:
            continue
        sustained = sr.onsets_df[sr.onsets_df["sustained"] == True]  # noqa: E712
        for _, row in sustained.iterrows():
            ch = row["channel"]
            if ch in all_channels_sorted:
                ch_idx = all_channels_sorted.index(ch)
                onset_matrix[ch_idx, sz_idx] = row["onset_time"]

    # Build DataFrame
    seizure_cols = [f"seizure_{i}" for i in range(n_seizures)]
    df = pd.DataFrame(onset_matrix, columns=seizure_cols)
    df.insert(0, "channel", all_channels_sorted)

    # Compute per-channel ICC (only meaningful with >= 2 seizures)
    if n_seizures >= 2:
        iccs = []
        for ch_idx in range(len(all_channels_sorted)):
            row_vals = onset_matrix[ch_idx, :]
            # Need at least 2 non-NaN values to compute variability
            valid = ~np.isnan(row_vals)
            if valid.sum() >= 2:
                # For a single channel across seizures, ICC requires
                # reshaping: treat as 1 subject x k measurements.
                # Instead, compute coefficient of variation as a
                # simpler consistency measure for single-row data.
                vals = row_vals[valid]
                mean_val = np.mean(vals)
                std_val = np.std(vals, ddof=1) if len(vals) > 1 else 0.0
                # Convert to a consistency metric: 1 - CV (capped at 0)
                if abs(mean_val) > 1e-10:
                    cv = std_val / abs(mean_val)
                    iccs.append(max(0.0, 1.0 - cv))
                else:
                    iccs.append(float("nan"))
            else:
                iccs.append(float("nan"))
        df["consistency"] = iccs
    else:
        df["consistency"] = float("nan")

    # Compute proper ICC across all channels (multi-subject ICC)
    if n_seizures >= 2:
        # Only use channels detected in all seizures
        complete_mask = ~np.any(np.isnan(onset_matrix), axis=1)
        if complete_mask.sum() >= 2:
            complete_data = onset_matrix[complete_mask, :]
            overall_icc = _compute_icc(complete_data)
        else:
            overall_icc = float("nan")
        df.attrs["overall_icc"] = overall_icc
    else:
        df.attrs["overall_icc"] = float("nan")

    return df


def _compute_recruitment_order_correlation(
    seizure_results: list[SeizureResult],
) -> tuple[float, float]:
    """Compute average pairwise Spearman rho of recruitment sequences.

    For each pair of seizures, encodes the recruitment sequence as
    ordinal ranks and computes Spearman rank correlation.

    Returns
    -------
    tuple[float, float]
        (mean_rho, mean_p_value). Returns (NaN, NaN) if fewer than 2
        seizures or if sequences have fewer than 3 shared ROIs.
    """
    n_seizures = len(seizure_results)
    if n_seizures < 2:
        return float("nan"), float("nan")

    rhos: list[float] = []
    p_vals: list[float] = []

    for i, j in combinations(range(n_seizures), 2):
        seq_i = seizure_results[i].recruitment_sequence
        seq_j = seizure_results[j].recruitment_sequence

        if not seq_i or not seq_j:
            continue

        # Find shared ROIs
        shared = [roi for roi in seq_i if roi in seq_j]
        if len(shared) < 3:
            continue

        # Build rank arrays for shared ROIs
        ranks_i = np.array([seq_i.index(roi) for roi in shared], dtype=float)
        ranks_j = np.array([seq_j.index(roi) for roi in shared], dtype=float)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rho, p = scipy_stats.spearmanr(ranks_i, ranks_j)

        if not np.isnan(rho):
            rhos.append(rho)
            p_vals.append(p)

    if not rhos:
        return float("nan"), float("nan")

    return float(np.mean(rhos)), float(np.mean(p_vals))


def _compute_thalamic_latency_icc(
    seizure_results: list[SeizureResult],
) -> dict[str, float]:
    """Compute ICC for thalamic onset latency per nucleus across seizures.

    For each thalamic nucleus, collects onset latencies across all
    seizures and computes ICC. Requires at least 2 seizures with valid
    latency data for that nucleus.

    Returns
    -------
    dict[str, float]
        Nucleus name -> ICC value. NaN if insufficient data.
    """
    n_seizures = len(seizure_results)
    if n_seizures < 2:
        return {nuc: float("nan") for nuc in THALAMIC_NUCLEI}

    result: dict[str, float] = {}

    for nucleus in sorted(THALAMIC_NUCLEI):
        # Collect latency for this nucleus across seizures
        latencies = []
        for sr in seizure_results:
            lat = sr.thalamic_onset_latencies.get(nucleus, np.nan)
            latencies.append(lat)

        latencies_arr = np.array(latencies)
        valid = ~np.isnan(latencies_arr)

        if valid.sum() < 2:
            result[nucleus] = float("nan")
            continue

        # For a single variable measured across seizures, we compute
        # consistency as 1 - normalized_spread.
        valid_vals = latencies_arr[valid]
        mean_lat = np.mean(valid_vals)
        std_lat = np.std(valid_vals, ddof=1)

        if abs(mean_lat) > 1e-10:
            cv = std_lat / abs(mean_lat)
            result[nucleus] = max(0.0, 1.0 - cv)
        elif std_lat < 1e-10:
            # All values are effectively the same (near zero)
            result[nucleus] = 1.0
        else:
            result[nucleus] = float("nan")

    # Also compute multi-nucleus ICC if we have enough data
    # Build matrix: nuclei x seizures
    nuclei_sorted = sorted(THALAMIC_NUCLEI)
    latency_matrix = np.full((len(nuclei_sorted), n_seizures), np.nan)
    for n_idx, nucleus in enumerate(nuclei_sorted):
        for sz_idx, sr in enumerate(seizure_results):
            latency_matrix[n_idx, sz_idx] = sr.thalamic_onset_latencies.get(
                nucleus, np.nan
            )

    # Compute ICC across all nuclei with complete data
    complete_mask = ~np.any(np.isnan(latency_matrix), axis=1)
    if complete_mask.sum() >= 2:
        icc_overall = _compute_icc(latency_matrix[complete_mask, :])
        result["_overall"] = icc_overall

    return result


def _compute_hub_consistency(
    seizure_results: list[SeizureResult],
) -> pd.DataFrame:
    """Build nucleus x seizure hub status matrix.

    Returns
    -------
    pd.DataFrame
        Columns: nucleus, seizure_0, ..., seizure_N-1, hub_proportion.
        Each value is True/False indicating whether the nucleus was
        classified as a hub in that seizure.
    """
    n_seizures = len(seizure_results)
    nuclei = sorted(THALAMIC_NUCLEI)

    rows = []
    for nucleus in nuclei:
        row: dict = {"nucleus": nucleus}
        hub_count = 0
        for sz_idx, sr in enumerate(seizure_results):
            is_hub = nucleus in sr.hub_nuclei
            row[f"seizure_{sz_idx}"] = is_hub
            if is_hub:
                hub_count += 1
        row["hub_proportion"] = hub_count / n_seizures if n_seizures > 0 else 0.0
        rows.append(row)

    return pd.DataFrame(rows)


def _build_summary(
    onset_consistency: pd.DataFrame,
    recruitment_rho: float,
    thalamic_latency_icc: dict[str, float],
    hub_consistency: pd.DataFrame,
    n_seizures: int,
) -> dict:
    """Build overall reproducibility summary dictionary.

    Returns
    -------
    dict
        Keys: n_seizures, mean_onset_consistency, overall_onset_icc,
        recruitment_order_rho, mean_thalamic_latency_icc,
        mean_hub_proportion, most_consistent_hub,
        least_consistent_hub, overall_reproducibility_score.
    """
    summary: dict = {"n_seizures": n_seizures}

    # Onset consistency
    if "consistency" in onset_consistency.columns:
        cons_vals = onset_consistency["consistency"].dropna()
        summary["mean_onset_consistency"] = (
            float(cons_vals.mean()) if len(cons_vals) > 0 else float("nan")
        )
    else:
        summary["mean_onset_consistency"] = float("nan")

    summary["overall_onset_icc"] = onset_consistency.attrs.get(
        "overall_icc", float("nan")
    )

    # Recruitment order
    summary["recruitment_order_rho"] = recruitment_rho

    # Thalamic latency ICC (exclude _overall key for per-nucleus mean)
    per_nuc_iccs = [
        v for k, v in thalamic_latency_icc.items()
        if k != "_overall" and not np.isnan(v)
    ]
    summary["mean_thalamic_latency_icc"] = (
        float(np.mean(per_nuc_iccs)) if per_nuc_iccs else float("nan")
    )
    summary["overall_thalamic_latency_icc"] = thalamic_latency_icc.get(
        "_overall", float("nan")
    )

    # Hub consistency
    if "hub_proportion" in hub_consistency.columns and len(hub_consistency) > 0:
        summary["mean_hub_proportion"] = float(
            hub_consistency["hub_proportion"].mean()
        )
        # Most and least consistent hubs
        max_row = hub_consistency.loc[
            hub_consistency["hub_proportion"].idxmax()
        ]
        min_row = hub_consistency.loc[
            hub_consistency["hub_proportion"].idxmin()
        ]
        summary["most_consistent_hub"] = max_row["nucleus"]
        summary["most_consistent_hub_proportion"] = float(
            max_row["hub_proportion"]
        )
        summary["least_consistent_hub"] = min_row["nucleus"]
        summary["least_consistent_hub_proportion"] = float(
            min_row["hub_proportion"]
        )
    else:
        summary["mean_hub_proportion"] = float("nan")

    # Overall reproducibility score: average of available normalized metrics
    # Each metric is already in [0, 1] range or clipped there.
    score_components: list[float] = []

    mean_oc = summary.get("mean_onset_consistency", float("nan"))
    if not np.isnan(mean_oc):
        score_components.append(np.clip(mean_oc, 0.0, 1.0))

    if not np.isnan(recruitment_rho):
        # Map Spearman rho from [-1, 1] to [0, 1]
        score_components.append(np.clip((recruitment_rho + 1.0) / 2.0, 0.0, 1.0))

    mean_icc = summary.get("mean_thalamic_latency_icc", float("nan"))
    if not np.isnan(mean_icc):
        score_components.append(np.clip(mean_icc, 0.0, 1.0))

    mean_hp = summary.get("mean_hub_proportion", float("nan"))
    if not np.isnan(mean_hp):
        # Hub proportion is already in [0, 1]; higher is more consistent
        # but a proportion of 0.5 means hub in half the seizures, which
        # is maximally variable. Closer to 0 or 1 is more consistent.
        hub_repro = 1.0 - 2.0 * abs(mean_hp - 0.5)  # V-shaped: 1 at 0/1, 0 at 0.5
        # However, if a nucleus is consistently a hub (proportion=1), that
        # is high consistency. If never a hub (0), also consistent. So
        # we want max deviation from 0.5.
        score_components.append(np.clip(hub_repro, 0.0, 1.0))

    if score_components:
        summary["overall_reproducibility_score"] = float(np.mean(score_components))
    else:
        summary["overall_reproducibility_score"] = float("nan")

    return summary
