"""Gamma recruitment timing maps for SEEG seizure analysis.

Builds on onset detection results to characterize the spatiotemporal sequence
of gamma recruitment across cortical and thalamic regions, compute propagation
velocities, and quantify interictal gamma burden.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import PipelineConfig

THALAMIC_NUCLEI = {"ANT", "PuM", "CM", "MD"}


@dataclass
class RecruitmentResult:
    onset_order: pd.DataFrame        # channel, roi, tissue_type, onset_time, rank, latency_rel_soz
    earliest_cortical: str | None
    earliest_thalamic: str | None
    soz_median_onset: float
    thalamic_onset_by_nucleus: dict[str, float]   # nucleus -> median onset time
    cortical_onset_by_region: dict[str, float]     # region -> median onset time
    recruitment_sequence: list[str]  # ordered ROI names by median onset


def _anode_from_bipolar(channel: str) -> str:
    """Extract the anode (first contact) from a bipolar channel name."""
    return channel.split("-")[0]


def _lookup_channel_info(
    channel: str,
    roi_mapping: dict[str, list[str]],
    contacts_df: pd.DataFrame,
) -> tuple[str, str]:
    """Look up ROI name and tissue_type for a channel.

    Returns
    -------
    tuple[str, str]
        (roi_name, tissue_type). Defaults to ("unknown", "unknown") if not found.
    """
    roi_name = "unknown"
    for roi, channels in roi_mapping.items():
        if channel in channels:
            roi_name = roi
            break

    # Determine tissue type from contacts_df
    anode = _anode_from_bipolar(channel)
    tissue_type = "unknown"
    if "contact" in contacts_df.columns:
        match = contacts_df[contacts_df["contact"] == anode]
        if len(match) > 0:
            row = match.iloc[0]
            if "tissue_type" in row.index:
                tissue_type = str(row["tissue_type"])
            elif "thalamic_nucleus" in row.index and pd.notna(row["thalamic_nucleus"]):
                tissue_type = "thalamus"
            else:
                tissue_type = "cortex"

    return roi_name, tissue_type


def compute_recruitment_map(
    onsets_df: pd.DataFrame,
    roi_mapping: dict[str, list[str]],
    contacts_df: pd.DataFrame,
    seizure_onset: float,
    config: PipelineConfig | None = None,
) -> RecruitmentResult:
    """Compute recruitment timing map from gamma onset results.

    Parameters
    ----------
    onsets_df : pd.DataFrame
        Columns: channel, onset_time, onset_confidence, snr, peak_gamma, sustained.
    roi_mapping : dict[str, list[str]]
        ROI name -> list of channel names.
    contacts_df : pd.DataFrame
        Columns: contact, shaft_id, x, y, z, anatomical_region, thalamic_nucleus, tissue_type.
    seizure_onset : float
        Seizure onset time in seconds.
    config : PipelineConfig, optional
        Pipeline configuration.

    Returns
    -------
    RecruitmentResult
    """
    # Filter to sustained onsets only
    sustained = onsets_df[onsets_df["sustained"] == True].copy()  # noqa: E712
    sustained = sustained.dropna(subset=["onset_time"])

    # Identify SOZ ROI
    soz_roi_key = None
    if config is not None:
        soz_roi_name = config.recruitment.soz_roi
        for roi_name in roi_mapping:
            if roi_name == soz_roi_name:
                soz_roi_key = roi_name
                break

    # Fall back to any ROI containing "hippocampus"
    if soz_roi_key is None:
        for roi_name in roi_mapping:
            if "hippocampus" in roi_name.lower():
                soz_roi_key = roi_name
                break

    # Compute SOZ median onset
    soz_median_onset = np.nan
    if soz_roi_key is not None:
        soz_channels = set(roi_mapping[soz_roi_key])
        soz_onsets = sustained[sustained["channel"].isin(soz_channels)]["onset_time"]
        if len(soz_onsets) > 0:
            soz_median_onset = float(np.median(soz_onsets.values))

    # Fall back to seizure onset if no SOZ onsets detected
    if np.isnan(soz_median_onset):
        soz_median_onset = seizure_onset

    # Build onset order DataFrame
    rows = []
    for _, row in sustained.iterrows():
        ch = row["channel"]
        roi_name, tissue_type = _lookup_channel_info(ch, roi_mapping, contacts_df)
        latency_rel_soz = float(row["onset_time"]) - soz_median_onset
        rows.append({
            "channel": ch,
            "roi": roi_name,
            "tissue_type": tissue_type,
            "onset_time": float(row["onset_time"]),
            "rank": 0,  # placeholder, assigned below
            "latency_rel_soz": latency_rel_soz,
        })

    onset_order = pd.DataFrame(rows)
    if len(onset_order) > 0:
        onset_order = onset_order.sort_values("onset_time").reset_index(drop=True)
        onset_order["rank"] = range(1, len(onset_order) + 1)

    # Find earliest cortical and thalamic channels
    earliest_cortical: str | None = None
    earliest_thalamic: str | None = None
    if len(onset_order) > 0:
        cortical_mask = onset_order["tissue_type"] != "thalamus"
        thalamic_mask = onset_order["tissue_type"] == "thalamus"
        if cortical_mask.any():
            earliest_cortical = str(onset_order.loc[cortical_mask, "channel"].iloc[0])
        if thalamic_mask.any():
            earliest_thalamic = str(onset_order.loc[thalamic_mask, "channel"].iloc[0])

    # Group thalamic onsets by nucleus
    thalamic_onset_by_nucleus: dict[str, float] = {}
    if len(onset_order) > 0:
        thalamic_rows = onset_order[onset_order["tissue_type"] == "thalamus"]
        for _, trow in thalamic_rows.iterrows():
            anode = _anode_from_bipolar(trow["channel"])
            if "contact" in contacts_df.columns:
                match = contacts_df[contacts_df["contact"] == anode]
                if len(match) > 0 and "thalamic_nucleus" in match.columns:
                    nucleus = match.iloc[0]["thalamic_nucleus"]
                    if pd.notna(nucleus) and str(nucleus) in THALAMIC_NUCLEI:
                        nucleus = str(nucleus)
                        if nucleus not in thalamic_onset_by_nucleus:
                            thalamic_onset_by_nucleus[nucleus] = []
                        thalamic_onset_by_nucleus[nucleus].append(trow["onset_time"])

        # Convert lists to medians
        thalamic_onset_by_nucleus = {
            k: float(np.median(v))
            for k, v in thalamic_onset_by_nucleus.items()
        }

    # Group cortical onsets by region
    cortical_onset_by_region: dict[str, float] = {}
    if len(onset_order) > 0:
        cortical_rows = onset_order[onset_order["tissue_type"] != "thalamus"]
        region_groups: dict[str, list[float]] = {}
        for _, crow in cortical_rows.iterrows():
            roi = crow["roi"]
            if roi != "unknown":
                if roi not in region_groups:
                    region_groups[roi] = []
                region_groups[roi].append(crow["onset_time"])
        cortical_onset_by_region = {
            k: float(np.median(v))
            for k, v in region_groups.items()
        }

    # Build recruitment sequence: all ROIs sorted by median onset
    roi_medians: dict[str, float] = {}
    if len(onset_order) > 0:
        for roi_name in onset_order["roi"].unique():
            if roi_name == "unknown":
                continue
            roi_times = onset_order.loc[onset_order["roi"] == roi_name, "onset_time"]
            roi_medians[roi_name] = float(np.median(roi_times.values))
    recruitment_sequence = sorted(roi_medians.keys(), key=lambda r: roi_medians[r])

    return RecruitmentResult(
        onset_order=onset_order,
        earliest_cortical=earliest_cortical,
        earliest_thalamic=earliest_thalamic,
        soz_median_onset=soz_median_onset,
        thalamic_onset_by_nucleus=thalamic_onset_by_nucleus,
        cortical_onset_by_region=cortical_onset_by_region,
        recruitment_sequence=recruitment_sequence,
    )


def compute_propagation_velocity(
    recruitment: RecruitmentResult,
    contacts_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute pairwise propagation velocities from recruitment timing and MNI coords.

    For each ordered pair where the second channel has a later onset,
    computes euclidean distance / time difference.

    Parameters
    ----------
    recruitment : RecruitmentResult
        Output of compute_recruitment_map.
    contacts_df : pd.DataFrame
        Columns: contact, shaft_id, x, y, z, anatomical_region, thalamic_nucleus, tissue_type.

    Returns
    -------
    pd.DataFrame
        Columns: ch_from, ch_to, distance_mm, time_diff_s, velocity_mm_per_s.
    """
    onset_order = recruitment.onset_order
    if len(onset_order) < 2:
        return pd.DataFrame(
            columns=["ch_from", "ch_to", "distance_mm", "time_diff_s", "velocity_mm_per_s"]
        )

    # Build coordinate lookup from contacts_df (keyed by contact name)
    coord_lookup: dict[str, np.ndarray] = {}
    if "contact" in contacts_df.columns:
        for _, row in contacts_df.iterrows():
            contact = str(row["contact"])
            if "x" in row.index and "y" in row.index and "z" in row.index:
                x, y, z = float(row["x"]), float(row["y"]), float(row["z"])
                coord_lookup[contact] = np.array([x, y, z])

    rows = []
    channels = onset_order["channel"].tolist()
    onset_times = onset_order["onset_time"].tolist()

    for i in range(len(channels)):
        for j in range(i + 1, len(channels)):
            ch_a, ch_b = channels[i], channels[j]
            t_a, t_b = onset_times[i], onset_times[j]
            time_diff = t_b - t_a

            # Require minimum time difference to avoid division by near-zero
            if time_diff <= 0.01:
                continue

            # Look up coords via anode
            anode_a = _anode_from_bipolar(ch_a)
            anode_b = _anode_from_bipolar(ch_b)

            if anode_a not in coord_lookup or anode_b not in coord_lookup:
                continue

            dist = float(np.linalg.norm(coord_lookup[anode_a] - coord_lookup[anode_b]))
            velocity = dist / time_diff

            rows.append({
                "ch_from": ch_a,
                "ch_to": ch_b,
                "distance_mm": dist,
                "time_diff_s": time_diff,
                "velocity_mm_per_s": velocity,
            })

    return pd.DataFrame(rows)


def compute_interictal_gamma_burden(
    gamma_power: np.ndarray,
    times: np.ndarray,
    ch_names: list[str],
    seizure_windows: list[tuple[float, float]],
    roi_mapping: dict[str, list[str]],
    config: PipelineConfig | None = None,
) -> pd.DataFrame:
    """Quantify interictal gamma burden per channel.

    Identifies interictal segments (outside seizure windows +/- buffer), then
    computes mean/max gamma power and burst statistics for each channel.

    Parameters
    ----------
    gamma_power : np.ndarray
        Shape (n_channels, n_times) — gamma band power.
    times : np.ndarray
        Shape (n_times,) — time axis in seconds.
    ch_names : list[str]
        Channel names matching gamma_power rows.
    seizure_windows : list[tuple[float, float]]
        List of (onset, end) times in seconds for each seizure.
    roi_mapping : dict[str, list[str]]
        ROI name -> list of channel names.
    config : PipelineConfig, optional
        Pipeline configuration. Uses recruitment.interictal_buffer_sec.

    Returns
    -------
    pd.DataFrame
        Columns: channel, roi, tissue_type, mean_gamma, max_gamma, burst_count, burst_rate.
    """
    buffer = 10.0
    if config is not None:
        buffer = config.recruitment.interictal_buffer_sec

    n_channels, n_times = gamma_power.shape
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 1.0

    # Build interictal mask: times NOT within any seizure window +/- buffer
    interictal_mask = np.ones(n_times, dtype=bool)
    for sz_onset, sz_end in seizure_windows:
        window_mask = (times >= (sz_onset - buffer)) & (times <= (sz_end + buffer))
        interictal_mask &= ~window_mask

    total_interictal_sec = float(np.sum(interictal_mask)) * dt
    if total_interictal_sec <= 0:
        total_interictal_sec = dt  # avoid division by zero

    # Minimum burst duration: 100ms in samples
    min_burst_samples = max(1, int(0.1 / dt))

    # Build reverse ROI lookup
    ch_to_roi: dict[str, str] = {}
    for roi_name, channels in roi_mapping.items():
        for ch in channels:
            ch_to_roi[ch] = roi_name

    rows = []
    for ch_idx in range(n_channels):
        ch = ch_names[ch_idx]
        power = gamma_power[ch_idx]

        # Interictal segment stats
        interictal_power = power[interictal_mask]
        if len(interictal_power) == 0:
            rows.append({
                "channel": ch,
                "roi": ch_to_roi.get(ch, "unknown"),
                "tissue_type": "unknown",
                "mean_gamma": 0.0,
                "max_gamma": 0.0,
                "burst_count": 0,
                "burst_rate": 0.0,
            })
            continue

        mean_gamma = float(np.mean(interictal_power))
        max_gamma = float(np.max(interictal_power))
        bl_mean = mean_gamma
        bl_std = float(np.std(interictal_power))

        # Burst detection: sustained crossings > mean + 2*std lasting >= 100ms
        burst_threshold = bl_mean + 2.0 * bl_std
        above = interictal_power > burst_threshold

        # Count sustained bursts
        burst_count = 0
        i = 0
        while i < len(above):
            if above[i]:
                j = i
                while j < len(above) and above[j]:
                    j += 1
                if (j - i) >= min_burst_samples:
                    burst_count += 1
                i = j
            else:
                i += 1

        burst_rate = burst_count / total_interictal_sec

        # Tissue type lookup
        roi_name = ch_to_roi.get(ch, "unknown")
        tissue_type = "unknown"
        # Check if this ROI maps to a thalamic nucleus
        for nucleus in THALAMIC_NUCLEI:
            if nucleus.lower() in roi_name.lower():
                tissue_type = "thalamus"
                break
        if tissue_type == "unknown" and roi_name != "unknown":
            tissue_type = "cortex"

        rows.append({
            "channel": ch,
            "roi": roi_name,
            "tissue_type": tissue_type,
            "mean_gamma": mean_gamma,
            "max_gamma": max_gamma,
            "burst_count": burst_count,
            "burst_rate": burst_rate,
        })

    return pd.DataFrame(rows)
