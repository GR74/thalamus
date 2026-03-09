"""Pipeline for real SEEG data from OpenNeuro.

Skips synthetic generation and loads real BIDS data instead.
Uses channels.tsv for bad channel marking and electrode layout for ROI mapping.
Supports ds004100 (HUP iEEG) and ds003029 (Fragility).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import PipelineConfig
from src.io.openneuro import (
    download_dataset,
    list_subjects,
    list_runs,
    load_channels_tsv,
    load_electrodes_tsv,
    load_raw,
    build_contacts_from_bids,
)
from src.preprocessing.pipeline import preprocess
from src.spectral.tfr import compute_tfr
from src.spectral.gamma import compute_gamma_timecourse
from src.spectral.onset import detect_all_onsets
from src.connectivity.core import compute_connectivity
from src.connectivity.roi import aggregate_to_roi
from src.network.build import build_graph, build_dynamic_graphs
from src.network.metrics import compute_metrics, compute_dynamic_metrics
from src.viz.spectrograms import (
    plot_spectrogram_matplotlib,
    plot_gamma_timecourses,
    plot_onset_raster,
)
from src.viz.connectivity_plots import (
    plot_connectivity_matrix,
    plot_connectivity_stage_progression,
)
from src.viz.graph_plots import (
    plot_graph_circular,
    plot_metric_evolution,
    plot_hub_comparison,
    plot_thalamic_fingerprint,
)
from src.stats.permutation import permutation_test_stages


def _extract_seizure_timing(
    bids_root: str | Path,
    subject: str,
    session: str | None = None,
    run: str = "run-01",
) -> tuple[float | None, float | None]:
    """Extract seizure onset/offset from BIDS events.tsv."""
    bids_root = Path(bids_root)
    sub_dir = bids_root / subject

    for ses_dir in sorted(sub_dir.iterdir()):
        if session and ses_dir.name != session:
            continue
        ieeg_dir = ses_dir / "ieeg" if ses_dir.is_dir() else None
        if ieeg_dir and ieeg_dir.exists():
            for f in sorted(ieeg_dir.iterdir()):
                if f.name.endswith("_events.tsv") and run in f.name:
                    events = pd.read_csv(f, sep="\t")
                    onset = None
                    offset = None
                    for _, row in events.iterrows():
                        tt = str(row.get("trial_type", "")).lower()
                        if "sz onset" in tt or "sz event" in tt or "seizure" in tt.lower():
                            onset = float(row["onset"])
                        if "sz offset" in tt or "electrographic end" in tt.lower():
                            offset = float(row["onset"])
                    return onset, offset

    return None, None


def run_real_data_pipeline(
    bids_root: str,
    subject: str,
    config_path: str,
    session: str | None = None,
    seizure_onset: float | None = None,
    seizure_end: float | None = None,
    roi_map: dict[str, str] | None = None,
) -> None:
    """Run thalamo-cortical analysis on real BIDS data."""
    print(f"{'='*60}")
    print(f"  Real Data Pipeline: {subject}")
    print(f"{'='*60}")

    config = PipelineConfig.from_yaml(config_path)
    figures_dir = config.get_path("figures")
    results_dir = config.get_path("results")
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    patient_id = subject.replace("sub-", "")

    # ---- Load BIDS data ----
    print("\n[1/7] Loading BIDS data...")
    runs = list_runs(bids_root, subject, session)
    if not runs:
        print(f"  ERROR: No iEEG runs found for {subject}")
        return

    # Prefer ictal runs
    ictal_runs = [r for r in runs if "ictal" in r.name and "interictal" not in r.name]
    ieeg_path = ictal_runs[0] if ictal_runs else runs[0]
    print(f"  -> Using: {ieeg_path.name}")

    # Determine which run for loading matching channels/events
    run_id = None
    for part in ieeg_path.stem.split("_"):
        if part.startswith("run-"):
            run_id = part
            break

    channels_tsv = load_channels_tsv(bids_root, subject, session, run=run_id)
    electrodes_tsv = load_electrodes_tsv(bids_root, subject, session)

    raw = load_raw(ieeg_path, channels_tsv)
    print(f"  -> {len(raw.ch_names)} channels, {raw.times[-1]:.0f}s recording")
    print(f"  -> Sampling rate: {raw.info['sfreq']} Hz")
    if raw.info["bads"]:
        print(f"  -> Bad channels from BIDS: {raw.info['bads']}")

    # Build contacts table
    contacts = build_contacts_from_bids(
        electrodes_tsv, channels_tsv, patient_id, roi_map,
    )
    contacts.to_csv(
        config.get_path("metadata") / "contacts.tsv", sep="\t", index=False,
    )
    print(f"  -> {len(contacts)} contacts ({contacts['tissue_type'].value_counts().to_dict()})")

    # ---- Auto-extract seizure timing from events ----
    if seizure_onset is None or seizure_end is None:
        ev_onset, ev_end = _extract_seizure_timing(
            bids_root, subject, session, run=run_id or "run-01",
        )
        if ev_onset is not None:
            seizure_onset = ev_onset
        if ev_end is not None:
            seizure_end = ev_end

    if seizure_onset is None or seizure_end is None:
        print("\n  WARNING: No seizure timing found.")
        print("  Using middle 60s of recording as analysis window.")
        mid = raw.times[-1] / 2
        seizure_onset = seizure_onset or mid
        seizure_end = seizure_end or (mid + 30)

    # ---- Preprocess ----
    print("\n[2/7] Preprocessing...")
    preproc_result = preprocess(raw, contacts, config)
    print(f"  -> Channels after preprocessing: {len(preproc_result.raw.ch_names)}")

    # ---- Spectral analysis ----
    print(f"\n[3/7] Computing TFR (seizure: {seizure_onset:.1f}-{seizure_end:.1f}s)...")
    tmin = max(0, seizure_onset - 30)
    tmax = min(preproc_result.raw.times[-1], seizure_end + 10)
    baseline_window = (tmin, seizure_onset - 5)

    tfr_result = compute_tfr(
        preproc_result.raw, tmin, tmax, config,
        baseline_window=baseline_window,
    )
    print(f"  -> TFR: {tfr_result.power.shape}")

    # ---- Onset detection ----
    print("\n[4/7] Detecting gamma onsets...")
    onsets_df = detect_all_onsets(tfr_result, baseline_window, config)
    sustained = onsets_df[onsets_df["sustained"]]
    print(f"  -> {len(sustained)}/{len(onsets_df)} channels with sustained onset")
    onsets_df.to_csv(results_dir / f"{patient_id}_gamma_onsets.tsv", sep="\t", index=False)

    # Build ROI mapping for preprocessed channels
    bp_roi_mapping: dict[str, list[str]] = {}
    for ch in preproc_result.raw.ch_names:
        anode = ch.split("-")[0] if "-" in ch else ch
        # Infer region from shaft name
        shaft = "".join(filter(str.isalpha, anode))
        region = shaft if shaft else "unknown"
        if roi_map:
            region = roi_map.get(anode, region)
        else:
            match = contacts[contacts["contact"] == anode]
            if not match.empty:
                row = match.iloc[0]
                if row["tissue_type"] == "thalamus" and row["thalamic_nucleus"] != "n/a":
                    region = row["thalamic_nucleus"]
                elif row["anatomical_region"] != "unknown":
                    region = row["anatomical_region"]
        bp_roi_mapping.setdefault(region, []).append(ch)

    print(f"  -> ROI groups: {list(bp_roi_mapping.keys())}")

    # ---- Figures ----
    print("\n[5/7] Generating spectral figures...")
    gamma = compute_gamma_timecourse(tfr_result, config)
    plot_gamma_timecourses(
        gamma, tfr_result.times, tfr_result.ch_names,
        bp_roi_mapping, seizure_onset=seizure_onset,
        onsets_df=onsets_df,
        save_path=figures_dir / f"{patient_id}_gamma_timecourses.png",
    )
    plt.close("all")

    plot_onset_raster(
        onsets_df, bp_roi_mapping,
        seizure_onset=seizure_onset, seizure_end=seizure_end,
        save_path=figures_dir / f"{patient_id}_onset_raster.png",
    )
    plt.close("all")

    # ---- Connectivity ----
    print("\n[6/7] Computing connectivity...")
    conn_result = compute_connectivity(preproc_result.raw, tmin, tmax, config)
    roi_conn = aggregate_to_roi(conn_result, bp_roi_mapping)

    band_for_network = "low_gamma" if "low_gamma" in roi_conn.bands else roi_conn.bands[0]

    plot_connectivity_stage_progression(
        roi_conn, band_for_network,
        seizure_onset=seizure_onset, seizure_end=seizure_end,
        save_path=figures_dir / f"{patient_id}_connectivity_progression.png",
    )
    plt.close("all")

    # ---- Network ----
    print("\n[7/7] Network analysis...")
    graphs = build_dynamic_graphs(roi_conn, band_for_network, config)
    dynamic_df = compute_dynamic_metrics(graphs, roi_conn.times)
    dynamic_df.to_csv(results_dir / f"{patient_id}_network_metrics.tsv", sep="\t", index=False)

    plot_thalamic_fingerprint(
        dynamic_df,
        seizure_onset=seizure_onset, seizure_end=seizure_end,
        save_path=figures_dir / f"{patient_id}_thalamic_fingerprint.png",
    )
    plt.close("all")

    # Permutation tests — run for all ROIs with enough data
    stats_rows = []
    available_rois = dynamic_df["roi"].unique()
    for roi_name in available_rois:
        for metric_name in ["node_strength", "participation_coef"]:
            try:
                perm = permutation_test_stages(
                    dynamic_df, roi_name, metric_name,
                    "pre-onset", "onset",
                    seizure_onset=seizure_onset, seizure_end=seizure_end,
                )
                stats_rows.append({
                    "roi": roi_name, "metric": metric_name,
                    "comparison": "pre-onset vs onset",
                    "observed_diff": perm.observed_stat,
                    "p_value": perm.p_value, "significant": perm.significant,
                })
            except Exception:
                pass

    if stats_rows:
        stats_df = pd.DataFrame(stats_rows)
        stats_df.to_csv(results_dir / f"{patient_id}_permutation_tests.tsv", sep="\t", index=False)
        n_sig = stats_df["significant"].sum()
        print(f"  -> Permutation tests: {n_sig}/{len(stats_df)} significant")

    print(f"\n{'='*60}")
    print(f"  Real data pipeline complete!")
    print(f"  Figures: {figures_dir}")
    print(f"  Results: {results_dir}")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description="Run pipeline on real SEEG data")
    parser.add_argument("--bids-root", required=True, help="BIDS dataset root directory")
    parser.add_argument("--subject", required=True, help="Subject ID (e.g., sub-HUP116)")
    parser.add_argument("--config", default="config/base.yaml", help="Config YAML path")
    parser.add_argument("--session", default=None, help="Session (e.g., ses-presurgery)")
    parser.add_argument("--seizure-onset", type=float, default=None, help="Seizure onset time (s)")
    parser.add_argument("--seizure-end", type=float, default=None, help="Seizure end time (s)")
    parser.add_argument("--download", action="store_true", help="Download dataset first")
    parser.add_argument("--dataset-id", default="ds004100", help="OpenNeuro dataset ID")
    args = parser.parse_args()

    if args.download:
        download_dataset(args.bids_root, dataset_id=args.dataset_id)

    run_real_data_pipeline(
        args.bids_root, args.subject, args.config,
        session=args.session,
        seizure_onset=args.seizure_onset,
        seizure_end=args.seizure_end,
    )


if __name__ == "__main__":
    main()
