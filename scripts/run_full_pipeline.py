"""End-to-end pipeline: generate synthetic data → preprocess → spectral → connectivity → network → figures."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving figures
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import PipelineConfig
from src.simulation.synthetic import (
    SyntheticPatientSpec,
    generate_synthetic_patient,
    write_metadata,
)
from src.io.metadata import (
    load_contacts,
    load_seizures,
    get_roi_mapping,
    get_soz_channels,
)
from src.preprocessing.pipeline import preprocess
from src.preprocessing.artifacts import detect_artifacts
from src.spectral.tfr import compute_tfr
from src.spectral.gamma import compute_gamma_timecourse
from src.spectral.onset import detect_all_onsets
from src.spectral.hfo import detect_hfos
from src.viz.spectrograms import (
    plot_spectrogram_matplotlib,
    plot_multi_channel_spectrogram,
    plot_gamma_timecourses,
    plot_onset_latency_distribution,
    plot_onset_raster,
)
from src.connectivity.core import compute_connectivity
from src.connectivity.roi import aggregate_to_roi
from src.viz.connectivity_plots import (
    plot_connectivity_matrix,
    plot_band_comparison_matrices,
    plot_multi_roi_evolution,
    plot_connectivity_stage_progression,
    plot_cortical_thalamic_ranking,
    plot_lag_heatmap,
    plot_psi_flow_diagram,
)
from src.network.build import build_graph, build_dynamic_graphs
from src.network.metrics import compute_metrics, compute_dynamic_metrics
from src.viz.graph_plots import (
    plot_graph_circular,
    plot_graph_spring,
    plot_metric_evolution,
    plot_hub_comparison,
    plot_thalamic_fingerprint,
    plot_hub_evolution,
    plot_pac_matrix,
)
from src.stats.permutation import permutation_test_stages, apply_fdr_to_results, cohens_d
from src.stats.bootstrap import bootstrap_onset_latency, bootstrap_metric_by_stage
from src.stats.validation import validate_onsets, print_validation_report
from src.stats.per_seizure import analyze_single_seizure, compute_reproducibility
from src.viz.brain3d import (
    plot_electrodes_3d_matplotlib,
    plot_electrodes_3d_plotly,
    plot_onset_propagation_3d,
)
from src.viz.atlas_overlay import (
    plot_atlas_overlay,
    plot_atlas_2d_slices,
    verify_nucleus_assignment,
)
from src.viz.clinical_report import generate_clinical_report, ClinicalReportData
from src.spectral.recruitment import (
    compute_recruitment_map,
    compute_propagation_velocity,
    compute_interictal_gamma_burden,
)
from src.connectivity.cross_correlation import compute_lagged_cross_correlation
from src.connectivity.directional import compute_psi
from src.spectral.pac import compute_pac, aggregate_pac_to_roi
from src.network.hubs import compute_dynamic_hubs
from src.stats.outcome import (
    extract_thalamic_features,
    compute_spatial_thalamic_gradient,
)
from src.viz.recruitment_plots import (
    plot_recruitment_waterfall,
    plot_recruitment_sequence_plotly,
    plot_interictal_gamma_map,
    plot_thalamic_spatial_gradient,
    plot_feature_importance,
)


def run_pipeline(patient_id: str, config_path: str, spec: SyntheticPatientSpec | None = None):
    # GPU status
    try:
        from src.gpu.accelerator import get_device_name
        device_info = get_device_name()
    except ImportError:
        device_info = "CPU (no GPU module)"

    print(f"{'='*60}")
    print(f"  Thalamo-Cortical SEEG Analysis Pipeline")
    print(f"  Patient: {patient_id}")
    print(f"  Compute: {device_info}")
    print(f"{'='*60}")

    config = PipelineConfig.from_yaml(config_path)
    figures_dir = config.get_path("figures")
    results_dir = config.get_path("results")
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # ---- Step 1: Generate synthetic data ----
    print("\n[1/16] Generating synthetic patient data...")
    if spec is None:
        spec = SyntheticPatientSpec(patient_id=patient_id)
    result = generate_synthetic_patient(spec, rng_seed=hash(patient_id) % 2**31)

    # Write metadata
    metadata_dir = config.get_path("metadata")
    write_metadata(result, metadata_dir)

    # Save raw FIF for BIDS-like loading
    raw_dir = config.get_path("bids_root") / f"sub-{patient_id}" / "ses-presurgery" / "ieeg"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"sub-{patient_id}_ses-presurgery_task-seizure_run-01_ieeg.fif"
    result.raw.save(str(raw_path), overwrite=True, verbose=False)
    print(f"  -> {len(result.raw.ch_names)} channels, {result.raw.times[-1]:.0f}s recording")
    print(f"  -> {len(result.seizures)} seizures generated")
    print(f"  -> Metadata written to {metadata_dir}")

    # ---- Step 2: Preprocess ----
    print("\n[2/16] Preprocessing...")
    contacts = load_contacts(config, patient_id)
    preproc_result = preprocess(result.raw, contacts, config)
    print(f"  -> Reference: {preproc_result.reference_type}")
    print(f"  -> Bad channels: {preproc_result.bad_channel_report.all_bad or 'none'}")
    print(f"  -> Channels after preprocessing: {len(preproc_result.raw.ch_names)}")

    # ---- Step 2b: Artifact Detection ----
    print("\n[2b/16] Detecting artifacts...")
    artifact_result = detect_artifacts(preproc_result.raw, config)
    print(f"  -> Artifact ratio: {artifact_result.artifact_ratio:.2%}")
    print(f"  -> Artifacts detected: {artifact_result.n_artifacts} segments")
    print(f"  -> Clean segments: {len(artifact_result.clean_segments)}")
    # Use the clean (annotated) raw for subsequent analysis
    clean_raw = artifact_result.clean_raw

    # ---- Step 3: Spectral analysis (first seizure) ----
    print("\n[3/16] Computing time-frequency decomposition...")
    seizures = load_seizures(config, patient_id)
    sz = seizures.iloc[0]
    seizure_onset = sz["onset_time"]
    seizure_end = sz["end_time"]

    # Analysis window: 30s before onset to seizure end
    tmin = max(0, seizure_onset - 30)
    tmax = min(clean_raw.times[-1], seizure_end + 10)
    baseline_window = (tmin, seizure_onset - 5)

    tfr_result = compute_tfr(
        clean_raw, tmin, tmax, config,
        baseline_window=baseline_window,
    )
    print(f"  -> TFR shape: {tfr_result.power.shape} (ch x freq x time)")
    print(f"  -> Frequencies: {tfr_result.freqs[0]:.1f} - {tfr_result.freqs[-1]:.1f} Hz")

    # ---- Step 4: Gamma onset detection ----
    print("\n[4/16] Detecting gamma onsets...")
    onsets_df = detect_all_onsets(tfr_result, baseline_window, config)
    sustained = onsets_df[onsets_df["sustained"]]
    print(f"  -> {len(sustained)}/{len(onsets_df)} channels with sustained gamma onset")

    # Save onsets
    onsets_df.to_csv(results_dir / f"{patient_id}_gamma_onsets.tsv", sep="\t", index=False)

    # ---- Step 5: Generate spectral figures ----
    print("\n[5/16] Generating spectral figures...")

    # Get ROI mapping for the preprocessed channels
    # After bipolar re-referencing, channel names change (e.g., LH1-LH2)
    # Map bipolar channels back to their ROI based on the anode contact
    bp_roi_mapping: dict[str, list[str]] = {}
    roi_mapping_orig = get_roi_mapping(patient_id, config)
    ch_to_roi_orig: dict[str, str] = {}
    for roi, chs in roi_mapping_orig.items():
        for ch in chs:
            ch_to_roi_orig[ch] = roi

    for ch in clean_raw.ch_names:
        # Extract anode from bipolar name (e.g., "LH1-LH2" -> "LH1")
        anode = ch.split("-")[0] if "-" in ch else ch
        roi = ch_to_roi_orig.get(anode, "other")
        bp_roi_mapping.setdefault(roi, []).append(ch)

    # Pick representative channels for spectrograms
    soz_chs = bp_roi_mapping.get("left_hippocampus", [])
    ant_chs = bp_roi_mapping.get("ANT", [])
    pum_chs = bp_roi_mapping.get("PuM", [])
    cm_chs = bp_roi_mapping.get("CM", [])

    # Spectrogram for first SOZ channel
    if soz_chs and soz_chs[0] in tfr_result.ch_names:
        plot_spectrogram_matplotlib(
            tfr_result, soz_chs[0], seizure_onset=seizure_onset,
            save_path=figures_dir / f"{patient_id}_spectrogram_SOZ.png",
        )
        plt.close("all")
        print(f"  -> SOZ spectrogram saved")

    # Multi-channel spectrogram
    multi_chs = []
    multi_labels = []
    for label, ch_list in [("SOZ", soz_chs), ("ANT", ant_chs), ("PuM", pum_chs), ("CM", cm_chs)]:
        if ch_list and ch_list[0] in tfr_result.ch_names:
            multi_chs.append(ch_list[0])
            multi_labels.append(label)

    if multi_chs:
        fig = plot_multi_channel_spectrogram(
            tfr_result, multi_chs, seizure_onset=seizure_onset,
            labels=multi_labels,
        )
        fig.write_html(str(figures_dir / f"{patient_id}_multi_spectrogram.html"))
        print(f"  -> Multi-channel spectrogram saved")

    # Gamma timecourses
    gamma = compute_gamma_timecourse(tfr_result, config)
    plot_gamma_timecourses(
        gamma, tfr_result.times, tfr_result.ch_names,
        bp_roi_mapping, seizure_onset=seizure_onset,
        onsets_df=onsets_df,
        save_path=figures_dir / f"{patient_id}_gamma_timecourses.png",
    )
    plt.close("all")
    print(f"  -> Gamma timecourses saved")

    # Onset latency distribution
    plot_onset_latency_distribution(
        onsets_df, bp_roi_mapping, seizure_onset=seizure_onset,
        save_path=figures_dir / f"{patient_id}_onset_latencies.png",
    )
    plt.close("all")
    print(f"  -> Onset latency histogram saved")

    # Onset raster plot
    plot_onset_raster(
        onsets_df, bp_roi_mapping,
        seizure_onset=seizure_onset, seizure_end=seizure_end,
        save_path=figures_dir / f"{patient_id}_onset_raster.png",
    )
    plt.close("all")
    print(f"  -> Onset raster plot saved")

    # 3D electrode visualizations
    contacts = load_contacts(config, patient_id)
    plot_electrodes_3d_matplotlib(
        contacts, color_by="tissue_type",
        title=f"{patient_id} — SEEG Electrode Positions",
        save_path=figures_dir / f"{patient_id}_electrodes_3d.png",
    )
    plt.close("all")

    plot_onset_propagation_3d(
        contacts, onsets_df, seizure_onset=seizure_onset,
        title=f"{patient_id} — Seizure Onset Propagation",
        save_path=figures_dir / f"{patient_id}_propagation_3d.html",
    )

    plot_electrodes_3d_plotly(
        contacts,
        title=f"{patient_id} — Interactive Electrode Map",
        save_path=figures_dir / f"{patient_id}_electrodes_interactive.html",
    )
    print(f"  -> 3D electrode visualizations saved")

    # ---- Step 6: Connectivity ----
    print("\n[6/16] Computing connectivity...")
    conn_result = compute_connectivity(
        clean_raw, tmin, tmax, config,
    )
    print(f"  -> {conn_result.adjacency.shape[0]} windows, "
          f"{len(conn_result.bands)} bands, metric={conn_result.metric}")

    # ROI aggregation
    roi_conn = aggregate_to_roi(conn_result, bp_roi_mapping)
    print(f"  -> ROI connectivity: {len(roi_conn.roi_names)} ROIs")

    # Connectivity figures
    mid_window = len(roi_conn.times) // 2
    for band in ["low_gamma", "high_gamma"]:
        if band in roi_conn.bands:
            plot_connectivity_matrix(
                roi_conn, mid_window, band,
                save_path=figures_dir / f"{patient_id}_connectivity_{band}.png",
            )
            plt.close("all")

    if roi_conn.bands:
        plot_band_comparison_matrices(
            roi_conn, mid_window,
            save_path=figures_dir / f"{patient_id}_connectivity_all_bands.png",
        )
        plt.close("all")

    # Connectivity evolution
    if "ANT" in roi_conn.roi_names and "left_hippocampus" in roi_conn.roi_names:
        band_for_evolution = "low_gamma" if "low_gamma" in roi_conn.bands else roi_conn.bands[0]
        fig = plot_multi_roi_evolution(
            roi_conn, "ANT", band_for_evolution, seizure_onset=seizure_onset,
        )
        fig.write_html(str(figures_dir / f"{patient_id}_connectivity_evolution_ANT.html"))

    # Connectivity stage progression
    band_for_prog = "low_gamma" if "low_gamma" in roi_conn.bands else roi_conn.bands[0]
    plot_connectivity_stage_progression(
        roi_conn, band_for_prog,
        seizure_onset=seizure_onset, seizure_end=seizure_end,
        save_path=figures_dir / f"{patient_id}_connectivity_progression.png",
    )
    plt.close("all")
    print(f"  -> Connectivity figures saved")

    # ---- Step 7: Network analysis ----
    print("\n[7/16] Building and analyzing networks...")
    band_for_network = "low_gamma" if "low_gamma" in roi_conn.bands else roi_conn.bands[0]

    graphs = build_dynamic_graphs(roi_conn, band_for_network, config)
    dynamic_df = compute_dynamic_metrics(graphs, roi_conn.times)
    dynamic_df.to_csv(results_dir / f"{patient_id}_network_metrics.tsv", sep="\t", index=False)

    # Graph figures at onset window
    onset_window = 0
    for w_idx, t in enumerate(roi_conn.times):
        if t >= seizure_onset:
            onset_window = w_idx
            break

    G = graphs[onset_window] if onset_window < len(graphs) else graphs[0]
    gm = compute_metrics(G)

    plot_graph_circular(
        G, gm, size_by="betweenness",
        title=f"Network at Onset (t={roi_conn.times[onset_window]:.1f}s)",
        save_path=figures_dir / f"{patient_id}_network_circular.png",
    )
    plt.close("all")

    plot_graph_spring(
        G, gm, size_by="node_strength",
        title=f"Network at Onset — Spring Layout",
        save_path=figures_dir / f"{patient_id}_network_spring.png",
    )
    plt.close("all")

    # Metric evolution
    thal_nuclei = ["ANT", "PuM", "CM", "MD"]
    available_thal = [n for n in thal_nuclei if n in dynamic_df["roi"].values]
    if available_thal:
        fig = plot_metric_evolution(
            dynamic_df, "node_strength", rois=available_thal,
            seizure_onset=seizure_onset,
        )
        fig.write_html(str(figures_dir / f"{patient_id}_strength_evolution.html"))

        fig = plot_metric_evolution(
            dynamic_df, "participation_coef", rois=available_thal,
            seizure_onset=seizure_onset,
        )
        fig.write_html(str(figures_dir / f"{patient_id}_participation_evolution.html"))

    plot_hub_comparison(
        dynamic_df, metric="node_strength",
        save_path=figures_dir / f"{patient_id}_hub_comparison.png",
    )
    plt.close("all")

    # Thalamic fingerprint radar chart
    plot_thalamic_fingerprint(
        dynamic_df,
        seizure_onset=seizure_onset, seizure_end=seizure_end,
        save_path=figures_dir / f"{patient_id}_thalamic_fingerprint.png",
    )
    plt.close("all")
    print(f"  -> Network figures saved")

    # ---- Step 8: Statistical analysis ----
    print("\n[8/16] Running statistical analysis...")

    # 8a: Validate onsets against ground truth
    validation = validate_onsets(onsets_df, result.ground_truth, "SZ01")
    report = print_validation_report(validation)
    print(report)
    with open(results_dir / f"{patient_id}_validation_report.txt", "w") as f:
        f.write(report)

    # 8b: Permutation tests — compare network metrics across seizure stages
    stats_rows = []
    perm_results_list = []  # Collect PermutationResult objects for FDR
    for nuc in ["ANT", "PuM", "CM", "MD"]:
        if nuc not in dynamic_df["roi"].values:
            continue
        for metric_name in ["node_strength", "participation_coef"]:
            perm = permutation_test_stages(
                dynamic_df, nuc, metric_name,
                "pre-onset", "onset", n_permutations=2000,
                seizure_onset=seizure_onset, seizure_end=seizure_end,
            )
            perm_results_list.append(perm)
            stats_rows.append({
                "roi": nuc,
                "metric": metric_name,
                "comparison": "pre-onset vs onset",
                "observed_diff": perm.observed_stat,
                "p_value": perm.p_value,
                "significant": perm.significant,
                "effect_size": perm.effect_size,
            })
            perm2 = permutation_test_stages(
                dynamic_df, nuc, metric_name,
                "onset", "propagation", n_permutations=2000,
                seizure_onset=seizure_onset, seizure_end=seizure_end,
            )
            perm_results_list.append(perm2)
            stats_rows.append({
                "roi": nuc,
                "metric": metric_name,
                "comparison": "onset vs propagation",
                "observed_diff": perm2.observed_stat,
                "p_value": perm2.p_value,
                "significant": perm2.significant,
                "effect_size": perm2.effect_size,
            })

    if stats_rows:
        stats_df = pd.DataFrame(stats_rows)
        stats_df.to_csv(results_dir / f"{patient_id}_permutation_tests.tsv", sep="\t", index=False)
        n_sig = stats_df["significant"].sum()
        print(f"  -> Permutation tests: {n_sig}/{len(stats_df)} significant at p<0.05")

    # 8c: Bootstrap CIs for onset latencies
    latency_cis = bootstrap_onset_latency(onsets_df, bp_roi_mapping, n_bootstrap=2000)
    if latency_cis:
        ci_rows = []
        for nuc, ci in latency_cis.items():
            ci_rows.append({
                "nucleus": nuc,
                "median_latency_s": ci.estimate,
                "ci_low": ci.ci_low,
                "ci_high": ci.ci_high,
            })
            print(f"  -> {nuc} latency: {ci.estimate:.2f}s [{ci.ci_low:.2f}, {ci.ci_high:.2f}]")
        pd.DataFrame(ci_rows).to_csv(
            results_dir / f"{patient_id}_onset_latency_CI.tsv", sep="\t", index=False,
        )

    # 8d: Bootstrap CIs for network metrics by stage
    for nuc in ["ANT", "PuM", "CM", "MD"]:
        if nuc not in dynamic_df["roi"].values:
            continue
        stage_cis = bootstrap_metric_by_stage(
            dynamic_df, nuc, "node_strength", n_bootstrap=2000,
        )
        if stage_cis:
            stage_labels_ci = ["pre-onset", "onset", "propagation", "termination"]
            ci_stage_rows = []
            for s_label, ci in zip(stage_labels_ci, stage_cis):
                ci_stage_rows.append({
                    "nucleus": nuc,
                    "stage": s_label,
                    "mean_strength": ci.estimate,
                    "ci_low": ci.ci_low,
                    "ci_high": ci.ci_high,
                })
            pd.DataFrame(ci_stage_rows).to_csv(
                results_dir / f"{patient_id}_{nuc}_strength_CI.tsv", sep="\t", index=False,
            )

    print(f"  -> Statistical results saved")

    # ---- Step 8b: FDR Correction + Effect Sizes ----
    print("\n[8b/16] Applying FDR correction and computing effect sizes...")
    if perm_results_list:
        apply_fdr_to_results(perm_results_list)
        n_fdr_sig = sum(1 for r in perm_results_list if r.fdr_significant)
        print(f"  -> FDR correction: {n_fdr_sig}/{len(perm_results_list)} remain significant after BH correction")

        # Update the stats DataFrame with corrected p-values and effect sizes
        for i, perm_r in enumerate(perm_results_list):
            stats_rows[i]["p_value_corrected"] = perm_r.p_value_corrected
            stats_rows[i]["fdr_significant"] = perm_r.fdr_significant
            stats_rows[i]["effect_size"] = perm_r.effect_size

        stats_df_corrected = pd.DataFrame(stats_rows)
        stats_df_corrected.to_csv(
            results_dir / f"{patient_id}_permutation_tests.tsv", sep="\t", index=False,
        )
        print(f"  -> Updated permutation results with FDR-corrected p-values saved")
    else:
        print(f"  -> No permutation results to correct")

    # ---- Step 9: Gamma recruitment analysis ----
    print("\n[9/16] Computing gamma recruitment map...")
    recruitment = compute_recruitment_map(
        onsets_df, bp_roi_mapping, contacts, seizure_onset, config,
    )
    print(f"  -> Recruitment sequence: {recruitment.recruitment_sequence}")
    print(f"  -> Earliest cortical: {recruitment.earliest_cortical}")
    print(f"  -> Earliest thalamic: {recruitment.earliest_thalamic}")

    # Recruitment figures
    plot_recruitment_waterfall(
        recruitment, seizure_onset=seizure_onset, seizure_end=seizure_end,
        save_path=figures_dir / f"{patient_id}_recruitment_waterfall.png",
    )
    plt.close("all")

    plot_recruitment_sequence_plotly(
        recruitment, contacts,
        save_path=figures_dir / f"{patient_id}_recruitment_3d.html",
    )

    # Propagation velocity
    velocity_df = compute_propagation_velocity(recruitment, contacts)
    if not velocity_df.empty:
        velocity_df.to_csv(
            results_dir / f"{patient_id}_propagation_velocity.tsv", sep="\t", index=False,
        )
        print(f"  -> Propagation velocity: {len(velocity_df)} pairs computed")

    # Interictal gamma burden
    seizure_windows = list(zip(seizures["onset_time"], seizures["end_time"]))
    burden_df = compute_interictal_gamma_burden(
        gamma, tfr_result.times, tfr_result.ch_names, seizure_windows, bp_roi_mapping, config,
    )
    burden_df.to_csv(results_dir / f"{patient_id}_interictal_gamma.tsv", sep="\t", index=False)

    plot_interictal_gamma_map(
        burden_df, contacts,
        save_path=figures_dir / f"{patient_id}_interictal_gamma_3d.html",
    )
    print(f"  -> Recruitment and interictal figures saved")

    # Save recruitment results
    if not recruitment.onset_order.empty:
        recruitment.onset_order.to_csv(
            results_dir / f"{patient_id}_recruitment_order.tsv", sep="\t", index=False,
        )

    # ---- Step 10: Cortex-to-thalamus pathways ----
    print("\n[10/16] Computing cortex-to-thalamus pathways...")

    # Lagged cross-correlation
    corr_result = compute_lagged_cross_correlation(
        gamma, tfr_result.times, tfr_result.ch_names, bp_roi_mapping,
        max_lag_ms=config.cross_correlation.max_lag_ms,
        sfreq=tfr_result.sfreq,
    )

    if not corr_result.cortical_ranking.empty:
        corr_result.cortical_ranking.to_csv(
            results_dir / f"{patient_id}_cortical_thalamic_ranking.tsv", sep="\t", index=False,
        )
        plot_cortical_thalamic_ranking(
            corr_result,
            save_path=figures_dir / f"{patient_id}_cortical_thalamic_ranking.png",
        )
        plt.close("all")

        plot_lag_heatmap(
            corr_result,
            save_path=figures_dir / f"{patient_id}_lag_heatmap.png",
        )
        plt.close("all")
        print(f"  -> Top cortical predictor: {corr_result.cortical_ranking.iloc[0]['cortical_ch'] if len(corr_result.cortical_ranking) > 0 else 'N/A'}")

    # Phase Slope Index (directional connectivity)
    try:
        psi_result = compute_psi(
            clean_raw, tmin, tmax, bp_roi_mapping,
            band=tuple(config.directional.band),
            n_fft=config.directional.n_fft,
        )
        psi_result.net_direction.to_csv(
            results_dir / f"{patient_id}_psi_directions.tsv", sep="\t", index=False,
        )
        plot_psi_flow_diagram(
            psi_result,
            save_path=figures_dir / f"{patient_id}_psi_flow.png",
        )
        plt.close("all")
        print(f"  -> PSI flow diagram saved ({len(psi_result.net_direction)} directed pairs)")
    except Exception as e:
        print(f"  -> PSI computation skipped: {e}")

    # ---- Step 11: PAC and hub analysis ----
    print("\n[11/16] Computing PAC and hub dynamics...")

    # Phase-amplitude coupling
    try:
        pac_result = compute_pac(
            clean_raw, tmin, tmax,
            phase_band=tuple(config.pac.phase_band),
            amp_band=tuple(config.pac.amp_band),
            method=config.pac.method,
            n_bins=config.pac.n_bins,
        )
        pac_roi_df = aggregate_pac_to_roi(pac_result, bp_roi_mapping)
        pac_roi_df.to_csv(results_dir / f"{patient_id}_pac_roi.tsv", sep="\t", index=False)
        plot_pac_matrix(
            pac_roi_df,
            save_path=figures_dir / f"{patient_id}_pac_matrix.png",
        )
        plt.close("all")
        print(f"  -> PAC matrix saved ({len(pac_roi_df)} ROI pairs)")
    except Exception as e:
        print(f"  -> PAC computation skipped: {e}")

    # Dynamic hub detection
    hub_df = compute_dynamic_hubs(graphs, roi_conn.times, config)
    hub_df.to_csv(results_dir / f"{patient_id}_hub_dynamics.tsv", sep="\t", index=False)

    if not hub_df.empty:
        plot_hub_evolution(
            hub_df, seizure_onset=seizure_onset,
            save_path=figures_dir / f"{patient_id}_hub_evolution.html",
        )
        n_thal_hubs = hub_df[
            (hub_df["tissue_type"] == "thalamus") & (hub_df["is_hub"])
        ]["roi"].nunique()
        print(f"  -> Hub dynamics: {n_thal_hubs} thalamic nuclei become hubs")

    # ---- Step 12: Outcome feature extraction ----
    print("\n[12/16] Extracting thalamic features for outcome modeling...")
    thal_features = extract_thalamic_features(
        patient_id=patient_id,
        onsets_df=onsets_df,
        metrics_df=dynamic_df,
        roi_conn=roi_conn,
        recruitment=recruitment,
        roi_mapping=bp_roi_mapping,
        seizure_onset=seizure_onset,
        seizure_end=seizure_end,
        engel_class=spec.engel_class if spec else "",
        ilae_class="",
    )
    features_df = pd.DataFrame([{"patient_id": patient_id, **thal_features.features}])
    features_df["engel_class"] = thal_features.engel_class
    features_df.to_csv(results_dir / f"{patient_id}_thalamic_features.tsv", sep="\t", index=False)
    print(f"  -> {len(thal_features.features)} thalamic features extracted")

    # Spatial thalamic gradient
    gradient_df, gradient_summary = compute_spatial_thalamic_gradient(
        contacts, onsets_df, gamma, tfr_result.times, tfr_result.ch_names,
    )
    if not gradient_df.empty:
        gradient_df.to_csv(
            results_dir / f"{patient_id}_thalamic_gradient.tsv", sep="\t", index=False,
        )
        plot_thalamic_spatial_gradient(
            gradient_df,
            save_path=figures_dir / f"{patient_id}_thalamic_gradient.png",
        )
        plt.close("all")
        print(f"  -> Thalamic spatial gradient saved")

    if not gradient_summary.empty:
        gradient_summary.to_csv(
            results_dir / f"{patient_id}_gradient_summary.tsv", sep="\t", index=False,
        )

    # ---- Step 13: HFO Detection ----
    print("\n[13/16] Detecting high-frequency oscillations (HFOs)...")
    hfo_result = None
    try:
        # Build channel -> ROI mapping (inverted from bp_roi_mapping)
        ch_to_roi_map: dict[str, str] = {}
        for roi, chs in bp_roi_mapping.items():
            for ch in chs:
                ch_to_roi_map[ch] = roi

        # Get SOZ channels for enrichment analysis
        try:
            soz_channels = get_soz_channels(patient_id, "SZ01", config)
        except Exception:
            soz_channels = []

        hfo_result = detect_hfos(
            clean_raw,
            tmin=seizure_onset,
            tmax=seizure_end,
            config=config,
            roi_mapping=ch_to_roi_map,
            soz_channels=soz_channels,
        )

        # Count event types
        n_ripples = sum(1 for e in hfo_result.events if e.hfo_type == "ripple")
        n_fast_ripples = sum(1 for e in hfo_result.events if e.hfo_type == "fast_ripple")
        print(f"  -> Ripples: {n_ripples}, Fast ripples: {n_fast_ripples}")

        # Save HFO rates
        hfo_result.rates.to_csv(
            results_dir / f"{patient_id}_hfo_rates.tsv", sep="\t", index=False,
        )

        # Save co-occurrence if non-empty
        if not hfo_result.co_occurrence.empty:
            hfo_result.co_occurrence.to_csv(
                results_dir / f"{patient_id}_hfo_cooccurrence.tsv", sep="\t", index=False,
            )

        # SOZ enrichment
        if hfo_result.soz_enrichment:
            enriched = hfo_result.soz_enrichment.get("enriched", False)
            soz_rate = hfo_result.soz_enrichment.get("soz_mean_rate", 0.0)
            nonsoz_rate = hfo_result.soz_enrichment.get("non_soz_mean_rate", 0.0)
            p_val_hfo = hfo_result.soz_enrichment.get("p_value", float("nan"))
            print(f"  -> SOZ enrichment: {'Yes' if enriched else 'No'} "
                  f"(SOZ={soz_rate:.2f}/min, non-SOZ={nonsoz_rate:.2f}/min, p={p_val_hfo:.3f})")
        else:
            print(f"  -> SOZ enrichment: not computed (no SOZ channels)")

        print(f"  -> HFO rates saved")
    except Exception as e:
        print(f"  -> HFO detection skipped: {e}")

    # ---- Step 14: Per-Seizure Reproducibility ----
    print("\n[14/16] Computing per-seizure reproducibility...")
    reproducibility_result = None
    try:
        seizure_results_list = []
        for sz_idx, sz_row in seizures.iterrows():
            sz_onset_t = sz_row["onset_time"]
            sz_end_t = sz_row["end_time"]
            print(f"  -> Analyzing seizure {sz_idx + 1}/{len(seizures)} "
                  f"(onset={sz_onset_t:.1f}s, end={sz_end_t:.1f}s)")
            try:
                sz_result = analyze_single_seizure(
                    clean_raw,
                    seizure_onset=sz_onset_t,
                    seizure_end=sz_end_t,
                    config=config,
                    contacts_df=contacts,
                    roi_mapping=bp_roi_mapping,
                    seizure_idx=sz_idx,
                )
                seizure_results_list.append(sz_result)
            except Exception as e:
                print(f"     Seizure {sz_idx + 1} failed: {e}")

        if len(seizure_results_list) >= 2:
            reproducibility_result = compute_reproducibility(seizure_results_list)

            # Save reproducibility metrics
            repro_rows = []
            for key, val in reproducibility_result.summary.items():
                repro_rows.append({"metric": key, "value": val})
            repro_df = pd.DataFrame(repro_rows)
            repro_df.to_csv(
                results_dir / f"{patient_id}_reproducibility.tsv", sep="\t", index=False,
            )

            # Save onset consistency
            if not reproducibility_result.onset_consistency.empty:
                reproducibility_result.onset_consistency.to_csv(
                    results_dir / f"{patient_id}_onset_consistency.tsv", sep="\t", index=False,
                )

            # Save hub consistency
            if not reproducibility_result.hub_consistency.empty:
                reproducibility_result.hub_consistency.to_csv(
                    results_dir / f"{patient_id}_hub_consistency.tsv", sep="\t", index=False,
                )

            score = reproducibility_result.summary.get("overall_reproducibility_score", float("nan"))
            print(f"  -> Overall reproducibility score: {score:.3f}")
            print(f"  -> Recruitment order correlation: "
                  f"{reproducibility_result.recruitment_order_correlation:.3f}")
        elif len(seizure_results_list) == 1:
            print(f"  -> Only 1 seizure analyzed; need >= 2 for reproducibility")
        else:
            print(f"  -> No seizures successfully analyzed")

        print(f"  -> Per-seizure results saved")
    except Exception as e:
        print(f"  -> Per-seizure analysis skipped: {e}")

    # ---- Step 15: Atlas Overlay & Verification ----
    print("\n[15/16] Generating atlas overlay and verifying nucleus assignments...")
    try:
        # 3D interactive atlas overlay
        plot_atlas_overlay(
            contacts,
            patient_id=patient_id,
            save_path=figures_dir / f"{patient_id}_atlas_overlay.html",
        )
        print(f"  -> Atlas overlay (3D) saved")

        # 2D slice panels
        plot_atlas_2d_slices(
            contacts,
            patient_id=patient_id,
            save_path=figures_dir / f"{patient_id}_atlas_2d_slices.png",
        )
        plt.close("all")
        print(f"  -> Atlas 2D slices saved")

        # Verify nucleus assignments
        verification_df = verify_nucleus_assignment(contacts)
        if not verification_df.empty:
            verification_df.to_csv(
                results_dir / f"{patient_id}_nucleus_verification.tsv", sep="\t", index=False,
            )
            n_match = verification_df["match"].sum()
            n_total = len(verification_df)
            n_mismatch = n_total - n_match
            print(f"  -> Nucleus verification: {n_match}/{n_total} match, "
                  f"{n_mismatch} mismatched")
            if n_mismatch > 0:
                mismatched = verification_df[~verification_df["match"]]
                for _, row in mismatched.iterrows():
                    print(f"     {row['contact']}: labeled={row['labeled_nucleus']}, "
                          f"closest={row['closest_nucleus']} (dist={row['distance']:.1f}mm)")
        else:
            print(f"  -> No thalamic contacts to verify")
    except Exception as e:
        print(f"  -> Atlas overlay skipped: {e}")

    # ---- Step 16: Clinical Report ----
    print("\n[16/16] Generating clinical PDF report...")
    try:
        # Determine hub nuclei from dynamic hub analysis
        hub_nuclei_for_report = []
        if not hub_df.empty:
            hub_nuclei_for_report = sorted(
                hub_df[
                    (hub_df["tissue_type"] == "thalamus") & (hub_df["is_hub"])
                ]["roi"].unique().tolist()
            )

        # Get thalamic latencies from bootstrap CIs or onsets
        thalamic_latencies_report: dict[str, float] = {}
        if latency_cis:
            for nuc, ci in latency_cis.items():
                thalamic_latencies_report[nuc] = ci.estimate
        else:
            # Fallback: compute from onsets_df
            sustained = onsets_df[onsets_df["sustained"]]
            for nuc in ["ANT", "PuM", "CM", "MD"]:
                nuc_chs = bp_roi_mapping.get(nuc, [])
                nuc_onsets = sustained[sustained["channel"].isin(nuc_chs)]["onset_time"]
                if not nuc_onsets.empty:
                    thalamic_latencies_report[nuc] = float(nuc_onsets.median())

        # Determine HFO rates for report
        ripple_rate_soz = None
        ripple_rate_nonsoz = None
        if hfo_result is not None and hfo_result.soz_enrichment:
            ripple_rate_soz = hfo_result.soz_enrichment.get("ripple_soz_mean", None)
            ripple_rate_nonsoz = hfo_result.soz_enrichment.get("ripple_non_soz_mean", None)

        # Count significant tests (use FDR-corrected if available)
        n_sig_for_report = 0
        n_total_for_report = 0
        if stats_rows:
            n_total_for_report = len(stats_rows)
            if "fdr_significant" in stats_rows[0]:
                n_sig_for_report = sum(1 for r in stats_rows if r.get("fdr_significant", False))
            else:
                n_sig_for_report = sum(1 for r in stats_rows if r.get("significant", False))

        report_data = ClinicalReportData(
            patient_id=patient_id,
            n_seizures=len(seizures),
            n_channels=len(result.raw.ch_names),
            n_channels_after_preproc=len(clean_raw.ch_names),
            bad_channels=preproc_result.bad_channel_report.all_bad or [],
            recording_duration_sec=float(result.raw.times[-1]),
            n_channels_with_onset=len(onsets_df[onsets_df["sustained"]]),
            thalamic_latencies=thalamic_latencies_report,
            recruitment_sequence=recruitment.recruitment_sequence if recruitment else [],
            earliest_cortical=recruitment.earliest_cortical if recruitment else None,
            earliest_thalamic=recruitment.earliest_thalamic if recruitment else None,
            n_significant_tests=n_sig_for_report,
            n_total_tests=n_total_for_report,
            hub_nuclei=hub_nuclei_for_report,
            ripple_rate_soz=ripple_rate_soz,
            ripple_rate_nonsoz=ripple_rate_nonsoz,
            thalamic_features=thal_features.features if thal_features else None,
        )

        pdf_path = generate_clinical_report(
            report_data,
            figures_dir=figures_dir,
            save_path=results_dir / f"{patient_id}_clinical_report.pdf",
        )
        plt.close("all")
        print(f"  -> Clinical report saved: {pdf_path}")
    except Exception as e:
        print(f"  -> Clinical report generation failed: {e}")

    # ---- Summary ----
    print(f"\n{'='*60}")
    print(f"  Pipeline complete! (16 steps)")
    print(f"  Figures: {figures_dir}")
    print(f"  Results: {results_dir}")
    print(f"{'='*60}")

    # List generated files
    print(f"\nGenerated files:")
    for f in sorted(figures_dir.glob(f"{patient_id}_*")):
        print(f"  {f.name}")
    for f in sorted(results_dir.glob(f"{patient_id}_*")):
        print(f"  {f.name}")

    return result, dynamic_df, onsets_df, bp_roi_mapping


def main():
    parser = argparse.ArgumentParser(description="Run thalamo-cortical SEEG pipeline")
    parser.add_argument("--patient", default="P01", help="Patient ID")
    parser.add_argument("--config", default="config/base.yaml", help="Config YAML path")
    args = parser.parse_args()

    run_pipeline(args.patient, args.config)


if __name__ == "__main__":
    main()
