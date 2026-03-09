"""Group-level analysis across multiple synthetic patients.

Generates multiple patients with varying clinical profiles,
runs individual pipelines, then aggregates results for
publishable group statistics and figures.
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
from src.simulation.synthetic import SyntheticPatientSpec
from src.stats.outcome import ThalamicFeatures, build_outcome_model
from src.stats.permutation import apply_fdr_correction
from src.viz.recruitment_plots import plot_feature_importance
from scripts.run_full_pipeline import run_pipeline


# ---------------------------------------------------------------------------
# Patient cohort definitions
# ---------------------------------------------------------------------------

PATIENT_COHORT = [
    SyntheticPatientSpec(
        patient_id="P01", age=32, sex="F",
        epilepsy_type="left_mesial_temporal", lesion_type="MTS",
        epilepsy_duration=15, engel_class="II", dbs_target="ANT",
        n_seizures=3,
    ),
    SyntheticPatientSpec(
        patient_id="P02", age=28, sex="M",
        epilepsy_type="left_mesial_temporal", lesion_type="MTS",
        epilepsy_duration=8, engel_class="I", dbs_target="ANT",
        n_seizures=2,
    ),
    SyntheticPatientSpec(
        patient_id="P03", age=41, sex="F",
        epilepsy_type="left_mesial_temporal", lesion_type="FCD",
        epilepsy_duration=22, engel_class="III", dbs_target="ANT",
        n_seizures=4,
    ),
    SyntheticPatientSpec(
        patient_id="P04", age=25, sex="M",
        epilepsy_type="left_mesial_temporal", lesion_type="MTS",
        epilepsy_duration=5, engel_class="I", dbs_target="CM",
        n_seizures=2,
    ),
    SyntheticPatientSpec(
        patient_id="P05", age=36, sex="F",
        epilepsy_type="left_mesial_temporal", lesion_type="tumor",
        epilepsy_duration=12, engel_class="IV", dbs_target="ANT",
        n_seizures=3,
    ),
]


# ---------------------------------------------------------------------------
# Group analysis functions
# ---------------------------------------------------------------------------

def aggregate_onset_latencies(results_dir: Path, patients: list[str]) -> pd.DataFrame:
    """Collect gamma onset data across patients."""
    all_onsets = []
    for pid in patients:
        path = results_dir / f"{pid}_gamma_onsets.tsv"
        if path.exists():
            df = pd.read_csv(path, sep="\t")
            df["patient_id"] = pid
            all_onsets.append(df)

    if not all_onsets:
        return pd.DataFrame()
    return pd.concat(all_onsets, ignore_index=True)


def aggregate_network_metrics(results_dir: Path, patients: list[str]) -> pd.DataFrame:
    """Collect network metrics across patients."""
    all_metrics = []
    for pid in patients:
        path = results_dir / f"{pid}_network_metrics.tsv"
        if path.exists():
            df = pd.read_csv(path, sep="\t")
            df["patient_id"] = pid
            all_metrics.append(df)

    if not all_metrics:
        return pd.DataFrame()
    return pd.concat(all_metrics, ignore_index=True)


def aggregate_thalamic_features(
    results_dir: Path,
    patients: list[str],
    cohort: list[SyntheticPatientSpec],
) -> list[ThalamicFeatures]:
    """Collect per-patient thalamic features for outcome modelling."""
    spec_map = {s.patient_id: s for s in cohort}
    features_list: list[ThalamicFeatures] = []
    for pid in patients:
        path = results_dir / f"{pid}_thalamic_features.tsv"
        if not path.exists():
            continue
        df = pd.read_csv(path, sep="\t")
        if df.empty:
            continue
        row = df.iloc[0]
        feat_dict: dict[str, float] = {}
        skip_cols = {"patient_id", "engel_class"}
        for col in df.columns:
            if col not in skip_cols:
                feat_dict[col] = float(row[col])
        engel = str(row.get("engel_class", spec_map.get(pid, SyntheticPatientSpec()).engel_class))
        features_list.append(ThalamicFeatures(
            patient_id=pid,
            features=feat_dict,
            engel_class=engel,
            ilae_class="",
        ))
    return features_list


def aggregate_permutation_results(results_dir: Path, patients: list[str]) -> pd.DataFrame:
    """Collect permutation test results across patients."""
    all_stats = []
    for pid in patients:
        path = results_dir / f"{pid}_permutation_tests.tsv"
        if path.exists():
            df = pd.read_csv(path, sep="\t")
            df["patient_id"] = pid
            all_stats.append(df)

    if not all_stats:
        return pd.DataFrame()
    return pd.concat(all_stats, ignore_index=True)


def aggregate_hfo_rates(results_dir: Path, patients: list[str]) -> pd.DataFrame:
    """Collect HFO rate data across patients."""
    all_hfo = []
    for pid in patients:
        path = results_dir / f"{pid}_hfo_rates.tsv"
        if path.exists():
            df = pd.read_csv(path, sep="\t")
            df["patient_id"] = pid
            all_hfo.append(df)

    if not all_hfo:
        return pd.DataFrame()
    return pd.concat(all_hfo, ignore_index=True)


# ---------------------------------------------------------------------------
# Group-level figures
# ---------------------------------------------------------------------------

NUCLEUS_COLORS = {
    "ANT": "#e74c3c",
    "PuM": "#e67e22",
    "CM": "#f1c40f",
    "MD": "#9b59b6",
}

ENGEL_COLORS = {
    "I": "#2ecc71",
    "II": "#f39c12",
    "III": "#e74c3c",
    "IV": "#8e44ad",
}


def plot_group_onset_latencies(
    group_onsets: pd.DataFrame,
    save_path: Path,
) -> None:
    """Box plots of gamma onset times across patients, stratified by ROI."""
    sustained = group_onsets[group_onsets["sustained"] == True].copy()  # noqa: E712
    if sustained.empty:
        return

    # Infer ROI from channel name
    def _get_roi(ch: str) -> str:
        prefix = ch.split("-")[0] if "-" in ch else ch
        prefix_letters = "".join(filter(str.isalpha, prefix))
        roi_map = {
            "LH": "Hippocampus", "LA": "Amygdala", "LT": "Temporal",
            "LF": "Frontal", "LI": "Insula", "LP": "Parietal",
            "ANT": "ANT", "PuM": "PuM", "CM": "CM", "MD": "MD",
        }
        return roi_map.get(prefix_letters, "Other")

    sustained["roi"] = sustained["channel"].apply(_get_roi)

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.set_facecolor("#0a0a23")
    fig.set_facecolor("#0a0a23")

    rois_order = ["Hippocampus", "Amygdala", "Temporal", "Frontal", "Insula", "Parietal",
                  "ANT", "PuM", "CM", "MD"]
    rois_present = [r for r in rois_order if r in sustained["roi"].values]

    bp_data = [sustained[sustained["roi"] == r]["onset_time"].dropna().values for r in rois_present]
    bp = ax.boxplot(
        bp_data, tick_labels=rois_present, patch_artist=True,
        medianprops=dict(color="white", linewidth=2),
        whiskerprops=dict(color="white"),
        capprops=dict(color="white"),
        flierprops=dict(markeredgecolor="white", markersize=4),
    )

    thal_rois = {"ANT", "PuM", "CM", "MD"}
    for patch, roi in zip(bp["boxes"], rois_present):
        if roi in thal_rois:
            patch.set_facecolor(NUCLEUS_COLORS.get(roi, "#e74c3c"))
            patch.set_alpha(0.7)
        else:
            patch.set_facecolor("#3498db")
            patch.set_alpha(0.5)

    ax.set_ylabel("Onset Time (s)", fontsize=12, color="white")
    ax.set_title("Gamma Onset Timing Across Patients by Region", fontsize=14, color="white")
    ax.tick_params(colors="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("white")
    ax.spines["left"].set_color("white")

    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_group_network_strength(
    group_metrics: pd.DataFrame,
    save_path: Path,
    group_stats: pd.DataFrame | None = None,
) -> None:
    """Violin plots of thalamic node strength with error bars and significance stars."""
    thal = group_metrics[
        (group_metrics["roi"].isin(["ANT", "PuM", "CM", "MD"]))
        & (group_metrics["metric"] == "node_strength")
    ].copy()

    if thal.empty:
        return

    # Assign seizure stages based on time quartiles within each patient
    stages_list = []
    for pid, group in thal.groupby("patient_id"):
        times = sorted(group["time"].unique())
        n = len(times)
        stage_size = max(1, n // 4)
        labels = ["Pre-onset", "Onset", "Propagation", "Termination"]
        stage_map = {}
        for i, label in enumerate(labels):
            for t in times[i * stage_size: min((i + 1) * stage_size, n)]:
                stage_map[t] = label
        g = group.copy()
        g["stage"] = g["time"].map(stage_map)
        stages_list.append(g)
    thal = pd.concat(stages_list, ignore_index=True)
    thal = thal.dropna(subset=["stage"])

    fig, axes = plt.subplots(1, 4, figsize=(20, 6), sharey=True)
    fig.set_facecolor("#0a0a23")

    stages = ["Pre-onset", "Onset", "Propagation", "Termination"]
    nuclei = ["ANT", "PuM", "CM", "MD"]

    for ax_idx, stage in enumerate(stages):
        ax = axes[ax_idx]
        ax.set_facecolor("#0a0a23")
        stage_data = thal[thal["stage"] == stage]

        bp_data = [stage_data[stage_data["roi"] == n]["value"].values for n in nuclei]
        if any(len(d) > 0 for d in bp_data):
            parts = ax.violinplot(
                [d for d in bp_data if len(d) > 0],
                positions=[i for i, d in enumerate(bp_data) if len(d) > 0],
                showmeans=True, showmedians=True,
            )
            for i, (body, nuc) in enumerate(zip(parts.get("bodies", []), [n for n, d in zip(nuclei, bp_data) if len(d) > 0])):
                body.set_facecolor(NUCLEUS_COLORS.get(nuc, "gray"))
                body.set_alpha(0.7)

            # Add error bars (mean +/- SEM)
            for i, (d, nuc) in enumerate(zip(bp_data, nuclei)):
                if len(d) > 0:
                    mean_val = np.mean(d)
                    sem_val = np.std(d) / np.sqrt(len(d)) if len(d) > 1 else 0
                    ax.errorbar(i, mean_val, yerr=sem_val,
                                fmt='_', color='white', capsize=4, capthick=1.5,
                                linewidth=1.5, zorder=10)

        ax.set_xticks(range(len(nuclei)))
        ax.set_xticklabels(nuclei, color="white", fontsize=10)
        ax.set_title(stage, fontsize=12, color="white")
        ax.tick_params(colors="white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_color("white")
        ax.spines["left"].set_color("white")

    # Add significance stars if stats available
    if group_stats is not None and not group_stats.empty:
        sig_tests = group_stats[
            (group_stats["metric"] == "node_strength")
            & (group_stats["significant"] == True)  # noqa: E712
        ]
        if not sig_tests.empty:
            axes[1].annotate("*", xy=(0.5, 1.02), xycoords="axes fraction",
                             ha="center", fontsize=16, color="#f1c40f",
                             fontweight="bold")

    axes[0].set_ylabel("Node Strength", fontsize=12, color="white")
    fig.suptitle("Thalamic Node Strength by Seizure Stage (All Patients)",
                 fontsize=14, color="white", y=1.02)

    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_clinical_correlation(
    group_metrics: pd.DataFrame,
    cohort: list[SyntheticPatientSpec],
    save_path: Path,
) -> None:
    """Scatter: mean thalamic hub strength vs epilepsy duration, colored by Engel class."""
    if group_metrics.empty:
        return

    # Compute mean thalamic strength per patient
    thal = group_metrics[
        (group_metrics["roi"].isin(["ANT", "PuM", "CM", "MD"]))
        & (group_metrics["metric"] == "node_strength")
    ]

    patient_strength = thal.groupby("patient_id")["value"].mean().reset_index()
    patient_strength.columns = ["patient_id", "mean_thal_strength"]

    # Merge with clinical data
    clinical = pd.DataFrame([
        {
            "patient_id": s.patient_id,
            "epilepsy_duration": s.epilepsy_duration,
            "engel_class": s.engel_class,
            "age": s.age,
        }
        for s in cohort
    ])

    merged = patient_strength.merge(clinical, on="patient_id")
    if merged.empty:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.set_facecolor("#0a0a23")

    for ax in (ax1, ax2):
        ax.set_facecolor("#0a0a23")
        ax.tick_params(colors="white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_color("white")
        ax.spines["left"].set_color("white")

    # Plot 1: Strength vs epilepsy duration
    for _, row in merged.iterrows():
        color = ENGEL_COLORS.get(row["engel_class"], "gray")
        ax1.scatter(
            row["epilepsy_duration"], row["mean_thal_strength"],
            c=color, s=150, edgecolors="white", linewidth=1.5, zorder=5,
        )
        ax1.annotate(
            row["patient_id"], (row["epilepsy_duration"], row["mean_thal_strength"]),
            textcoords="offset points", xytext=(8, 5), fontsize=9, color="white",
        )

    ax1.set_xlabel("Epilepsy Duration (years)", fontsize=12, color="white")
    ax1.set_ylabel("Mean Thalamic Node Strength", fontsize=12, color="white")
    ax1.set_title("Thalamic Hub Strength vs Disease Duration", fontsize=13, color="white")

    # Plot 2: Strength by Engel class
    engel_classes = sorted(merged["engel_class"].unique())
    bp_data = [merged[merged["engel_class"] == ec]["mean_thal_strength"].values for ec in engel_classes]

    for i, (ec, data) in enumerate(zip(engel_classes, bp_data)):
        color = ENGEL_COLORS.get(ec, "gray")
        ax2.bar(i, np.mean(data) if len(data) > 0 else 0, color=color, alpha=0.7,
                edgecolor="white", linewidth=1.5, label=f"Engel {ec}")
        if len(data) > 0:
            for val in data:
                ax2.scatter(i, val, c=color, s=80, edgecolors="white", linewidth=1, zorder=5)

    ax2.set_xticks(range(len(engel_classes)))
    ax2.set_xticklabels([f"Engel {ec}" for ec in engel_classes], color="white")
    ax2.set_ylabel("Mean Thalamic Node Strength", fontsize=12, color="white")
    ax2.set_title("Thalamic Strength by Surgical Outcome", fontsize=13, color="white")

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=ENGEL_COLORS[ec], label=f"Engel {ec}")
        for ec in sorted(ENGEL_COLORS.keys()) if ec in engel_classes
    ]
    ax2.legend(handles=legend_elements, facecolor="#0a0a23", edgecolor="white", labelcolor="white")

    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_group_summary_table(
    group_stats: pd.DataFrame,
    save_path: Path,
) -> None:
    """Summary table figure of permutation test results."""
    if group_stats.empty:
        return

    # Aggregate across patients
    summary = group_stats.groupby(["roi", "metric", "comparison"]).agg(
        n_patients=("patient_id", "nunique"),
        n_significant=("significant", "sum"),
        mean_p=("p_value", "mean"),
        mean_diff=("observed_diff", "mean"),
    ).reset_index()

    summary["pct_significant"] = (summary["n_significant"] / summary["n_patients"] * 100).round(1)

    fig, ax = plt.subplots(figsize=(16, max(4, len(summary) * 0.4 + 2)))
    fig.set_facecolor("#0a0a23")
    ax.set_facecolor("#0a0a23")
    ax.axis("off")

    cols = ["ROI", "Metric", "Comparison", "N", "Sig", "% Sig", "Mean p", "Mean diff"]
    cell_text = []
    cell_colors = []
    for _, row in summary.iterrows():
        cell_text.append([
            row["roi"],
            row["metric"].replace("_", " "),
            row["comparison"],
            str(int(row["n_patients"])),
            str(int(row["n_significant"])),
            f"{row['pct_significant']:.0f}%",
            f"{row['mean_p']:.3f}",
            f"{row['mean_diff']:.4f}",
        ])
        # Color by significance
        if row["pct_significant"] >= 80:
            cell_colors.append(["#1a472a"] * len(cols))
        elif row["pct_significant"] >= 50:
            cell_colors.append(["#4a3000"] * len(cols))
        else:
            cell_colors.append(["#1a1a3a"] * len(cols))

    table = ax.table(
        cellText=cell_text,
        colLabels=cols,
        cellColours=cell_colors,
        colColours=["#2c2c54"] * len(cols),
        loc="center",
        cellLoc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_text_props(color="white")
        if row == 0:
            cell.set_text_props(fontweight="bold", color="white")

    ax.set_title("Group-Level Permutation Test Summary",
                 fontsize=14, color="white", pad=20)

    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_group_analysis(config_path: str, patients: list[SyntheticPatientSpec] | None = None) -> None:
    if patients is None:
        patients = PATIENT_COHORT

    config = PipelineConfig.from_yaml(config_path)
    results_dir = config.get_path("results")
    figures_dir = config.get_path("figures")
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  GROUP-LEVEL THALAMO-CORTICAL ANALYSIS")
    print(f"  Patients: {len(patients)}")
    print("=" * 60)

    # ---- Run individual pipelines ----
    patient_ids = []
    for spec in patients:
        print(f"\n{'~'*60}")
        print(f"  Processing {spec.patient_id}...")
        print(f"{'~'*60}")
        try:
            run_pipeline(spec.patient_id, config_path, spec=spec)
            patient_ids.append(spec.patient_id)
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()

    if not patient_ids:
        print("No patients completed successfully.")
        return

    # ---- Aggregate results ----
    print(f"\n{'='*60}")
    print("  AGGREGATING GROUP RESULTS")
    print(f"{'='*60}")

    group_onsets = aggregate_onset_latencies(results_dir, patient_ids)
    group_metrics = aggregate_network_metrics(results_dir, patient_ids)
    group_stats = aggregate_permutation_results(results_dir, patient_ids)

    # Save aggregated tables
    if not group_onsets.empty:
        group_onsets.to_csv(results_dir / "group_gamma_onsets.tsv", sep="\t", index=False)
        sustained = group_onsets[group_onsets["sustained"] == True]  # noqa: E712
        print(f"  -> Total channels with sustained onset: {len(sustained)}/{len(group_onsets)}")

    if not group_metrics.empty:
        group_metrics.to_csv(results_dir / "group_network_metrics.tsv", sep="\t", index=False)
        print(f"  -> Network metrics: {len(group_metrics)} rows across {len(patient_ids)} patients")

    if not group_stats.empty:
        group_stats.to_csv(results_dir / "group_permutation_tests.tsv", sep="\t", index=False)
        print(f"  -> Permutation tests: {len(group_stats)} comparisons")

    # ---- FDR correction on group-level permutation results ----
    if not group_stats.empty and "p_value" in group_stats.columns:
        print("\n  Applying FDR correction to group-level permutation tests...")
        p_values = group_stats["p_value"].tolist()
        rejected, corrected_p = apply_fdr_correction(p_values)
        group_stats["p_value_fdr"] = corrected_p
        group_stats["fdr_significant"] = rejected
        n_orig_sig = group_stats["significant"].sum() if "significant" in group_stats.columns else 0
        n_fdr_sig = rejected.sum()
        group_stats.to_csv(results_dir / "group_permutation_tests.tsv", sep="\t", index=False)
        print(f"  -> Original significant: {n_orig_sig}/{len(group_stats)}")
        print(f"  -> FDR-corrected significant: {n_fdr_sig}/{len(group_stats)}")

    # ---- Group-level HFO rate comparison ----
    group_hfo = aggregate_hfo_rates(results_dir, patient_ids)
    if not group_hfo.empty:
        group_hfo.to_csv(results_dir / "group_hfo_rates.tsv", sep="\t", index=False)
        print(f"\n  HFO rate comparison across {group_hfo['patient_id'].nunique()} patients:")

        # Summarize by ROI
        roi_summary = group_hfo.groupby("roi").agg(
            mean_ripple_rate=("ripple_rate", "mean"),
            mean_fr_rate=("fast_ripple_rate", "mean"),
            mean_total_rate=("total_rate", "mean"),
            n_channels=("channel", "count"),
        ).reset_index()
        roi_summary.to_csv(results_dir / "group_hfo_roi_summary.tsv", sep="\t", index=False)

        # Print top ROIs by total HFO rate
        roi_summary_sorted = roi_summary.sort_values("mean_total_rate", ascending=False)
        for _, row in roi_summary_sorted.head(5).iterrows():
            print(f"  -> {row['roi']}: ripple={row['mean_ripple_rate']:.2f}/min, "
                  f"fast_ripple={row['mean_fr_rate']:.2f}/min "
                  f"(n={int(row['n_channels'])} channels)")
    else:
        print("\n  No HFO data available across patients.")

    # ---- Group-level figures ----
    print("\n  Generating group figures...")

    if not group_onsets.empty:
        plot_group_onset_latencies(group_onsets, figures_dir / "group_onset_latencies.png")
        print("  -> Group onset latency box plots saved")

    if not group_metrics.empty:
        plot_group_network_strength(
            group_metrics, figures_dir / "group_network_strength.png",
            group_stats=group_stats,
        )
        print("  -> Group network strength violin plots saved")

    if not group_metrics.empty:
        plot_clinical_correlation(group_metrics, patients, figures_dir / "group_clinical_correlation.png")
        print("  -> Clinical correlation plots saved")

    if not group_stats.empty:
        plot_group_summary_table(group_stats, figures_dir / "group_stats_summary.png")
        print("  -> Group statistics summary table saved")

    # ---- Outcome model ----
    print("\n  Building outcome prediction model...")
    features_list = aggregate_thalamic_features(results_dir, patient_ids, patients)
    if len(features_list) >= 2:
        outcome_result = build_outcome_model(features_list)

        # Save feature importance
        if not outcome_result.feature_importance.empty:
            outcome_result.feature_importance.to_csv(
                results_dir / "group_feature_importance.tsv", sep="\t", index=False,
            )
            plot_feature_importance(
                outcome_result.feature_importance,
                save_path=figures_dir / "group_feature_importance.png",
            )
            plt.close("all")
            print(f"  -> Feature importance saved ({len(outcome_result.feature_importance)} features)")

        # Save feature matrix
        if not outcome_result.feature_matrix.empty:
            outcome_result.feature_matrix.to_csv(
                results_dir / "group_feature_matrix.tsv", sep="\t",
            )

        if outcome_result.auc_roc is not None:
            print(f"  -> Outcome model AUC-ROC: {outcome_result.auc_roc:.3f}")
        else:
            print("  -> Outcome model fit (no AUC — small cohort or single class)")

        if outcome_result.coefficients:
            print("  -> Top features:")
            sorted_feats = sorted(
                outcome_result.coefficients.items(),
                key=lambda x: abs(x[1]), reverse=True,
            )
            for name, coef in sorted_feats[:5]:
                direction = "+" if coef > 0 else "-"
                print(f"     {direction} {name}: {coef:.3f}")
    else:
        print("  -> Skipping outcome model (need >= 2 patients with features)")

    # ---- Final summary ----
    print(f"\n{'='*60}")
    print(f"  GROUP ANALYSIS COMPLETE")
    print(f"  {len(patient_ids)} patients processed successfully")
    print(f"  Figures: {figures_dir}")
    print(f"  Results: {results_dir}")
    print(f"{'='*60}")

    print(f"\nGroup files:")
    for f in sorted(results_dir.glob("group_*")):
        print(f"  {f.name}")
    for f in sorted(figures_dir.glob("group_*")):
        print(f"  {f.name}")


def main():
    parser = argparse.ArgumentParser(description="Run group-level thalamo-cortical analysis")
    parser.add_argument("--config", default="config/base.yaml", help="Config YAML path")
    parser.add_argument("--n-patients", type=int, default=5, help="Number of patients (1-5)")
    args = parser.parse_args()

    cohort = PATIENT_COHORT[:args.n_patients]
    run_group_analysis(args.config, cohort)


if __name__ == "__main__":
    main()
