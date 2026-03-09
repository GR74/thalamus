"""Network graph visualizations: circular, spring, metric evolution, radar."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns

from src.network.metrics import GraphMetrics


# Color scheme for tissue types
TISSUE_COLORS = {
    "thalamus": "#e74c3c",
    "cortex": "#3498db",
    "hippocampus": "#2ecc71",
    "unknown": "#95a5a6",
}

NUCLEUS_COLORS = {
    "ANT": "#e74c3c",
    "PuM": "#e67e22",
    "CM": "#f1c40f",
    "MD": "#9b59b6",
}


def plot_graph_circular(
    G: nx.Graph,
    metrics: GraphMetrics,
    size_by: str = "betweenness",
    title: str = "Thalamo-Cortical Network",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Circular layout with nodes colored by tissue type, sized by centrality."""
    if G.number_of_nodes() == 0:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "Empty graph", ha="center", va="center")
        return fig

    # Sort nodes: cortex first, then thalamus
    nodes = sorted(G.nodes(), key=lambda n: (
        0 if G.nodes[n].get("tissue_type") == "cortex" else
        1 if G.nodes[n].get("tissue_type") == "hippocampus" else 2
    ))

    pos = nx.circular_layout(G, scale=2)

    # Node sizes from metric
    size_dict = getattr(metrics, size_by, {})
    sizes = [max(300, 3000 * size_dict.get(n, 0.1)) for n in G.nodes()]

    # Node colors
    colors = [
        NUCLEUS_COLORS.get(n, TISSUE_COLORS.get(
            G.nodes[n].get("tissue_type", "unknown"), "#95a5a6"
        ))
        for n in G.nodes()
    ]

    # Edge widths
    edges = G.edges(data=True)
    edge_widths = [d.get("weight", 0.1) * 5 for _, _, d in edges]

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_facecolor("#0a0a23")
    fig.set_facecolor("#0a0a23")

    nx.draw_networkx_edges(
        G, pos, ax=ax,
        width=edge_widths,
        alpha=0.4,
        edge_color="white",
    )
    nx.draw_networkx_nodes(
        G, pos, ax=ax,
        node_size=sizes,
        node_color=colors,
        edgecolors="white",
        linewidths=1.5,
        alpha=0.9,
    )
    nx.draw_networkx_labels(
        G, pos, ax=ax,
        font_size=9,
        font_color="white",
        font_weight="bold",
    )

    ax.set_title(title, fontsize=14, color="white", pad=20)
    ax.axis("off")

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=TISSUE_COLORS["cortex"], label="Cortex"),
        Patch(facecolor=TISSUE_COLORS["thalamus"], label="Thalamus"),
        Patch(facecolor=TISSUE_COLORS["hippocampus"], label="Hippocampus"),
    ]
    ax.legend(
        handles=legend_elements, loc="lower right",
        facecolor="#0a0a23", edgecolor="white", labelcolor="white",
    )

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    return fig


def plot_graph_spring(
    G: nx.Graph,
    metrics: GraphMetrics,
    size_by: str = "node_strength",
    title: str = "Network — Spring Layout",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Force-directed layout. Color = tissue, size = centrality."""
    if G.number_of_nodes() == 0:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "Empty graph", ha="center", va="center")
        return fig

    pos = nx.spring_layout(G, weight="weight", seed=42, k=2)

    size_dict = getattr(metrics, size_by, {})
    max_val = max(size_dict.values()) if size_dict else 1
    sizes = [max(200, 2000 * size_dict.get(n, 0) / max(max_val, 1e-10)) for n in G.nodes()]

    colors = [
        NUCLEUS_COLORS.get(n, TISSUE_COLORS.get(
            G.nodes[n].get("tissue_type", "unknown"), "#95a5a6"
        ))
        for n in G.nodes()
    ]

    edges = G.edges(data=True)
    edge_widths = [d.get("weight", 0.1) * 5 for _, _, d in edges]

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_facecolor("#0a0a23")
    fig.set_facecolor("#0a0a23")

    nx.draw_networkx_edges(G, pos, ax=ax, width=edge_widths, alpha=0.3, edge_color="white")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=sizes, node_color=colors,
                           edgecolors="white", linewidths=1.5, alpha=0.9)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=9, font_color="white", font_weight="bold")

    ax.set_title(title, fontsize=14, color="white", pad=20)
    ax.axis("off")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    return fig


def plot_metric_evolution(
    dynamic_metrics: pd.DataFrame,
    metric: str = "node_strength",
    rois: list[str] | None = None,
    seizure_onset: float = 0.0,
    save_path: str | Path | None = None,
) -> go.Figure:
    """Line plot of a metric evolving over seizure stages."""
    df = dynamic_metrics[dynamic_metrics["metric"] == metric].copy()
    df = df[df["roi"] != "_global_"]

    if rois is not None:
        df = df[df["roi"].isin(rois)]

    fig = go.Figure()
    for roi in df["roi"].unique():
        roi_data = df[df["roi"] == roi].sort_values("time")
        tissue = roi_data["tissue_type"].iloc[0] if len(roi_data) > 0 else "unknown"
        color = NUCLEUS_COLORS.get(roi, TISSUE_COLORS.get(tissue, "#95a5a6"))

        fig.add_trace(go.Scatter(
            x=roi_data["time"],
            y=roi_data["value"],
            mode="lines+markers",
            name=roi,
            line=dict(width=2, color=color),
            marker=dict(size=6),
        ))

    fig.add_vline(x=seizure_onset, line=dict(color="red", dash="dash", width=2))

    fig.update_layout(
        title=f"{metric.replace('_', ' ').title()} Evolution Across Seizure",
        xaxis_title="Time (s)",
        yaxis_title=metric.replace("_", " ").title(),
        template="plotly_dark",
        width=1000,
        height=500,
    )

    if save_path:
        fig.write_html(str(save_path))
    return fig


def plot_hub_comparison(
    dynamic_metrics: pd.DataFrame,
    metric: str = "node_strength",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Bar chart comparing thalamic nuclei across seizure stages."""
    thal_nuclei = ["ANT", "PuM", "CM", "MD"]
    df = dynamic_metrics[
        (dynamic_metrics["metric"] == metric)
        & (dynamic_metrics["roi"].isin(thal_nuclei))
    ].copy()

    if df.empty:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No thalamic data", ha="center", va="center")
        return fig

    # Create stage labels from time windows
    times = sorted(df["time"].unique())
    n_stages = min(4, len(times))
    stage_size = max(1, len(times) // n_stages)
    stage_labels = ["Pre-onset", "Onset", "Propagation", "Termination"][:n_stages]

    df["stage"] = pd.cut(
        df["time"], bins=n_stages, labels=stage_labels[:n_stages],
    )

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_facecolor("#0a0a23")
    fig.set_facecolor("#0a0a23")

    pivot = df.groupby(["stage", "roi"], observed=False)["value"].mean().reset_index()
    pivot_wide = pivot.pivot(index="stage", columns="roi", values="value")

    bar_width = 0.2
    x = np.arange(len(pivot_wide.index))

    for i, nuc in enumerate(thal_nuclei):
        if nuc in pivot_wide.columns:
            ax.bar(
                x + i * bar_width,
                pivot_wide[nuc],
                bar_width,
                label=nuc,
                color=NUCLEUS_COLORS.get(nuc, "gray"),
                alpha=0.85,
            )

    ax.set_xticks(x + bar_width * 1.5)
    ax.set_xticklabels(pivot_wide.index, color="white")
    ax.set_ylabel(metric.replace("_", " ").title(), fontsize=12, color="white")
    ax.set_title(f"Thalamic {metric.replace('_', ' ').title()} by Seizure Stage",
                 fontsize=14, color="white")
    ax.tick_params(colors="white")
    ax.legend(facecolor="#0a0a23", edgecolor="white", labelcolor="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("white")
    ax.spines["left"].set_color("white")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    return fig


def plot_thalamic_fingerprint(
    dynamic_metrics: pd.DataFrame,
    seizure_onset: float | None = None,
    seizure_end: float | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Radar chart showing thalamic nucleus 'fingerprints' across seizure stages.

    6 axes: strength, betweenness, eigenvector, clustering, participation.
    Multiple fills per nucleus for each seizure stage.
    """
    nuclei = ["ANT", "PuM", "CM", "MD"]
    radar_metrics = ["node_strength", "betweenness", "eigenvector",
                     "clustering", "participation_coef"]
    metric_labels = ["Strength", "Betweenness", "Eigenvector",
                     "Clustering", "Participation"]
    n_metrics = len(radar_metrics)

    times = sorted(dynamic_metrics["time"].unique())
    if seizure_onset is not None and seizure_end is not None:
        sz_dur = seizure_end - seizure_onset
        def _stage(t):
            if t < seizure_onset:
                return "Pre-onset"
            rel = (t - seizure_onset) / sz_dur
            if rel < 0.2:
                return "Onset"
            elif rel < 0.8:
                return "Propagation"
            return "Termination"
    else:
        n = len(times)
        s = max(1, n // 4)
        def _stage(t):
            idx = times.index(t) if t in times else 0
            labels = ["Pre-onset", "Onset", "Propagation", "Termination"]
            return labels[min(idx // s, 3)]

    df = dynamic_metrics.copy()
    df["stage"] = df["time"].apply(_stage)

    stage_colors = {
        "Pre-onset": "#3498db",
        "Onset": "#e74c3c",
        "Propagation": "#f39c12",
        "Termination": "#2ecc71",
    }

    fig, axes = plt.subplots(1, len(nuclei), figsize=(5 * len(nuclei), 5),
                             subplot_kw=dict(polar=True))
    fig.set_facecolor("#0a0a23")

    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]

    for ax_idx, nuc in enumerate(nuclei):
        ax = axes[ax_idx]
        ax.set_facecolor("#0a0a23")
        nuc_data = df[df["roi"] == nuc]
        if nuc_data.empty:
            ax.set_title(nuc, fontsize=12, color="white", pad=15)
            continue

        for stage_name, color in stage_colors.items():
            stage_data = nuc_data[nuc_data["stage"] == stage_name]
            if stage_data.empty:
                continue
            values = []
            for m in radar_metrics:
                v = stage_data[stage_data["metric"] == m]["value"].mean()
                values.append(v if not np.isnan(v) else 0.0)

            max_vals = []
            for m in radar_metrics:
                all_v = df[df["metric"] == m]["value"]
                max_vals.append(all_v.max() if len(all_v) > 0 and all_v.max() > 0 else 1.0)
            norm_values = [v / mv for v, mv in zip(values, max_vals)]
            norm_values += norm_values[:1]

            ax.plot(angles, norm_values, 'o-', linewidth=1.5,
                    color=color, label=stage_name, markersize=3)
            ax.fill(angles, norm_values, alpha=0.15, color=color)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metric_labels, fontsize=7, color="white")
        ax.set_title(nuc, fontsize=13, color=NUCLEUS_COLORS.get(nuc, "white"),
                     pad=15, fontweight="bold")
        ax.tick_params(colors="white")
        ax.spines["polar"].set_color("white")
        ax.set_rlabel_position(30)

    legend_elements = [
        Patch(facecolor=c, alpha=0.5, label=s)
        for s, c in stage_colors.items()
    ]
    fig.legend(
        handles=legend_elements, loc="lower center", ncol=4,
        fontsize=10, facecolor="#0a0a23", edgecolor="white", labelcolor="white",
    )

    fig.suptitle("Thalamic Fingerprints Across Seizure Stages",
                 fontsize=15, color="white", y=1.02)
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    return fig


def plot_hub_evolution(
    hub_df: pd.DataFrame,
    seizure_onset: float = 0.0,
    save_path: str | Path | None = None,
) -> go.Figure:
    """Plotly line chart of thalamic hub score evolution over time.

    Parameters
    ----------
    hub_df
        DataFrame with columns: time, roi, tissue_type, hub_score,
        classification, is_hub.
    seizure_onset
        Time of seizure onset (vertical reference line).
    save_path
        Optional path to save the figure as HTML.

    Returns
    -------
    go.Figure
    """
    thal_nuclei = ["ANT", "PuM", "CM", "MD"]
    df = hub_df[hub_df["roi"].isin(thal_nuclei)].copy()

    # Hub threshold: 75th percentile of all hub scores
    hub_threshold = np.percentile(hub_df["hub_score"].dropna().values, 75)

    fig = go.Figure()

    for nuc in thal_nuclei:
        nuc_data = df[df["roi"] == nuc].sort_values("time")
        if nuc_data.empty:
            continue
        fig.add_trace(go.Scatter(
            x=nuc_data["time"],
            y=nuc_data["hub_score"],
            mode="lines+markers",
            name=nuc,
            line=dict(width=2, color=NUCLEUS_COLORS.get(nuc, "#95a5a6")),
            marker=dict(size=6),
        ))

    # Horizontal dashed gray line at hub threshold
    fig.add_hline(
        y=hub_threshold,
        line=dict(color="gray", width=1.5, dash="dash"),
        annotation_text="Hub threshold",
        annotation_font_color="gray",
    )

    # Vertical dashed red line at seizure onset
    fig.add_vline(
        x=seizure_onset,
        line=dict(color="red", width=2, dash="dash"),
        annotation_text="Onset",
    )

    fig.update_layout(
        title="Thalamic Hub Score Evolution",
        xaxis_title="Time (s)",
        yaxis_title="Hub Score",
        template="plotly_dark",
        width=1000,
        height=500,
    )

    if save_path:
        fig.write_html(str(save_path))
    return fig


def plot_pac_matrix(
    pac_roi_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Heatmap of phase-amplitude coupling modulation index across ROI pairs.

    Parameters
    ----------
    pac_roi_df
        DataFrame with columns: phase_roi, amp_roi, mean_mi.
    save_path
        Optional path to save the figure.

    Returns
    -------
    plt.Figure
    """
    matrix = pac_roi_df.pivot(
        index="phase_roi", columns="amp_roi", values="mean_mi",
    )

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.set_facecolor("#0a0a23")
    fig.set_facecolor("#0a0a23")

    sns.heatmap(
        matrix,
        ax=ax,
        cmap="magma",
        vmin=0,
        square=True,
        annot=True,
        fmt=".3f",
        linewidths=0.5,
        linecolor="gray",
        cbar_kws={"label": "Modulation Index"},
    )

    ax.set_xlabel("Amplitude ROI", fontsize=12, color="white")
    ax.set_ylabel("Phase ROI", fontsize=12, color="white")
    ax.set_title("Phase-Amplitude Coupling (MI)", fontsize=14, color="white")
    ax.tick_params(colors="white", labelsize=9)

    # Style colorbar text
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(colors="white")
    cbar.set_label("Modulation Index", color="white")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
    return fig


def plot_pac_comodulogram(
    mi_values: np.ndarray,
    phase_freqs: np.ndarray,
    amp_freqs: np.ndarray,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Comodulogram showing modulation index across phase and amplitude frequencies.

    Parameters
    ----------
    mi_values
        2D array (n_phase_freqs, n_amp_freqs) of modulation index values.
    phase_freqs
        1D array of phase frequencies.
    amp_freqs
        1D array of amplitude frequencies.
    save_path
        Optional path to save the figure.

    Returns
    -------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_facecolor("#0a0a23")
    fig.set_facecolor("#0a0a23")

    mesh = ax.pcolormesh(
        amp_freqs, phase_freqs, mi_values,
        cmap="magma", shading="auto",
    )

    cbar = fig.colorbar(mesh, ax=ax)
    cbar.set_label("Modulation Index", color="white", fontsize=12)
    cbar.ax.tick_params(colors="white")

    ax.set_xlabel("Amplitude Frequency (Hz)", fontsize=12, color="white")
    ax.set_ylabel("Phase Frequency (Hz)", fontsize=12, color="white")
    ax.set_title("Comodulogram", fontsize=14, color="white")
    ax.tick_params(colors="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("white")
    ax.spines["left"].set_color("white")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
    return fig


def plot_outcome_scatter(
    model_result,
    feature_x: str,
    feature_y: str,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Scatter plot of two thalamic features colored by surgical outcome.

    Parameters
    ----------
    model_result
        Object with ``feature_matrix`` (DataFrame) and ``outcome_vector``
        (Series).  Outcome values may be "good"/"poor" or Engel classes
        (I, II, III, IV).
    feature_x
        Column name for the x-axis feature.
    feature_y
        Column name for the y-axis feature.
    save_path
        Optional path to save the figure.

    Returns
    -------
    plt.Figure
    """
    features = model_result.feature_matrix
    outcomes = model_result.outcome_vector.copy()

    # Map Engel classes to good/poor if needed
    engel_map = {"I": "good", "II": "poor", "III": "poor", "IV": "poor"}
    outcomes = outcomes.map(lambda v: engel_map.get(str(v), v))

    outcome_colors = {"good": "#2ecc71", "poor": "#e74c3c"}

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_facecolor("#0a0a23")
    fig.set_facecolor("#0a0a23")

    for label, color in outcome_colors.items():
        mask = outcomes == label
        if not mask.any():
            continue
        ax.scatter(
            features.loc[mask, feature_x],
            features.loc[mask, feature_y],
            c=color,
            s=100,
            edgecolors="white",
            linewidths=1.0,
            label=f"{'Good' if label == 'good' else 'Poor'} outcome",
            alpha=0.85,
            zorder=3,
        )

    ax.set_xlabel(
        feature_x.replace("_", " ").title(), fontsize=12, color="white",
    )
    ax.set_ylabel(
        feature_y.replace("_", " ").title(), fontsize=12, color="white",
    )
    ax.set_title("Thalamic Features vs Surgical Outcome",
                 fontsize=14, color="white")
    ax.tick_params(colors="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("white")
    ax.spines["left"].set_color("white")
    ax.legend(
        facecolor="#0a0a23", edgecolor="white", labelcolor="white",
        fontsize=10,
    )

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
    return fig
