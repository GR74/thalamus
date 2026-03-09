"""Connectivity visualizations: matrices, circles, evolution, stage progression."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import networkx as nx
import numpy as np
import plotly.graph_objects as go
import seaborn as sns

from src.connectivity.roi import ROIConnectivityResult


NUCLEUS_COLORS = {
    "ANT": "#e74c3c",
    "PuM": "#e67e22",
    "CM": "#f1c40f",
    "MD": "#9b59b6",
}

TISSUE_COLORS = {
    "thalamus": "#e74c3c",
    "cortex": "#3498db",
    "hippocampus": "#2ecc71",
    "unknown": "#95a5a6",
}


def plot_connectivity_matrix(
    roi_conn: ROIConnectivityResult,
    window_idx: int,
    band: str,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Seaborn heatmap of ROI adjacency matrix.

    Shows lower triangle with anatomical ordering.
    """
    band_idx = roi_conn.bands.index(band)
    matrix = roi_conn.adjacency[window_idx, :, :, band_idx]

    # Mask upper triangle
    mask = np.triu(np.ones_like(matrix, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        matrix, ax=ax,
        mask=mask,
        xticklabels=roi_conn.roi_names,
        yticklabels=roi_conn.roi_names,
        cmap="magma",
        vmin=0,
        square=True,
        cbar_kws={"label": f"{roi_conn.metric}"},
        linewidths=0.5,
        linecolor="gray",
    )
    time_label = f"t={roi_conn.times[window_idx]:.1f}s"
    ax.set_title(f"Connectivity — {band} band ({time_label})", fontsize=13)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_band_comparison_matrices(
    roi_conn: ROIConnectivityResult,
    window_idx: int,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Grid of connectivity matrices, one per frequency band."""
    n_bands = len(roi_conn.bands)
    ncols = min(3, n_bands)
    nrows = (n_bands + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows))
    if n_bands == 1:
        axes = np.array([[axes]])
    axes = np.atleast_2d(axes)

    mask = np.triu(np.ones((len(roi_conn.roi_names),) * 2, dtype=bool), k=1)

    for idx, band in enumerate(roi_conn.bands):
        row, col = divmod(idx, ncols)
        ax = axes[row, col]
        matrix = roi_conn.adjacency[window_idx, :, :, idx]

        sns.heatmap(
            matrix, ax=ax, mask=mask,
            xticklabels=roi_conn.roi_names,
            yticklabels=roi_conn.roi_names,
            cmap="magma", vmin=0, square=True,
            cbar_kws={"shrink": 0.8},
            linewidths=0.3,
        )
        ax.set_title(band, fontsize=11)
        ax.tick_params(labelsize=8)

    # Hide unused axes
    for idx in range(n_bands, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row, col].set_visible(False)

    time_label = f"t={roi_conn.times[window_idx]:.1f}s"
    fig.suptitle(f"Band-Specific Connectivity ({time_label})", fontsize=14, y=1.02)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_connectivity_evolution(
    roi_conn: ROIConnectivityResult,
    roi_pair: tuple[str, str],
    band: str,
    seizure_onset: float = 0.0,
    save_path: str | Path | None = None,
) -> go.Figure:
    """Line plot of connectivity between two ROIs over time."""
    ri = roi_conn.roi_names.index(roi_pair[0])
    rj = roi_conn.roi_names.index(roi_pair[1])
    band_idx = roi_conn.bands.index(band)

    values = roi_conn.adjacency[:, ri, rj, band_idx]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=roi_conn.times, y=values,
        mode="lines+markers",
        name=f"{roi_pair[0]} ↔ {roi_pair[1]}",
        line=dict(width=2),
    ))
    fig.add_vline(
        x=seizure_onset,
        line=dict(color="red", width=2, dash="dash"),
        annotation_text="Onset",
    )
    fig.update_layout(
        title=f"Connectivity Evolution — {roi_pair[0]} ↔ {roi_pair[1]} ({band})",
        xaxis_title="Time (s)",
        yaxis_title=roi_conn.metric,
        template="plotly_dark",
        width=900,
        height=400,
    )

    if save_path:
        fig.write_html(str(save_path))
    return fig


def plot_multi_roi_evolution(
    roi_conn: ROIConnectivityResult,
    target_roi: str,
    band: str,
    seizure_onset: float = 0.0,
    save_path: str | Path | None = None,
) -> go.Figure:
    """Show connectivity evolution of multiple ROIs to a target ROI."""
    target_idx = roi_conn.roi_names.index(target_roi)
    band_idx = roi_conn.bands.index(band)

    fig = go.Figure()
    for ri, roi_name in enumerate(roi_conn.roi_names):
        if roi_name == target_roi:
            continue
        values = roi_conn.adjacency[:, ri, target_idx, band_idx]
        fig.add_trace(go.Scatter(
            x=roi_conn.times, y=values,
            mode="lines",
            name=f"{roi_name} ↔ {target_roi}",
            line=dict(width=2),
        ))

    fig.add_vline(
        x=seizure_onset,
        line=dict(color="red", width=2, dash="dash"),
        annotation_text="Onset",
    )
    fig.update_layout(
        title=f"Connectivity to {target_roi} — {band} band",
        xaxis_title="Time (s)",
        yaxis_title=roi_conn.metric,
        template="plotly_dark",
        width=1000,
        height=500,
    )

    if save_path:
        fig.write_html(str(save_path))
    return fig


def plot_connectivity_stage_progression(
    roi_conn: ROIConnectivityResult,
    band: str,
    seizure_onset: float,
    seizure_end: float,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """4-panel matrix sequence at pre-onset/onset/propagation/termination.

    Consistent color scale across panels. Includes a difference heatmap
    (onset - baseline).
    """
    band_idx = roi_conn.bands.index(band)
    sz_dur = seizure_end - seizure_onset
    n_rois = len(roi_conn.roi_names)

    stage_defs = {
        "Pre-onset": (seizure_onset - 10, seizure_onset),
        "Onset": (seizure_onset, seizure_onset + 0.2 * sz_dur),
        "Propagation": (seizure_onset + 0.2 * sz_dur, seizure_onset + 0.8 * sz_dur),
        "Termination": (seizure_onset + 0.8 * sz_dur, seizure_end),
    }

    stage_matrices = {}
    for stage_name, (t0, t1) in stage_defs.items():
        window_mask = (roi_conn.times >= t0) & (roi_conn.times < t1)
        if np.any(window_mask):
            stage_matrices[stage_name] = roi_conn.adjacency[window_mask, :, :, band_idx].mean(axis=0)
        else:
            stage_matrices[stage_name] = np.zeros((n_rois, n_rois))

    all_vals = np.concatenate([m.ravel() for m in stage_matrices.values()])
    vmax = np.percentile(all_vals[all_vals > 0], 95) if np.any(all_vals > 0) else 1.0

    mask = np.triu(np.ones((n_rois, n_rois), dtype=bool), k=1)

    fig, axes = plt.subplots(1, 5, figsize=(28, 5))
    fig.set_facecolor("#0a0a23")

    stage_list = ["Pre-onset", "Onset", "Propagation", "Termination"]
    for idx, stage_name in enumerate(stage_list):
        ax = axes[idx]
        sns.heatmap(
            stage_matrices[stage_name], ax=ax, mask=mask,
            xticklabels=roi_conn.roi_names,
            yticklabels=roi_conn.roi_names if idx == 0 else False,
            cmap="magma", vmin=0, vmax=vmax, square=True,
            cbar=idx == 3,
            cbar_kws={"shrink": 0.8, "label": roi_conn.metric} if idx == 3 else {},
            linewidths=0.3,
        )
        ax.set_title(stage_name, fontsize=12, color="white")
        ax.tick_params(labelsize=7, colors="white")

    # Difference panel: onset - baseline
    diff_matrix = stage_matrices["Onset"] - stage_matrices["Pre-onset"]
    ax = axes[4]
    vabs = max(abs(diff_matrix.min()), abs(diff_matrix.max()), 1e-10)
    sns.heatmap(
        diff_matrix, ax=ax, mask=mask,
        xticklabels=roi_conn.roi_names,
        yticklabels=False,
        cmap="RdBu_r", vmin=-vabs, vmax=vabs, square=True,
        cbar=True,
        cbar_kws={"shrink": 0.8, "label": "Onset - Baseline"},
        linewidths=0.3,
    )
    ax.set_title("Onset - Baseline", fontsize=12, color="white")
    ax.tick_params(labelsize=7, colors="white")

    fig.suptitle(f"Connectivity Progression — {band} band",
                 fontsize=14, color="white", y=1.02)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    return fig


def plot_cortical_thalamic_ranking(
    corr_result,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Horizontal bar chart ranking cortical channels by correlation to thalamus.

    Parameters
    ----------
    corr_result
        Object with attribute ``cortical_ranking`` (DataFrame with columns:
        cortical_ch, cortical_region, mean_corr_to_thalamus, mean_lag_ms, rank).
    save_path
        Optional path to save the figure.

    Returns
    -------
    plt.Figure
    """
    df = corr_result.cortical_ranking.sort_values("rank", ascending=True)
    n_channels = len(df)

    # Map cortical regions to colors (default to cortex blue)
    region_colors = {
        "frontal": "#e74c3c",
        "temporal": "#e67e22",
        "parietal": "#f1c40f",
        "occipital": "#9b59b6",
        "insular": "#2ecc71",
    }
    bar_colors = [
        region_colors.get(str(r).lower(), "#3498db")
        for r in df["cortical_region"]
    ]

    fig, ax = plt.subplots(figsize=(10, max(6, n_channels * 0.3)))
    ax.set_facecolor("#0a0a23")
    fig.set_facecolor("#0a0a23")

    y_pos = np.arange(n_channels)
    bars = ax.barh(y_pos, df["mean_corr_to_thalamus"].values, color=bar_colors, alpha=0.85)

    # Annotate each bar with lag
    for i, (_, row) in enumerate(df.iterrows()):
        lag = row["mean_lag_ms"]
        sign = "+" if lag >= 0 else ""
        ax.annotate(
            f"{sign}{lag:.0f}ms",
            xy=(row["mean_corr_to_thalamus"], i),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color="white",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["cortical_ch"].values, fontsize=9, color="white")
    ax.set_xlabel("Mean Correlation to Thalamus", fontsize=12, color="white")
    ax.set_title("Cortical-Thalamic Gamma Correlation Ranking",
                 fontsize=14, color="white")
    ax.tick_params(colors="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("white")
    ax.spines["left"].set_color("white")
    ax.invert_yaxis()

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
    return fig


def plot_lag_heatmap(
    corr_result,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Heatmap of cortical-to-thalamic lag correlations by nucleus.

    Parameters
    ----------
    corr_result
        Object with attribute ``correlations`` (DataFrame with columns:
        cortical_ch, thalamic_ch, thalamic_nucleus, max_corr, optimal_lag_ms).
    save_path
        Optional path to save the figure.

    Returns
    -------
    plt.Figure
    """
    df = corr_result.correlations.copy()

    # Average max_corr per (cortical_ch, thalamic_nucleus) pair
    corr_pivot = df.groupby(
        ["cortical_ch", "thalamic_nucleus"], observed=False,
    )["max_corr"].mean().reset_index()
    corr_matrix = corr_pivot.pivot(
        index="cortical_ch", columns="thalamic_nucleus", values="max_corr",
    )

    # Average lag per (cortical_ch, thalamic_nucleus) pair for annotation
    lag_pivot = df.groupby(
        ["cortical_ch", "thalamic_nucleus"], observed=False,
    )["optimal_lag_ms"].mean().reset_index()
    lag_matrix = lag_pivot.pivot(
        index="cortical_ch", columns="thalamic_nucleus", values="optimal_lag_ms",
    )

    # Order columns consistently
    nuc_order = [n for n in ["ANT", "PuM", "CM", "MD"] if n in corr_matrix.columns]
    corr_matrix = corr_matrix.reindex(columns=nuc_order)
    lag_matrix = lag_matrix.reindex(columns=nuc_order)

    # Build annotation array with integer lag values
    annot = lag_matrix.map(lambda v: f"{int(round(v))}ms" if not np.isnan(v) else "")

    n_cortical = len(corr_matrix.index)
    fig, ax = plt.subplots(figsize=(8, max(5, n_cortical * 0.35)))
    ax.set_facecolor("#0a0a23")
    fig.set_facecolor("#0a0a23")

    sns.heatmap(
        corr_matrix,
        ax=ax,
        cmap="magma",
        annot=annot,
        fmt="",
        linewidths=0.5,
        linecolor="gray",
        cbar_kws={"label": "Max Correlation"},
    )

    ax.set_title("Cortical → Thalamic Lag Correlation",
                 fontsize=14, color="white")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(colors="white", labelsize=9)

    # Style colorbar text
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(colors="white")
    cbar.set_label("Max Correlation", color="white")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
    return fig


def plot_psi_flow_diagram(
    psi_result,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Directed circular graph of Phase Slope Index information flow.

    Parameters
    ----------
    psi_result
        Object with ``psi_matrix`` (n_rois x n_rois ndarray) and
        ``roi_names`` (list[str]).
    save_path
        Optional path to save the figure.

    Returns
    -------
    plt.Figure
    """
    psi_matrix = psi_result.psi_matrix
    roi_names = psi_result.roi_names
    n_rois = len(roi_names)
    thalamic_nuclei = {"ANT", "PuM", "CM", "MD"}
    threshold = 0.01

    G = nx.DiGraph()
    for i, name in enumerate(roi_names):
        G.add_node(name)

    edge_colors = []
    edge_widths = []
    for i in range(n_rois):
        for j in range(n_rois):
            if i == j:
                continue
            if abs(psi_matrix[i, j]) > threshold and psi_matrix[i, j] > 0:
                G.add_edge(roi_names[i], roi_names[j], weight=abs(psi_matrix[i, j]))
                src_is_thal = roi_names[i] in thalamic_nuclei
                dst_is_thal = roi_names[j] in thalamic_nuclei
                if not src_is_thal and dst_is_thal:
                    edge_colors.append("#e74c3c")  # cortex -> thalamus
                elif src_is_thal and not dst_is_thal:
                    edge_colors.append("#3498db")  # thalamus -> cortex
                else:
                    edge_colors.append("#95a5a6")  # cortex -> cortex or thal -> thal
                edge_widths.append(abs(psi_matrix[i, j]) * 10)

    pos = nx.circular_layout(G, scale=2)

    node_colors = [
        NUCLEUS_COLORS.get(n, TISSUE_COLORS["cortex"])
        for n in G.nodes()
    ]

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_facecolor("#0a0a23")
    fig.set_facecolor("#0a0a23")

    nx.draw_networkx_edges(
        G, pos, ax=ax,
        width=edge_widths if edge_widths else 1.0,
        edge_color=edge_colors if edge_colors else "white",
        alpha=0.7,
        arrows=True,
        arrowsize=20,
        arrowstyle="-|>",
        connectionstyle="arc3,rad=0.1",
    )
    nx.draw_networkx_nodes(
        G, pos, ax=ax,
        node_size=800,
        node_color=node_colors,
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

    ax.set_title("Directional Information Flow (PSI)",
                 fontsize=14, color="white", pad=20)
    ax.axis("off")

    # Legend
    legend_elements = [
        Patch(facecolor="#e74c3c", label="Cortex → Thalamus"),
        Patch(facecolor="#3498db", label="Thalamus → Cortex"),
        Patch(facecolor="#95a5a6", label="Other"),
    ]
    ax.legend(
        handles=legend_elements, loc="lower right",
        facecolor="#0a0a23", edgecolor="white", labelcolor="white",
    )

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
    return fig
