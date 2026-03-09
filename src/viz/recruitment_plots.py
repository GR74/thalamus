"""Recruitment-specific visualizations for SEEG seizure analysis.

Waterfall recruitment charts, 3D recruitment sequence, interictal gamma
burden maps, thalamic spatial gradients, and outcome feature importance.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats as scipy_stats

from src.spectral.recruitment import RecruitmentResult
from src.stats.outcome import OutcomeModelResult


# ---------------------------------------------------------------------------
# Color constants (shared with graph_plots, spectrograms, brain3d)
# ---------------------------------------------------------------------------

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

STAGE_COLORS = {
    "pre-onset": ("#3498db", 0.08),
    "onset": ("#e74c3c", 0.12),
    "propagation": ("#f39c12", 0.10),
    "termination": ("#2ecc71", 0.08),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _add_stage_shading(
    ax: plt.Axes,
    seizure_onset: float,
    seizure_end: float,
    xlim: tuple[float, float] | None = None,
) -> None:
    """Add colored background bands for seizure stages to a matplotlib axes."""
    if xlim is None:
        xlim = ax.get_xlim()
    sz_dur = seizure_end - seizure_onset
    stages = [
        ("pre-onset", xlim[0], seizure_onset),
        ("onset", seizure_onset, seizure_onset + 0.2 * sz_dur),
        ("propagation", seizure_onset + 0.2 * sz_dur, seizure_onset + 0.8 * sz_dur),
        ("termination", seizure_onset + 0.8 * sz_dur, min(seizure_end, xlim[1])),
    ]
    for stage_name, t0, t1 in stages:
        color, alpha = STAGE_COLORS[stage_name]
        ax.axvspan(t0, t1, alpha=alpha, color=color, zorder=0)


def _apply_dark_theme(ax: plt.Axes, fig: plt.Figure) -> None:
    """Apply the standard dark theme to axes and figure."""
    ax.set_facecolor("#0a0a23")
    fig.set_facecolor("#0a0a23")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("white")
    ax.spines["left"].set_color("white")


def _anode_from_bipolar(channel: str) -> str:
    """Extract the anode (first contact) from a bipolar channel name."""
    return channel.split("-")[0]


# ---------------------------------------------------------------------------
# 1. Recruitment Waterfall
# ---------------------------------------------------------------------------

def plot_recruitment_waterfall(
    recruitment: RecruitmentResult,
    seizure_onset: float = 0.0,
    seizure_end: float | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Horizontal bar chart showing gamma recruitment order.

    One bar per channel, x-axis = onset time, y-axis = channels sorted by
    recruitment rank.  Bar color reflects tissue type.

    Parameters
    ----------
    recruitment : RecruitmentResult
        Output of ``compute_recruitment_map``.
    seizure_onset : float
        Seizure onset time in seconds.
    seizure_end : float, optional
        Seizure end time.  When provided, stage-shading background bands
        are drawn.
    save_path : str or Path, optional
        If given, saves figure to this path.

    Returns
    -------
    plt.Figure
    """
    onset_order = recruitment.onset_order
    if onset_order.empty:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No recruitment data", ha="center", va="center",
                color="white")
        _apply_dark_theme(ax, fig)
        return fig

    # Sort by rank (ascending — earliest at top)
    df = onset_order.sort_values("rank").reset_index(drop=True)
    n_channels = len(df)

    fig, ax = plt.subplots(figsize=(12, max(6, n_channels * 0.25)))
    _apply_dark_theme(ax, fig)

    # Stage shading (if seizure_end provided)
    if seizure_end is not None:
        _add_stage_shading(ax, seizure_onset, seizure_end)

    # Draw horizontal bars
    y_positions = np.arange(n_channels)
    bar_colors = [
        TISSUE_COLORS.get(row["tissue_type"], TISSUE_COLORS["unknown"])
        for _, row in df.iterrows()
    ]
    # Bar width represents a small fixed duration for visual clarity
    bar_left = df["onset_time"].values
    bar_width = max(
        0.5,
        (df["onset_time"].max() - df["onset_time"].min()) * 0.02,
    ) if n_channels > 1 else 0.5

    ax.barh(
        y_positions, bar_width, left=bar_left,
        color=bar_colors, edgecolor="white", linewidth=0.5,
        height=0.7, alpha=0.9, zorder=5,
    )

    # Seizure onset line
    ax.axvline(
        seizure_onset, color="#e74c3c", linestyle="--",
        linewidth=2, alpha=0.8, zorder=3,
    )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(df["channel"].values, fontsize=7, color="white")
    ax.set_xlabel("Onset Time (s)", fontsize=12)
    ax.set_ylabel("Channel (by recruitment rank)", fontsize=12)
    ax.set_title("Gamma Recruitment Waterfall", fontsize=14)
    ax.invert_yaxis()

    # Legend for tissue types
    present_tissues = df["tissue_type"].unique()
    legend_elements = [
        Patch(facecolor=TISSUE_COLORS.get(t, TISSUE_COLORS["unknown"]),
              label=t.title())
        for t in present_tissues
    ]
    if seizure_end is not None:
        legend_elements.extend([
            Patch(facecolor=c, alpha=a, label=s.replace("-", " ").title())
            for s, (c, a) in STAGE_COLORS.items()
        ])
    ax.legend(
        handles=legend_elements, loc="lower right", fontsize=8,
        facecolor="#0a0a23", edgecolor="white", labelcolor="white",
    )

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close("all")
    return fig


# ---------------------------------------------------------------------------
# 2. Recruitment Sequence — 3D Plotly
# ---------------------------------------------------------------------------

def plot_recruitment_sequence_plotly(
    recruitment: RecruitmentResult,
    contacts_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> go.Figure:
    """3D Plotly scatter showing electrodes colored by onset rank.

    Channels are connected in recruitment order by thin white lines.
    Non-detected channels appear as small gray dots.

    Parameters
    ----------
    recruitment : RecruitmentResult
        Output of ``compute_recruitment_map``.
    contacts_df : pd.DataFrame
        Must have columns: contact, x, y, z.
    save_path : str or Path, optional
        If given, saves interactive HTML to this path.

    Returns
    -------
    go.Figure
    """
    onset_order = recruitment.onset_order
    fig = go.Figure()

    # Build anode -> onset mapping
    anode_to_rank: dict[str, int] = {}
    anode_to_onset: dict[str, float] = {}
    anode_to_roi: dict[str, str] = {}
    if not onset_order.empty:
        for _, row in onset_order.iterrows():
            anode = _anode_from_bipolar(row["channel"])
            anode_to_rank[anode] = int(row["rank"])
            anode_to_onset[anode] = float(row["onset_time"])
            anode_to_roi[anode] = str(row["roi"])

    # Separate detected vs non-detected contacts
    detected_mask = contacts_df["contact"].isin(anode_to_rank)
    detected = contacts_df[detected_mask].copy()
    non_detected = contacts_df[~detected_mask].copy()

    # Non-detected contacts: small gray dots
    if not non_detected.empty:
        fig.add_trace(go.Scatter3d(
            x=non_detected["x"],
            y=non_detected["y"],
            z=non_detected["z"],
            mode="markers",
            marker=dict(size=3, color="#555555", opacity=0.4),
            hovertext=[
                f"<b>{row['contact']}</b><br>No gamma onset detected"
                for _, row in non_detected.iterrows()
            ],
            hoverinfo="text",
            name="Not detected",
        ))

    # Detected contacts: colored by rank (Inferno)
    if not detected.empty:
        ranks = [anode_to_rank[c] for c in detected["contact"]]
        onset_times = [anode_to_onset.get(c, 0.0) for c in detected["contact"]]
        rois = [anode_to_roi.get(c, "unknown") for c in detected["contact"]]

        hover_texts = [
            (
                f"<b>{row['contact']}</b>"
                f"<br>ROI: {rois[i]}"
                f"<br>Onset: {onset_times[i]:.2f}s"
                f"<br>Rank: {ranks[i]}"
            )
            for i, (_, row) in enumerate(detected.iterrows())
        ]

        fig.add_trace(go.Scatter3d(
            x=detected["x"],
            y=detected["y"],
            z=detected["z"],
            mode="markers",
            marker=dict(
                size=8,
                color=ranks,
                colorscale="Inferno",
                colorbar=dict(
                    title=dict(text="Rank", font=dict(color="white")),
                    tickfont=dict(color="white"),
                ),
                line=dict(width=1.5, color="white"),
            ),
            hovertext=hover_texts,
            hoverinfo="text",
            name="Detected",
        ))

    # Lines connecting channels in recruitment order
    if not onset_order.empty:
        # Build coordinate lookup
        coord_lookup: dict[str, tuple[float, float, float]] = {}
        for _, row in contacts_df.iterrows():
            coord_lookup[row["contact"]] = (
                float(row["x"]), float(row["y"]), float(row["z"]),
            )

        ordered_channels = onset_order.sort_values("rank")["channel"].tolist()
        line_x: list[float | None] = []
        line_y: list[float | None] = []
        line_z: list[float | None] = []

        for i in range(len(ordered_channels) - 1):
            anode_a = _anode_from_bipolar(ordered_channels[i])
            anode_b = _anode_from_bipolar(ordered_channels[i + 1])
            if anode_a in coord_lookup and anode_b in coord_lookup:
                ca = coord_lookup[anode_a]
                cb = coord_lookup[anode_b]
                line_x.extend([ca[0], cb[0], None])
                line_y.extend([ca[1], cb[1], None])
                line_z.extend([ca[2], cb[2], None])

        if line_x:
            fig.add_trace(go.Scatter3d(
                x=line_x, y=line_y, z=line_z,
                mode="lines",
                line=dict(color="white", width=2),
                opacity=0.3,
                showlegend=False,
                hoverinfo="skip",
            ))

    fig.update_layout(
        title=dict(text="Recruitment Sequence — 3D", font=dict(color="white", size=16)),
        scene=dict(
            xaxis=dict(title="X (mm)", color="white", gridcolor="#333"),
            yaxis=dict(title="Y (mm)", color="white", gridcolor="#333"),
            zaxis=dict(title="Z (mm)", color="white", gridcolor="#333"),
            bgcolor="#0a0a23",
        ),
        paper_bgcolor="#0a0a23",
        plot_bgcolor="#0a0a23",
        legend=dict(font=dict(color="white")),
        width=900,
        height=700,
    )

    if save_path:
        fig.write_html(str(save_path))
    return fig


# ---------------------------------------------------------------------------
# 3. Interictal Gamma Burden Map — 3D Plotly
# ---------------------------------------------------------------------------

def plot_interictal_gamma_map(
    burden_df: pd.DataFrame,
    contacts_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> go.Figure:
    """3D Plotly scatter of electrodes colored by mean gamma, sized by burst rate.

    Parameters
    ----------
    burden_df : pd.DataFrame
        Columns: channel, roi, mean_gamma, burst_rate.
    contacts_df : pd.DataFrame
        Columns: contact, x, y, z.
    save_path : str or Path, optional
        If given, saves interactive HTML to this path.

    Returns
    -------
    go.Figure
    """
    fig = go.Figure()

    # Build coordinate lookup from contacts_df (keyed by contact name)
    coord_lookup: dict[str, tuple[float, float, float]] = {}
    for _, row in contacts_df.iterrows():
        coord_lookup[row["contact"]] = (
            float(row["x"]), float(row["y"]), float(row["z"]),
        )

    # Map bipolar channel -> anode -> coords
    xs, ys, zs = [], [], []
    colors = []
    sizes = []
    hover_texts = []
    matched_channels = []

    for _, row in burden_df.iterrows():
        ch = str(row["channel"])
        anode = _anode_from_bipolar(ch)
        if anode not in coord_lookup:
            continue

        cx, cy, cz = coord_lookup[anode]
        xs.append(cx)
        ys.append(cy)
        zs.append(cz)
        colors.append(float(row["mean_gamma"]))

        # Scale burst_rate to marker size (min 5, max 25)
        br = float(row["burst_rate"])
        sizes.append(max(5, min(25, 5 + br * 20)))

        roi = row.get("roi", "unknown")
        hover_texts.append(
            f"<b>{ch}</b>"
            f"<br>ROI: {roi}"
            f"<br>Mean gamma: {row['mean_gamma']:.3f}"
            f"<br>Burst rate: {br:.3f}/s"
        )
        matched_channels.append(ch)

    if xs:
        fig.add_trace(go.Scatter3d(
            x=xs, y=ys, z=zs,
            mode="markers",
            marker=dict(
                size=sizes,
                color=colors,
                colorscale="Inferno",
                colorbar=dict(
                    title=dict(text="Mean Gamma", font=dict(color="white")),
                    tickfont=dict(color="white"),
                ),
                line=dict(width=1, color="white"),
            ),
            hovertext=hover_texts,
            hoverinfo="text",
            name="Electrodes",
        ))

    fig.update_layout(
        title=dict(
            text="Interictal Gamma Burden",
            font=dict(color="white", size=16),
        ),
        scene=dict(
            xaxis=dict(title="X (mm)", color="white", gridcolor="#333"),
            yaxis=dict(title="Y (mm)", color="white", gridcolor="#333"),
            zaxis=dict(title="Z (mm)", color="white", gridcolor="#333"),
            bgcolor="#0a0a23",
        ),
        paper_bgcolor="#0a0a23",
        plot_bgcolor="#0a0a23",
        legend=dict(font=dict(color="white")),
        width=900,
        height=700,
    )

    if save_path:
        fig.write_html(str(save_path))
    return fig


# ---------------------------------------------------------------------------
# 4. Thalamic Spatial Gradient
# ---------------------------------------------------------------------------

def plot_thalamic_spatial_gradient(
    gradient_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """4-panel scatter of shaft position vs onset latency per thalamic nucleus.

    Each panel shows one nucleus (ANT, PuM, CM, MD) with a linear
    regression fit and Spearman rho / p-value annotation.

    Parameters
    ----------
    gradient_df : pd.DataFrame
        Columns: contact, nucleus, shaft_position, onset_latency, peak_gamma.
    save_path : str or Path, optional
        If given, saves figure to this path.

    Returns
    -------
    plt.Figure
    """
    nuclei = ["ANT", "PuM", "CM", "MD"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.set_facecolor("#0a0a23")

    for idx, nuc in enumerate(nuclei):
        row_idx, col_idx = divmod(idx, 2)
        ax = axes[row_idx, col_idx]
        ax.set_facecolor("#0a0a23")
        ax.tick_params(colors="white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_color("white")
        ax.spines["left"].set_color("white")

        nuc_data = gradient_df[gradient_df["nucleus"] == nuc].copy()
        # Drop NaN onset latencies
        nuc_data = nuc_data.dropna(subset=["onset_latency"])

        color = NUCLEUS_COLORS.get(nuc, "#95a5a6")

        if len(nuc_data) < 2:
            ax.text(
                0.5, 0.5, f"{nuc}\nInsufficient data",
                ha="center", va="center", color="white",
                fontsize=11, transform=ax.transAxes,
            )
            ax.set_title(nuc, fontsize=13, color=color, fontweight="bold")
            continue

        x = nuc_data["shaft_position"].values.astype(float)
        y = nuc_data["onset_latency"].values.astype(float)

        # Scatter
        ax.scatter(
            x, y, c=color, s=80, edgecolors="white",
            linewidth=0.8, alpha=0.9, zorder=5,
        )

        # Linear regression line
        slope, intercept, r_value, p_value_lr, std_err = scipy_stats.linregress(x, y)
        x_fit = np.linspace(x.min(), x.max(), 50)
        y_fit = slope * x_fit + intercept
        ax.plot(x_fit, y_fit, color=color, linewidth=2, linestyle="--", alpha=0.7)

        # Spearman correlation
        if len(x) >= 3:
            rho, p_val = scipy_stats.spearmanr(x, y)
        else:
            rho, p_val = float("nan"), float("nan")

        # Annotation
        annotation = f"rho={rho:.2f}, p={p_val:.3f}"
        ax.text(
            0.05, 0.95, annotation,
            transform=ax.transAxes, fontsize=10, color="white",
            va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#0a0a23",
                      edgecolor="white", alpha=0.8),
        )

        ax.set_xlabel("Shaft Position", fontsize=11, color="white")
        ax.set_ylabel("Onset Latency (s)", fontsize=11, color="white")
        ax.set_title(nuc, fontsize=13, color=color, fontweight="bold")

    fig.suptitle(
        "Thalamic Spatial Gradient — Shaft Position vs Onset Latency",
        fontsize=15, color="white", y=1.02,
    )
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close("all")
    return fig


# ---------------------------------------------------------------------------
# 5. Feature Importance
# ---------------------------------------------------------------------------

def plot_feature_importance(
    model_result: OutcomeModelResult,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Horizontal bar chart of feature importance from outcome model.

    Bars are green for significant features (p < 0.05), gray otherwise.
    P-values are annotated beside each bar.

    Parameters
    ----------
    model_result : OutcomeModelResult
        Output of ``build_outcome_model``.
    save_path : str or Path, optional
        If given, saves figure to this path.

    Returns
    -------
    plt.Figure
    """
    fi = model_result.feature_importance
    if fi.empty:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No feature importance data",
                ha="center", va="center", color="white")
        _apply_dark_theme(ax, fig)
        return fig

    # Sort by importance (ascending for horizontal bars — highest at top)
    fi = fi.sort_values("importance", ascending=True).reset_index(drop=True)
    n_features = len(fi)

    fig, ax = plt.subplots(figsize=(10, max(4, n_features * 0.5)))
    _apply_dark_theme(ax, fig)

    y_positions = np.arange(n_features)

    # Color: green if p < 0.05, gray otherwise
    bar_colors = []
    for _, row in fi.iterrows():
        p = row["p_value"]
        if pd.notna(p) and p < 0.05:
            bar_colors.append("#2ecc71")
        else:
            bar_colors.append("#95a5a6")

    ax.barh(
        y_positions, fi["importance"].values,
        color=bar_colors, edgecolor="white", linewidth=0.5,
        height=0.6, alpha=0.9, zorder=5,
    )

    # Annotate p-values
    max_imp = fi["importance"].max()
    for i, (_, row) in enumerate(fi.iterrows()):
        p = row["p_value"]
        if pd.notna(p):
            p_text = f"p={p:.3f}"
        else:
            p_text = "p=N/A"
        ax.text(
            row["importance"] + max_imp * 0.02, i,
            p_text, va="center", fontsize=9, color="white",
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(fi["feature"].values, fontsize=10, color="white")
    ax.set_xlabel("Importance", fontsize=12)
    ax.set_title("Thalamic Feature Importance", fontsize=14)

    # Legend
    legend_elements = [
        Patch(facecolor="#2ecc71", label="Significant (p < 0.05)"),
        Patch(facecolor="#95a5a6", label="Not significant"),
    ]
    ax.legend(
        handles=legend_elements, loc="lower right", fontsize=9,
        facecolor="#0a0a23", edgecolor="white", labelcolor="white",
    )

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close("all")
    return fig
