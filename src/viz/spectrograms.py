"""Spectrogram and gamma dynamics visualizations.

Plotly for interactive, Matplotlib for publication-quality static.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd

from src.config import PipelineConfig
from src.spectral.tfr import TFRResult


# Stage colors for background shading
STAGE_COLORS = {
    "pre-onset": ("#3498db", 0.08),
    "onset": ("#e74c3c", 0.12),
    "propagation": ("#f39c12", 0.10),
    "termination": ("#2ecc71", 0.08),
}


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


def plot_spectrogram_plotly(
    tfr: TFRResult,
    channel: str,
    seizure_onset: float = 0.0,
    colorscale: str = "Inferno",
    title: str | None = None,
) -> go.Figure:
    """Interactive Plotly spectrogram with log-frequency axis."""
    ch_idx = tfr.ch_names.index(channel)
    power_db = 10 * np.log10(np.maximum(tfr.power[ch_idx], 1e-30))

    fig = go.Figure(data=go.Heatmap(
        z=power_db,
        x=tfr.times,
        y=tfr.freqs,
        colorscale=colorscale,
        colorbar=dict(title="Power (dB)" if not tfr.baseline_applied else "Z-score"),
        hovertemplate="Time: %{x:.2f}s<br>Freq: %{y:.1f}Hz<br>Power: %{z:.2f}<extra></extra>",
    ))

    # Seizure onset line
    fig.add_vline(
        x=seizure_onset, line=dict(color="white", width=2, dash="dash"),
        annotation_text="Onset",
    )

    fig.update_layout(
        title=title or f"Spectrogram — {channel}",
        xaxis_title="Time (s)",
        yaxis_title="Frequency (Hz)",
        yaxis_type="log",
        template="plotly_dark",
        width=1000,
        height=500,
    )

    return fig


def plot_spectrogram_matplotlib(
    tfr: TFRResult,
    channel: str,
    seizure_onset: float = 0.0,
    cmap: str = "inferno",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Publication-quality static spectrogram."""
    ch_idx = tfr.ch_names.index(channel)

    if tfr.baseline_applied:
        power_plot = tfr.power[ch_idx]
        label = "Z-score"
    else:
        power_plot = 10 * np.log10(np.maximum(tfr.power[ch_idx], 1e-30))
        label = "Power (dB)"

    fig, ax = plt.subplots(figsize=(12, 5))
    im = ax.pcolormesh(
        tfr.times, tfr.freqs, power_plot,
        shading="gouraud", cmap=cmap,
    )
    ax.set_yscale("log")
    ax.set_ylabel("Frequency (Hz)", fontsize=12)
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_title(f"{channel}", fontsize=14)
    ax.axvline(seizure_onset, color="white", linestyle="--", linewidth=1.5, alpha=0.8)

    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(label, fontsize=11)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_multi_channel_spectrogram(
    tfr: TFRResult,
    channels: list[str],
    seizure_onset: float = 0.0,
    labels: list[str] | None = None,
    colorscale: str = "Inferno",
) -> go.Figure:
    """Stacked spectrograms for multiple channels (e.g., SOZ vs ANT vs PuM vs CM)."""
    n = len(channels)
    if labels is None:
        labels = channels

    fig = make_subplots(
        rows=n, cols=1,
        shared_xaxes=True,
        subplot_titles=labels,
        vertical_spacing=0.03,
    )

    for i, (ch, label) in enumerate(zip(channels, labels)):
        if ch not in tfr.ch_names:
            continue
        ch_idx = tfr.ch_names.index(ch)
        if tfr.baseline_applied:
            power_plot = tfr.power[ch_idx]
        else:
            power_plot = 10 * np.log10(np.maximum(tfr.power[ch_idx], 1e-30))

        fig.add_trace(
            go.Heatmap(
                z=power_plot, x=tfr.times, y=tfr.freqs,
                colorscale=colorscale, showscale=(i == 0),
            ),
            row=i + 1, col=1,
        )
        fig.update_yaxes(type="log", title_text="Hz", row=i + 1, col=1)

    for i in range(n):
        fig.add_vline(
            x=seizure_onset, line=dict(color="white", width=1, dash="dash"),
            row=i + 1, col=1,
        )

    fig.update_layout(
        height=250 * n,
        width=1000,
        template="plotly_dark",
        title="Multi-Channel Spectrograms",
    )
    fig.update_xaxes(title_text="Time (s)", row=n, col=1)

    return fig


def plot_gamma_timecourses(
    gamma_power: np.ndarray,
    times: np.ndarray,
    ch_names: list[str],
    roi_mapping: dict[str, list[str]],
    seizure_onset: float = 0.0,
    onsets_df: pd.DataFrame | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Gamma power vs time for SOZ and each thalamic nucleus.

    Plots mean +/- SEM for each ROI, with onset markers if provided.
    """
    ch_to_idx = {ch: i for i, ch in enumerate(ch_names)}

    # Select ROIs of interest
    thalamic_nuclei = ["ANT", "PuM", "CM", "MD"]
    rois_to_plot = {}

    # Find SOZ-like ROIs (hippocampus or anything with "SOZ" in name)
    for roi, chs in roi_mapping.items():
        if "hippocampus" in roi or "SOZ" in roi.lower():
            rois_to_plot["SOZ"] = chs
            break

    for nuc in thalamic_nuclei:
        if nuc in roi_mapping:
            rois_to_plot[nuc] = roi_mapping[nuc]

    colors = {
        "SOZ": "#e74c3c",
        "ANT": "#3498db",
        "PuM": "#2ecc71",
        "CM": "#f39c12",
        "MD": "#9b59b6",
    }

    fig, ax = plt.subplots(figsize=(14, 6))

    for roi_name, chs in rois_to_plot.items():
        indices = [ch_to_idx[ch] for ch in chs if ch in ch_to_idx]
        if not indices:
            continue
        roi_data = gamma_power[indices, :]
        mean = np.mean(roi_data, axis=0)
        sem = np.std(roi_data, axis=0) / np.sqrt(len(indices))

        color = colors.get(roi_name, "#95a5a6")
        ax.plot(times, mean, color=color, linewidth=2, label=roi_name)
        ax.fill_between(times, mean - sem, mean + sem, alpha=0.2, color=color)

        # Onset markers
        if onsets_df is not None:
            roi_onsets = onsets_df[
                onsets_df["channel"].isin(chs) & onsets_df["sustained"]
            ]
            if not roi_onsets.empty:
                median_onset = roi_onsets["onset_time"].median()
                if median_onset is not None and not np.isnan(median_onset):
                    ax.axvline(
                        median_onset, color=color, linestyle=":",
                        linewidth=1.5, alpha=0.7,
                    )
                    ax.annotate(
                        f"{roi_name} onset",
                        xy=(median_onset, ax.get_ylim()[1] * 0.9),
                        fontsize=8, color=color, rotation=90,
                        ha="right", va="top",
                    )

    ax.axvline(seizure_onset, color="white", linestyle="--", linewidth=2, alpha=0.5)
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel("Gamma Power (z-score)", fontsize=12)
    ax.set_title("Gamma Power Dynamics — SOZ vs Thalamic Nuclei", fontsize=14)
    ax.legend(loc="upper right", fontsize=10)
    ax.set_facecolor("#1a1a2e")
    fig.set_facecolor("#16213e")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    ax.spines["bottom"].set_color("white")
    ax.spines["left"].set_color("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(facecolor="#1a1a2e", edgecolor="white", labelcolor="white")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    return fig


def plot_onset_latency_distribution(
    onsets_df: pd.DataFrame,
    roi_mapping: dict[str, list[str]],
    seizure_onset: float = 0.0,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Strip plot of thalamic onset latency relative to SOZ onset.

    Each contact is a dot, grouped by nucleus. Median shown as a diamond.
    """
    # Find SOZ onset
    soz_chs = []
    for roi, chs in roi_mapping.items():
        if "hippocampus" in roi or "SOZ" in roi.lower():
            soz_chs = chs
            break

    soz_onsets = onsets_df[
        onsets_df["channel"].isin(soz_chs) & onsets_df["sustained"]
    ]["onset_time"]
    if soz_onsets.empty:
        soz_median = seizure_onset
    else:
        soz_median = soz_onsets.median()

    thalamic_nuclei = ["ANT", "PuM", "CM", "MD"]
    colors = {"ANT": "#3498db", "PuM": "#2ecc71", "CM": "#f39c12", "MD": "#9b59b6"}

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_facecolor("#0a0a23")
    fig.set_facecolor("#0a0a23")

    rng = np.random.default_rng(42)
    y_positions = []
    y_labels = []

    for i, nuc in enumerate(thalamic_nuclei):
        if nuc not in roi_mapping:
            continue
        nuc_chs = roi_mapping[nuc]
        nuc_onsets = onsets_df[
            onsets_df["channel"].isin(nuc_chs) & onsets_df["sustained"]
        ]
        if nuc_onsets.empty:
            continue

        latencies = (nuc_onsets["onset_time"] - soz_median).dropna().values
        channels = nuc_onsets.loc[nuc_onsets["onset_time"].notna(), "channel"].values
        color = colors.get(nuc, "gray")

        # Jittered strip for each contact
        jitter = rng.uniform(-0.15, 0.15, size=len(latencies))
        ax.scatter(
            latencies, i + jitter,
            c=color, s=80, edgecolors="white", linewidth=0.8,
            alpha=0.9, zorder=5,
        )
        # Label each point with channel name
        for lat, ch, j in zip(latencies, channels, jitter):
            ax.annotate(
                ch, (lat, i + j), fontsize=7, color="white", alpha=0.7,
                xytext=(5, 2), textcoords="offset points",
            )
        # Median diamond
        med = np.median(latencies)
        ax.scatter(
            med, i, marker="D", c=color, s=150,
            edgecolors="white", linewidth=2, zorder=10,
        )

        y_positions.append(i)
        y_labels.append(nuc)

    ax.axvline(0, color="#e74c3c", linestyle="--", linewidth=2, alpha=0.8, zorder=3)
    ax.text(
        0.02, 0.98, "SOZ onset", transform=ax.transAxes,
        color="#e74c3c", fontsize=10, va="top", fontweight="bold",
    )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels, fontsize=12, fontweight="bold", color="white")
    ax.set_xlabel("Latency relative to SOZ (s)", fontsize=12, color="white")
    ax.set_title("Thalamic Gamma Onset Latency", fontsize=14, color="white")
    ax.tick_params(colors="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("white")
    ax.spines["left"].set_color("white")

    # Zoom to reasonable range if outliers exist
    all_lats = []
    for nuc in thalamic_nuclei:
        if nuc not in roi_mapping:
            continue
        nuc_chs = roi_mapping[nuc]
        nuc_onsets = onsets_df[
            onsets_df["channel"].isin(nuc_chs) & onsets_df["sustained"]
        ]["onset_time"]
        if not nuc_onsets.empty:
            all_lats.extend((nuc_onsets - soz_median).dropna().values)

    if all_lats:
        q1 = np.percentile(all_lats, 10)
        q3 = np.percentile(all_lats, 90)
        iqr = q3 - q1
        x_lo = min(q1 - 1.5 * max(iqr, 1.0), -2)
        x_hi = max(q3 + 1.5 * max(iqr, 1.0), 3)
        ax.set_xlim(x_lo, x_hi)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    return fig


def plot_onset_raster(
    onsets_df: pd.DataFrame,
    roi_mapping: dict[str, list[str]],
    seizure_onset: float = 0.0,
    seizure_end: float | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Seizure onset raster plot.

    Channels on y-axis grouped by ROI, time on x-axis.
    Dots at detected onset times, sized by SNR.
    Background bands show seizure stages.
    """
    roi_order = ["left_hippocampus", "left_amygdala", "left_temporal",
                 "left_frontal", "left_insula", "left_parietal",
                 "ANT", "PuM", "CM", "MD"]
    roi_labels = {"left_hippocampus": "SOZ", "left_amygdala": "Amygdala",
                  "left_temporal": "Temporal", "left_frontal": "Frontal",
                  "left_insula": "Insula", "left_parietal": "Parietal",
                  "ANT": "ANT", "PuM": "PuM", "CM": "CM", "MD": "MD"}
    roi_colors = {
        "left_hippocampus": "#e74c3c", "left_amygdala": "#c0392b",
        "left_temporal": "#3498db", "left_frontal": "#2980b9",
        "left_insula": "#1abc9c", "left_parietal": "#27ae60",
        "ANT": "#e74c3c", "PuM": "#e67e22", "CM": "#f1c40f", "MD": "#9b59b6",
    }

    ordered_chs = []
    ch_colors = []
    group_boundaries = []

    for roi_key in roi_order:
        if roi_key not in roi_mapping:
            continue
        chs = roi_mapping[roi_key]
        group_boundaries.append((len(ordered_chs), roi_labels.get(roi_key, roi_key)))
        for ch in chs:
            ordered_chs.append(ch)
            ch_colors.append(roi_colors.get(roi_key, "#95a5a6"))

    if not ordered_chs:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No channels", ha="center", va="center")
        return fig

    sustained = onsets_df[onsets_df["sustained"]].copy()

    fig, ax = plt.subplots(figsize=(14, max(6, len(ordered_chs) * 0.25)))
    ax.set_facecolor("#0a0a23")
    fig.set_facecolor("#0a0a23")

    if seizure_end is not None:
        _add_stage_shading(ax, seizure_onset, seizure_end)

    for y_pos, ch in enumerate(ordered_chs):
        ch_data = sustained[sustained["channel"] == ch]
        if ch_data.empty:
            ax.scatter(seizure_onset, y_pos, marker="x", c="#555555", s=20, zorder=3)
        else:
            for _, row in ch_data.iterrows():
                snr_size = max(20, min(200, row["snr"] * 30))
                ax.scatter(
                    row["onset_time"], y_pos,
                    s=snr_size, c=ch_colors[y_pos],
                    edgecolors="white", linewidth=0.5,
                    alpha=0.9, zorder=5,
                )

    for start_idx, label in group_boundaries:
        ax.axhline(start_idx - 0.5, color="white", linewidth=0.5, alpha=0.3)

    ax.axvline(seizure_onset, color="white", linestyle="--", linewidth=1.5, alpha=0.7)

    ax.set_yticks(range(len(ordered_chs)))
    ax.set_yticklabels(ordered_chs, fontsize=7, color="white")
    ax.set_xlabel("Time (s)", fontsize=12, color="white")
    ax.set_title("Seizure Onset Raster", fontsize=14, color="white")
    ax.tick_params(colors="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("white")
    ax.spines["left"].set_color("white")
    ax.invert_yaxis()

    if seizure_end is not None:
        legend_elements = [
            Patch(facecolor=c, alpha=a, label=s.replace("-", " ").title())
            for s, (c, a) in STAGE_COLORS.items()
        ]
        ax.legend(
            handles=legend_elements, loc="upper right", fontsize=8,
            facecolor="#0a0a23", edgecolor="white", labelcolor="white",
        )

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    return fig
