"""3D brain electrode visualization.

Renders SEEG electrode positions in 3D space with:
- Thalamic nuclei highlighted
- Color mapping by metric (onset latency, node strength, etc.)
- Cortical vs thalamic grouping
- Static matplotlib 3D and interactive Plotly versions
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from mne.datasets import fetch_fsaverage
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

NUCLEUS_COLORS = {
    "ANT": "#e74c3c",
    "PuM": "#e67e22",
    "CM": "#f1c40f",
    "MD": "#9b59b6",
}

REGION_COLORS = {
    "left_hippocampus": "#2ecc71",
    "left_amygdala": "#27ae60",
    "left_temporal": "#3498db",
    "left_frontal": "#2980b9",
    "left_insula": "#1abc9c",
    "left_parietal": "#16a085",
    "thalamus_ANT": "#e74c3c",
    "thalamus_PuM": "#e67e22",
    "thalamus_CM": "#f1c40f",
    "thalamus_MD": "#9b59b6",
}

# Approximate thalamus bounding box (MNI coordinates)
THALAMUS_BOUNDS = {
    "x": (-18, 0),
    "y": (-30, 0),
    "z": (-2, 16),
}


# ---------------------------------------------------------------------------
# Brain surface loading (fsaverage BEM inner skull)
# ---------------------------------------------------------------------------

_BRAIN_SURFACE_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def _load_brain_surface(surface: str = "inner_skull") -> tuple[np.ndarray, np.ndarray]:
    """Load a BEM surface from fsaverage as (vertices, faces).

    Parameters
    ----------
    surface : str
        One of 'inner_skull', 'outer_skull', 'outer_skin', 'brain'.

    Returns
    -------
    vertices : ndarray, shape (N, 3)
    faces : ndarray, shape (M, 3)
    """
    if surface in _BRAIN_SURFACE_CACHE:
        return _BRAIN_SURFACE_CACHE[surface]
    fs_dir = Path(fetch_fsaverage(verbose=False))
    surf_path = fs_dir / "bem" / f"{surface}.surf"
    vertices, faces = nib.freesurfer.read_geometry(str(surf_path))
    # FreeSurfer files are big-endian; Plotly/orjson needs native byte order
    vertices = np.ascontiguousarray(vertices, dtype=np.float64)
    faces = np.ascontiguousarray(faces, dtype=np.int32)
    _BRAIN_SURFACE_CACHE[surface] = (vertices, faces)
    return vertices, faces


def _brain_mesh_trace(
    vertices: np.ndarray,
    faces: np.ndarray,
    opacity: float = 0.12,
    color: str = "#8899aa",
    name: str = "Brain Surface",
) -> go.Mesh3d:
    """Create a Plotly Mesh3d trace for a brain surface."""
    return go.Mesh3d(
        x=vertices[:, 0],
        y=vertices[:, 1],
        z=vertices[:, 2],
        i=faces[:, 0],
        j=faces[:, 1],
        k=faces[:, 2],
        opacity=opacity,
        color=color,
        flatshading=True,
        hoverinfo="none",
        showlegend=False,
        name=name,
    )


# ---------------------------------------------------------------------------
# Schematic thalamus surface (ellipsoid approximation)
# ---------------------------------------------------------------------------

def _thalamus_ellipsoid(center=(-5, -16, 7), radii=(8, 14, 5), n_points=30):
    """Generate an ellipsoid mesh approximating the left thalamus."""
    u = np.linspace(0, 2 * np.pi, n_points)
    v = np.linspace(0, np.pi, n_points)
    x = center[0] + radii[0] * np.outer(np.cos(u), np.sin(v))
    y = center[1] + radii[1] * np.outer(np.sin(u), np.sin(v))
    z = center[2] + radii[2] * np.outer(np.ones_like(u), np.cos(v))
    return x, y, z


# ---------------------------------------------------------------------------
# Matplotlib 3D plot
# ---------------------------------------------------------------------------

def plot_electrodes_3d_matplotlib(
    contacts: pd.DataFrame,
    color_by: str = "tissue_type",
    values: dict[str, float] | None = None,
    title: str = "SEEG Electrode Positions",
    save_path: str | Path | None = None,
    show_shafts: bool = True,
) -> plt.Figure:
    """3D scatter plot of electrode positions with matplotlib.

    Parameters
    ----------
    contacts : pd.DataFrame
        Must have columns: contact, x, y, z, anatomical_region, tissue_type.
    color_by : str
        'tissue_type' for categorical colors, 'metric' to use values dict.
    values : dict, optional
        contact_name -> float for metric-based coloring.
    title : str
    save_path : Path, optional
    show_shafts : bool
        If True, draw lines connecting contacts on the same shaft.

    Returns
    -------
    plt.Figure
    """
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#0a0a23")
    fig.set_facecolor("#0a0a23")

    # Draw schematic thalamus
    tx, ty, tz = _thalamus_ellipsoid()
    ax.plot_surface(tx, ty, tz, alpha=0.08, color="#e74c3c", shade=True)

    # Plot contacts
    if color_by == "metric" and values is not None:
        vals = np.array([values.get(c, 0.0) for c in contacts["contact"]])
        valid = vals != 0
        scatter = ax.scatter(
            contacts.loc[valid, "x"], contacts.loc[valid, "y"], contacts.loc[valid, "z"],
            c=vals[valid], cmap="inferno", s=60, edgecolors="white",
            linewidth=0.5, alpha=0.9, zorder=5,
        )
        # Plot zeros as gray
        if (~valid).any():
            ax.scatter(
                contacts.loc[~valid, "x"], contacts.loc[~valid, "y"], contacts.loc[~valid, "z"],
                c="gray", s=30, alpha=0.3, zorder=4,
            )
        cbar = fig.colorbar(scatter, ax=ax, shrink=0.6, pad=0.1)
        cbar.ax.yaxis.set_tick_params(color="white")
        cbar.ax.yaxis.label.set_color("white")
        plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")
    else:
        for region, group in contacts.groupby("anatomical_region"):
            color = REGION_COLORS.get(region, "#95a5a6")
            ax.scatter(
                group["x"], group["y"], group["z"],
                c=color, s=60, edgecolors="white", linewidth=0.5,
                alpha=0.9, label=region.replace("_", " ").title(),
                zorder=5,
            )

    # Draw shaft lines
    if show_shafts:
        for shaft_id, group in contacts.groupby("shaft_id"):
            group_sorted = group.sort_values("contact")
            ax.plot(
                group_sorted["x"], group_sorted["y"], group_sorted["z"],
                color="white", alpha=0.3, linewidth=1, zorder=3,
            )

    # Labels for thalamic contacts
    thal = contacts[contacts["tissue_type"] == "thalamus"]
    for _, row in thal.iterrows():
        ax.text(
            row["x"] + 1, row["y"], row["z"] + 1,
            row["contact"], fontsize=7, color="white", alpha=0.8,
        )

    ax.set_xlabel("X (mm)", color="white", fontsize=10)
    ax.set_ylabel("Y (mm)", color="white", fontsize=10)
    ax.set_zlabel("Z (mm)", color="white", fontsize=10)
    ax.set_title(title, color="white", fontsize=14, pad=20)
    ax.tick_params(colors="white")

    # Compact legend
    if color_by != "metric":
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(
                handles[:8], labels[:8],
                loc="upper left", fontsize=7,
                facecolor="#0a0a23", edgecolor="white", labelcolor="white",
            )

    ax.view_init(elev=20, azim=-60)

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    return fig


# ---------------------------------------------------------------------------
# Plotly interactive 3D plot
# ---------------------------------------------------------------------------

def plot_electrodes_3d_plotly(
    contacts: pd.DataFrame,
    values: dict[str, float] | None = None,
    value_label: str = "Metric",
    title: str = "SEEG Electrodes — Interactive 3D",
    save_path: str | Path | None = None,
    show_shafts: bool = True,
    show_brain: bool = True,
) -> go.Figure:
    """Interactive 3D electrode plot with Plotly.

    Parameters
    ----------
    contacts : pd.DataFrame
        Must have columns: contact, x, y, z, anatomical_region, tissue_type, shaft_id.
    values : dict, optional
        contact_name -> float for metric coloring. If None, colors by region.
    value_label : str
        Label for the colorbar.
    title : str
    save_path : Path, optional
    show_shafts : bool
    show_brain : bool
        If True, render a translucent brain surface from fsaverage.

    Returns
    -------
    go.Figure
    """
    fig = go.Figure()

    # Brain surface (added first so electrodes render on top)
    if show_brain:
        verts, faces = _load_brain_surface("inner_skull")
        fig.add_trace(_brain_mesh_trace(verts, faces))

    # Schematic thalamus ellipsoid
    tx, ty, tz = _thalamus_ellipsoid(n_points=20)
    fig.add_trace(go.Surface(
        x=tx, y=ty, z=tz,
        opacity=0.15, colorscale=[[0, "#e74c3c"], [1, "#e74c3c"]],
        showscale=False, name="Thalamus (approx)",
        hoverinfo="name",
    ))

    # Build rich hover text per contact
    hover_texts = []
    for _, row in contacts.iterrows():
        parts = [f"<b>{row['contact']}</b>"]
        parts.append(f"Region: {row['anatomical_region'].replace('_', ' ').title()}")
        parts.append(f"Tissue: {row['tissue_type']}")
        if row.get("thalamic_nucleus", "n/a") not in ("n/a", "", None):
            parts.append(f"Nucleus: {row['thalamic_nucleus']}")
        parts.append(f"Shaft: {row['shaft_id']}")
        parts.append(f"MNI: ({row['x']:.1f}, {row['y']:.1f}, {row['z']:.1f})")
        if values is not None:
            val = values.get(row["contact"], 0.0)
            parts.append(f"{value_label}: {val:.3f}")
        hover_texts.append("<br>".join(parts))

    if values is not None:
        # Metric-based coloring
        vals = [values.get(c, 0.0) for c in contacts["contact"]]
        fig.add_trace(go.Scatter3d(
            x=contacts["x"], y=contacts["y"], z=contacts["z"],
            mode="markers",
            marker=dict(
                size=10, color=vals, colorscale="Inferno",
                colorbar=dict(
                    title=dict(text=value_label, font=dict(color="white")),
                    tickfont=dict(color="white"),
                ),
                line=dict(width=1.5, color="white"),
            ),
            hovertext=hover_texts,
            hoverinfo="text",
            name="Electrodes",
        ))
    else:
        # Region-based coloring
        for region, group in contacts.groupby("anatomical_region"):
            color = REGION_COLORS.get(region, "#95a5a6")
            region_hovers = [hover_texts[i] for i in group.index]
            fig.add_trace(go.Scatter3d(
                x=group["x"], y=group["y"], z=group["z"],
                mode="markers",
                marker=dict(size=9, color=color, line=dict(width=1.5, color="white")),
                hovertext=region_hovers,
                hoverinfo="text",
                name=region.replace("_", " ").title(),
            ))

    # Shaft lines
    if show_shafts:
        for shaft_id, group in contacts.groupby("shaft_id"):
            group_sorted = group.sort_values("contact")
            fig.add_trace(go.Scatter3d(
                x=group_sorted["x"], y=group_sorted["y"], z=group_sorted["z"],
                mode="lines",
                line=dict(width=2, color="rgba(255,255,255,0.3)"),
                showlegend=False,
                hoverinfo="skip",
            ))

    fig.update_layout(
        title=dict(text=title, font=dict(color="white", size=16)),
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
# Onset propagation snapshot
# ---------------------------------------------------------------------------

def plot_onset_propagation_3d(
    contacts: pd.DataFrame,
    onsets_df: pd.DataFrame,
    seizure_onset: float = 0.0,
    title: str = "Seizure Propagation — Onset Latency",
    save_path: str | Path | None = None,
) -> go.Figure:
    """3D plot with electrodes colored by onset latency relative to SOZ.

    Channels without detected onset are shown as small gray dots.
    SOZ channels are highlighted with larger markers.
    """
    # Build onset time map for bipolar channels -> original contacts
    onset_map = {}
    for _, row in onsets_df.iterrows():
        ch = row["channel"]
        if row["sustained"] and pd.notna(row.get("onset_time")):
            # Map bipolar channel back to anode contact
            anode = ch.split("-")[0] if "-" in ch else ch
            onset_map[anode] = row["onset_time"] - seizure_onset

    values = {c: onset_map.get(c, 0.0) for c in contacts["contact"]}

    fig = plot_electrodes_3d_plotly(
        contacts,
        values=values,
        value_label="Onset Latency (s)",
        title=title,
        save_path=save_path,
    )

    return fig
