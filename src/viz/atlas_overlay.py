"""Morel thalamic atlas overlay visualization.

Renders SEEG contact positions on a schematic thalamic atlas using
approximate MNI boundaries for the four target nuclei (ANT, MD, PuM, CM).
Provides interactive 3D Plotly visualization, 2D slice panels via matplotlib,
and contact-to-nucleus distance computation utilities.

Since the actual Morel atlas cannot be distributed, this module uses
parametric ellipsoid approximations of nucleus volumes based on standard
MNI coordinates from thalamic parcellation literature.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Patch
import numpy as np
import pandas as pd
import plotly.graph_objects as go


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Approximate MNI boundaries for thalamic nuclei (left hemisphere).
# Each entry: center [x, y, z] in MNI mm, size [sx, sy, sz] as diameters.
THALAMIC_NUCLEI_MNI = {
    "ANT": {"center": [-6, -6, 14], "size": [4, 4, 4], "color": "#e74c3c"},
    "MD":  {"center": [-6, -14, 10], "size": [6, 6, 6], "color": "#3498db"},
    "PuM": {"center": [-14, -28, 6], "size": [8, 6, 6], "color": "#2ecc71"},
    "CM":  {"center": [-8, -18, 4], "size": [4, 4, 4], "color": "#f39c12"},
}

# Non-thalamic contact color
_GRAY = "#555555"

# Dark theme background
_BG_COLOR = "#0a0a23"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_nucleus_column(df: pd.DataFrame) -> str:
    """Determine which column holds nucleus assignment.

    Checks for 'nucleus', 'thalamic_nucleus', 'region' in that order.
    Returns the first one found, or 'nucleus' as a fallback.
    """
    for col in ("nucleus", "thalamic_nucleus", "region"):
        if col in df.columns:
            return col
    return "nucleus"


def _assign_nucleus(row: pd.Series, nucleus_col: str) -> str | None:
    """Extract the nucleus label from a row, returning None for non-thalamic."""
    val = row.get(nucleus_col)
    if val is None or pd.isna(val):
        return None
    val_str = str(val).strip()
    # Direct match
    if val_str in THALAMIC_NUCLEI_MNI:
        return val_str
    # Check for 'thalamus_ANT' style
    for nuc in THALAMIC_NUCLEI_MNI:
        if nuc in val_str:
            return nuc
    return None


def _has_valid_coords(row: pd.Series) -> bool:
    """Check whether a row has valid (non-NaN) x, y, z coordinates."""
    for axis in ("x", "y", "z"):
        val = row.get(axis)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return False
    return True


def _make_ellipsoid_mesh(
    center: list[float],
    radii: list[float],
    n_points: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate triangulated mesh for an ellipsoid.

    Parameters
    ----------
    center : list of 3 floats
        Center coordinates [x, y, z].
    radii : list of 3 floats
        Semi-axis lengths [rx, ry, rz] (half of size/diameter).
    n_points : int
        Number of points along each parametric direction.

    Returns
    -------
    x, y, z : ndarray, shape (n_vertices,)
        Vertex coordinates.
    i, j, k : ndarray, shape (n_faces,)
        Triangle face indices.
    """
    u = np.linspace(0, 2 * np.pi, n_points)
    v = np.linspace(0, np.pi, n_points)

    # Parametric ellipsoid surface
    xs = center[0] + radii[0] * np.outer(np.cos(u), np.sin(v))
    ys = center[1] + radii[1] * np.outer(np.sin(u), np.sin(v))
    zs = center[2] + radii[2] * np.outer(np.ones_like(u), np.cos(v))

    # Flatten for mesh3d
    x_flat = xs.flatten()
    y_flat = ys.flatten()
    z_flat = zs.flatten()

    # Build triangle indices from the grid
    faces_i = []
    faces_j = []
    faces_k = []
    for row in range(n_points - 1):
        for col in range(n_points - 1):
            idx = row * n_points + col
            # Two triangles per grid cell
            faces_i.append(idx)
            faces_j.append(idx + 1)
            faces_k.append(idx + n_points)

            faces_i.append(idx + 1)
            faces_j.append(idx + n_points + 1)
            faces_k.append(idx + n_points)

    return (
        x_flat, y_flat, z_flat,
        np.array(faces_i, dtype=np.int32),
        np.array(faces_j, dtype=np.int32),
        np.array(faces_k, dtype=np.int32),
    )


# ---------------------------------------------------------------------------
# Distance computation
# ---------------------------------------------------------------------------

def compute_contact_nucleus_distances(contacts_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Euclidean distance from each thalamic contact to each nucleus centroid.

    Parameters
    ----------
    contacts_df : pd.DataFrame
        Must have columns: contact, x, y, z, and a nucleus column
        ('nucleus', 'thalamic_nucleus', or 'region').

    Returns
    -------
    pd.DataFrame
        Columns: contact, assigned_nucleus, distance_to_ANT, distance_to_MD,
        distance_to_PuM, distance_to_CM, closest_nucleus, min_distance.
        One row per thalamic contact (contacts with a recognized nucleus assignment).
    """
    nucleus_col = _get_nucleus_column(contacts_df)
    records: list[dict] = []

    for _, row in contacts_df.iterrows():
        assigned = _assign_nucleus(row, nucleus_col)
        if assigned is None:
            continue
        if not _has_valid_coords(row):
            continue

        coord = np.array([float(row["x"]), float(row["y"]), float(row["z"])])
        distances: dict[str, float] = {}
        for nuc_name, nuc_info in THALAMIC_NUCLEI_MNI.items():
            centroid = np.array(nuc_info["center"], dtype=float)
            distances[nuc_name] = float(np.linalg.norm(coord - centroid))

        closest = min(distances, key=distances.get)  # type: ignore[arg-type]
        records.append({
            "contact": row["contact"],
            "assigned_nucleus": assigned,
            "distance_to_ANT": distances["ANT"],
            "distance_to_MD": distances["MD"],
            "distance_to_PuM": distances["PuM"],
            "distance_to_CM": distances["CM"],
            "closest_nucleus": closest,
            "min_distance": distances[closest],
        })

    return pd.DataFrame(records)


def verify_nucleus_assignment(contacts_df: pd.DataFrame) -> pd.DataFrame:
    """Compare labeled nucleus assignment with closest nucleus by MNI coordinates.

    Parameters
    ----------
    contacts_df : pd.DataFrame
        Must have columns: contact, x, y, z, and a nucleus column.

    Returns
    -------
    pd.DataFrame
        Columns: contact, labeled_nucleus, closest_nucleus, match, distance.
        One row per thalamic contact. ``match`` is True when the labeled
        nucleus equals the geometrically closest nucleus.
    """
    dist_df = compute_contact_nucleus_distances(contacts_df)
    if dist_df.empty:
        return pd.DataFrame(
            columns=["contact", "labeled_nucleus", "closest_nucleus", "match", "distance"],
        )

    return pd.DataFrame({
        "contact": dist_df["contact"],
        "labeled_nucleus": dist_df["assigned_nucleus"],
        "closest_nucleus": dist_df["closest_nucleus"],
        "match": dist_df["assigned_nucleus"] == dist_df["closest_nucleus"],
        "distance": dist_df["min_distance"],
    })


# ---------------------------------------------------------------------------
# 3D Plotly atlas overlay
# ---------------------------------------------------------------------------

def plot_atlas_overlay(
    contacts_df: pd.DataFrame,
    patient_id: str | None = None,
    save_path: str | Path | None = None,
) -> go.Figure:
    """Interactive 3D Plotly figure with thalamic nucleus ellipsoids and SEEG contacts.

    Parameters
    ----------
    contacts_df : pd.DataFrame
        Must have columns: contact, x, y, z.
        Should also have a nucleus column ('nucleus', 'thalamic_nucleus', or
        'region') for coloring thalamic contacts by nucleus.
    patient_id : str, optional
        Patient identifier for the title.
    save_path : str or Path, optional
        If given, saves interactive HTML to this path.

    Returns
    -------
    go.Figure
    """
    fig = go.Figure()
    nucleus_col = _get_nucleus_column(contacts_df)

    # Precompute distances for hover text
    dist_df = compute_contact_nucleus_distances(contacts_df)
    dist_lookup: dict[str, dict[str, float]] = {}
    for _, drow in dist_df.iterrows():
        dist_lookup[drow["contact"]] = {
            "ANT": drow["distance_to_ANT"],
            "MD": drow["distance_to_MD"],
            "PuM": drow["distance_to_PuM"],
            "CM": drow["distance_to_CM"],
        }

    # --- Nucleus ellipsoids ---
    for nuc_name, nuc_info in THALAMIC_NUCLEI_MNI.items():
        center = nuc_info["center"]
        size = nuc_info["size"]
        color = nuc_info["color"]
        radii = [s / 2.0 for s in size]

        x, y, z, fi, fj, fk = _make_ellipsoid_mesh(center, radii, n_points=24)

        fig.add_trace(go.Mesh3d(
            x=x, y=y, z=z,
            i=fi, j=fj, k=fk,
            opacity=0.20,
            color=color,
            flatshading=True,
            hoverinfo="name",
            name=f"{nuc_name} nucleus",
            showlegend=True,
        ))

        # Nucleus label at centroid
        fig.add_trace(go.Scatter3d(
            x=[center[0]],
            y=[center[1]],
            z=[center[2]],
            mode="text",
            text=[nuc_name],
            textfont=dict(color=color, size=14, family="Arial Black"),
            hoverinfo="skip",
            showlegend=False,
        ))

    # --- SEEG contacts ---
    # Separate thalamic vs non-thalamic
    thalamic_contacts: dict[str, list[int]] = {nuc: [] for nuc in THALAMIC_NUCLEI_MNI}
    non_thalamic_indices: list[int] = []

    for idx, row in contacts_df.iterrows():
        if not _has_valid_coords(row):
            continue
        assigned = _assign_nucleus(row, nucleus_col)
        if assigned is not None and assigned in thalamic_contacts:
            thalamic_contacts[assigned].append(idx)
        else:
            non_thalamic_indices.append(idx)

    # Non-thalamic contacts: small gray dots
    if non_thalamic_indices:
        subset = contacts_df.loc[non_thalamic_indices]
        hover_texts = []
        for _, row in subset.iterrows():
            parts = [f"<b>{row['contact']}</b>"]
            parts.append(f"MNI: ({row['x']:.1f}, {row['y']:.1f}, {row['z']:.1f})")
            region = row.get(nucleus_col, "")
            if region and not pd.isna(region):
                parts.append(f"Region: {region}")
            hover_texts.append("<br>".join(parts))

        fig.add_trace(go.Scatter3d(
            x=subset["x"].values,
            y=subset["y"].values,
            z=subset["z"].values,
            mode="markers",
            marker=dict(size=4, color=_GRAY, opacity=0.5),
            hovertext=hover_texts,
            hoverinfo="text",
            name="Non-thalamic",
        ))

    # Thalamic contacts: colored by nucleus
    for nuc_name, indices in thalamic_contacts.items():
        if not indices:
            continue
        subset = contacts_df.loc[indices]
        color = THALAMIC_NUCLEI_MNI[nuc_name]["color"]

        hover_texts = []
        for _, row in subset.iterrows():
            parts = [f"<b>{row['contact']}</b>"]
            parts.append(f"Nucleus: {nuc_name}")
            parts.append(f"MNI: ({row['x']:.1f}, {row['y']:.1f}, {row['z']:.1f})")

            # Distance info from precomputed lookup
            dists = dist_lookup.get(row["contact"])
            if dists:
                parts.append(f"Dist to {nuc_name}: {dists[nuc_name]:.1f} mm")
                for other_nuc in THALAMIC_NUCLEI_MNI:
                    if other_nuc != nuc_name:
                        parts.append(f"Dist to {other_nuc}: {dists[other_nuc]:.1f} mm")
            hover_texts.append("<br>".join(parts))

        fig.add_trace(go.Scatter3d(
            x=subset["x"].values,
            y=subset["y"].values,
            z=subset["z"].values,
            mode="markers",
            marker=dict(
                size=8,
                color=color,
                line=dict(width=1.5, color="white"),
            ),
            hovertext=hover_texts,
            hoverinfo="text",
            name=f"{nuc_name} contacts",
        ))

    # --- Layout ---
    title_parts = ["Thalamic Atlas Overlay"]
    if patient_id:
        title_parts.append(f"({patient_id})")
    title_text = " ".join(title_parts)

    fig.update_layout(
        title=dict(text=title_text, font=dict(color="white", size=16)),
        scene=dict(
            xaxis=dict(title="X (mm)", color="white", gridcolor="#333"),
            yaxis=dict(title="Y (mm)", color="white", gridcolor="#333"),
            zaxis=dict(title="Z (mm)", color="white", gridcolor="#333"),
            bgcolor=_BG_COLOR,
            aspectmode="data",
        ),
        paper_bgcolor=_BG_COLOR,
        plot_bgcolor=_BG_COLOR,
        legend=dict(font=dict(color="white")),
        width=900,
        height=700,
    )

    if save_path:
        fig.write_html(str(save_path))
    return fig


# ---------------------------------------------------------------------------
# 2D slice panels (matplotlib)
# ---------------------------------------------------------------------------

def plot_atlas_2d_slices(
    contacts_df: pd.DataFrame,
    patient_id: str | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Three-panel 2D slice view of thalamic nuclei with SEEG contacts.

    Panels: axial (X-Y at Z=thalamus center), coronal (X-Z at Y=thalamus center),
    and sagittal (Y-Z at X=thalamus center). Nucleus boundaries are drawn
    as colored ellipses, and contacts are plotted as colored dots.

    Parameters
    ----------
    contacts_df : pd.DataFrame
        Must have columns: contact, x, y, z.
        Should also have a nucleus column for coloring.
    patient_id : str, optional
        Patient identifier for the title.
    save_path : str or Path, optional
        If given, saves figure as PNG.

    Returns
    -------
    plt.Figure
    """
    nucleus_col = _get_nucleus_column(contacts_df)

    # Compute thalamus center from nuclei centroids (for slice planes)
    all_centers = np.array([n["center"] for n in THALAMIC_NUCLEI_MNI.values()])
    thal_center = all_centers.mean(axis=0)  # [x, y, z]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.set_facecolor(_BG_COLOR)

    # Slice definitions: (title, horiz_axis, vert_axis, fixed_axis, fixed_value)
    slices = [
        ("Axial (Z={:.0f})".format(thal_center[2]), "x", "y", "z", thal_center[2]),
        ("Coronal (Y={:.0f})".format(thal_center[1]), "x", "z", "y", thal_center[1]),
        ("Sagittal (X={:.0f})".format(thal_center[0]), "y", "z", "x", thal_center[0]),
    ]

    axis_map = {"x": 0, "y": 1, "z": 2}

    for ax, (slice_title, h_axis, v_axis, f_axis, f_val) in zip(axes, slices):
        # Apply dark theme
        ax.set_facecolor(_BG_COLOR)
        ax.tick_params(colors="white")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.title.set_color("white")
        for spine in ax.spines.values():
            spine.set_color("white")

        h_idx = axis_map[h_axis]
        v_idx = axis_map[v_axis]
        f_idx = axis_map[f_axis]

        # Draw nucleus ellipses
        for nuc_name, nuc_info in THALAMIC_NUCLEI_MNI.items():
            center = nuc_info["center"]
            size = nuc_info["size"]
            color = nuc_info["color"]

            # Ellipse width/height = nucleus diameter in the two visible axes
            ell_width = size[h_idx]
            ell_height = size[v_idx]
            ell_center_h = center[h_idx]
            ell_center_v = center[v_idx]

            # Only draw if the slice plane intersects the nucleus volume
            dist_to_slice = abs(center[f_idx] - f_val)
            nucleus_radius_in_fixed = size[f_idx] / 2.0
            if dist_to_slice > nucleus_radius_in_fixed:
                continue

            # Scale ellipse by how close the slice is to the nucleus center
            # (intersection of plane with ellipsoid)
            frac = dist_to_slice / nucleus_radius_in_fixed if nucleus_radius_in_fixed > 0 else 1.0
            scale = np.sqrt(max(0, 1 - frac ** 2))
            ell_width_scaled = ell_width * scale
            ell_height_scaled = ell_height * scale

            ellipse = Ellipse(
                (ell_center_h, ell_center_v),
                width=ell_width_scaled,
                height=ell_height_scaled,
                facecolor=color,
                edgecolor=color,
                alpha=0.25,
                linewidth=2,
            )
            ax.add_patch(ellipse)

            # Nucleus label
            ax.text(
                ell_center_h, ell_center_v, nuc_name,
                fontsize=9, fontweight="bold",
                color=color, ha="center", va="center",
                alpha=0.9,
            )

        # Plot contacts
        # Include contacts within a slab of +/- max_nucleus_radius around the slice
        max_radius = max(n["size"][f_idx] / 2.0 for n in THALAMIC_NUCLEI_MNI.values())
        slab_half = max(max_radius, 5.0)  # at least 5mm slab

        for _, row in contacts_df.iterrows():
            if not _has_valid_coords(row):
                continue
            coord = [float(row["x"]), float(row["y"]), float(row["z"])]
            if abs(coord[f_idx] - f_val) > slab_half:
                continue

            assigned = _assign_nucleus(row, nucleus_col)
            if assigned is not None and assigned in THALAMIC_NUCLEI_MNI:
                color = THALAMIC_NUCLEI_MNI[assigned]["color"]
                marker_size = 60
                edge_color = "white"
                zorder = 10
            else:
                color = _GRAY
                marker_size = 25
                edge_color = "none"
                zorder = 5

            ax.scatter(
                coord[h_idx], coord[v_idx],
                c=color, s=marker_size,
                edgecolors=edge_color, linewidth=0.8,
                alpha=0.9, zorder=zorder,
            )

        ax.set_xlabel(f"{h_axis.upper()} (mm)", fontsize=11)
        ax.set_ylabel(f"{v_axis.upper()} (mm)", fontsize=11)
        ax.set_title(slice_title, fontsize=13)
        ax.set_aspect("equal")

        # Set axis limits around the thalamus with margin
        margin = 15
        ax.set_xlim(thal_center[h_idx] - margin, thal_center[h_idx] + margin)
        ax.set_ylim(thal_center[v_idx] - margin, thal_center[v_idx] + margin)

        # Grid
        ax.grid(True, alpha=0.15, color="white")

    # Suptitle
    title_parts = ["Thalamic Atlas \u2014 2D Slices"]
    if patient_id:
        title_parts.append(f"({patient_id})")
    fig.suptitle(
        " ".join(title_parts),
        fontsize=15, color="white", y=1.02,
    )

    # Legend
    legend_elements = [
        Patch(facecolor=info["color"], label=nuc, alpha=0.7)
        for nuc, info in THALAMIC_NUCLEI_MNI.items()
    ]
    legend_elements.append(Patch(facecolor=_GRAY, label="Non-thalamic", alpha=0.7))
    fig.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=len(legend_elements),
        fontsize=9,
        facecolor=_BG_COLOR,
        edgecolor="white",
        labelcolor="white",
        bbox_to_anchor=(0.5, -0.02),
    )

    plt.tight_layout()
    if save_path:
        fig.savefig(
            save_path, dpi=300, bbox_inches="tight",
            facecolor=fig.get_facecolor(),
        )
        plt.close("all")
    return fig
