"""Graph construction from ROI connectivity matrices.

Uses adaptive thresholding to ensure thalamic nodes retain edges
despite typically weaker thalamo-cortical connectivity compared
to cortico-cortical connectivity.
"""

from __future__ import annotations

import networkx as nx
import numpy as np

from src.config import PipelineConfig
from src.connectivity.roi import ROIConnectivityResult


def build_graph(
    roi_conn: ROIConnectivityResult,
    window_idx: int,
    band: str,
    config: PipelineConfig,
    roi_metadata: dict[str, dict] | None = None,
) -> nx.Graph:
    """Build a weighted networkx graph from ROI connectivity.

    Uses a two-pass approach:
    1. Global threshold at configured percentile to set baseline.
    2. Guarantee each node retains at least its top-K strongest edges
       (K = min_edges_per_node) so thalamic nodes aren't isolated.

    Parameters
    ----------
    roi_conn : ROIConnectivityResult
    window_idx : int
        Index of the time window.
    band : str
        Frequency band name.
    config : PipelineConfig
    roi_metadata : dict, optional
        ROI name -> dict with 'tissue_type', 'x', 'y', 'z', etc.

    Returns
    -------
    nx.Graph
        Weighted graph with node attributes.
    """
    band_idx = roi_conn.bands.index(band)
    matrix = roi_conn.adjacency[window_idx, :, :, band_idx].copy()

    # Symmetrize (take max of upper/lower triangle)
    matrix = np.maximum(matrix, matrix.T)

    # Global threshold
    upper_tri = matrix[np.triu_indices_from(matrix, k=1)]
    nonzero = upper_tri[upper_tri > 0]
    if len(nonzero) > 0:
        global_threshold = np.percentile(nonzero, config.network.threshold_percentile)
    else:
        global_threshold = 0

    G = nx.Graph()

    # Add nodes with attributes
    thalamic_nuclei = {"ANT", "PuM", "CM", "MD"}
    n_rois = len(roi_conn.roi_names)
    for i, roi in enumerate(roi_conn.roi_names):
        attrs = {"label": roi}
        if roi in thalamic_nuclei:
            attrs["tissue_type"] = "thalamus"
        else:
            attrs["tissue_type"] = "cortex"

        if roi_metadata and roi in roi_metadata:
            attrs.update(roi_metadata[roi])

        G.add_node(roi, **attrs)

    # Pass 1: Add edges above threshold (tissue-aware)
    # Lower threshold for thalamo-cortical edges to preserve these connections
    thal_cortical_threshold = global_threshold * 0.6
    for i in range(n_rois):
        for j in range(i + 1, n_rois):
            weight = matrix[i, j]
            ri, rj = roi_conn.roi_names[i], roi_conn.roi_names[j]
            is_thal_cortical = (
                (ri in thalamic_nuclei) != (rj in thalamic_nuclei)
            )
            thresh = thal_cortical_threshold if is_thal_cortical else global_threshold
            if weight > thresh:
                G.add_edge(ri, rj, weight=float(weight))

    # Pass 2: Ensure each node has at least min_edges_per_node connections
    # This prevents thalamic nodes from being isolated
    min_edges = 2
    for i, roi in enumerate(roi_conn.roi_names):
        if G.degree(roi) >= min_edges:
            continue
        # Find strongest edges for this node that aren't already in the graph
        row = matrix[i, :].copy()
        row[i] = 0  # no self-loops
        sorted_j = np.argsort(row)[::-1]
        added = 0
        for j in sorted_j:
            if added >= min_edges - G.degree(roi):
                break
            other = roi_conn.roi_names[j]
            if not G.has_edge(roi, other) and row[j] > 0:
                G.add_edge(roi, other, weight=float(row[j]))
                added += 1

    return G


def build_dynamic_graphs(
    roi_conn: ROIConnectivityResult,
    band: str,
    config: PipelineConfig,
    roi_metadata: dict[str, dict] | None = None,
) -> list[nx.Graph]:
    """Build a graph for each time window."""
    return [
        build_graph(roi_conn, w, band, config, roi_metadata)
        for w in range(len(roi_conn.times))
    ]
