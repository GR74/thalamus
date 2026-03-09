"""ROI-level connectivity aggregation.

Aggregates channel-pair connectivity into ROI-pair connectivity
for interpretable network analysis.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.connectivity.core import ConnectivityResult


@dataclass
class ROIConnectivityResult:
    adjacency: np.ndarray       # (n_windows, n_rois, n_rois, n_bands)
    roi_names: list[str]
    times: np.ndarray           # (n_windows,)
    bands: list[str]
    metric: str


def aggregate_to_roi(
    conn: ConnectivityResult,
    roi_mapping: dict[str, list[str]],
) -> ROIConnectivityResult:
    """Aggregate channel-level connectivity to ROI level.

    For each ROI pair, averages connectivity across all channel pairs
    mapping to those ROIs.

    Parameters
    ----------
    conn : ConnectivityResult
        Channel-level connectivity.
    roi_mapping : dict[str, list[str]]
        ROI name -> list of channel names.

    Returns
    -------
    ROIConnectivityResult
    """
    ch_to_idx = {ch: i for i, ch in enumerate(conn.ch_names)}
    roi_names = sorted(roi_mapping.keys())
    n_rois = len(roi_names)
    n_windows = conn.adjacency.shape[0]
    n_bands = conn.adjacency.shape[3]

    roi_adj = np.zeros((n_windows, n_rois, n_rois, n_bands))

    for ri, roi_a in enumerate(roi_names):
        chs_a = [ch for ch in roi_mapping[roi_a] if ch in ch_to_idx]
        for rj, roi_b in enumerate(roi_names):
            chs_b = [ch for ch in roi_mapping[roi_b] if ch in ch_to_idx]
            if not chs_a or not chs_b:
                continue

            # Collect all channel-pair values
            idx_a = [ch_to_idx[ch] for ch in chs_a]
            idx_b = [ch_to_idx[ch] for ch in chs_b]

            pairs_values = []
            for ia in idx_a:
                for ib in idx_b:
                    if ia != ib:
                        pairs_values.append(conn.adjacency[:, ia, ib, :])

            if pairs_values:
                roi_adj[:, ri, rj, :] = np.mean(pairs_values, axis=0)

    return ROIConnectivityResult(
        adjacency=roi_adj,
        roi_names=roi_names,
        times=conn.times,
        bands=conn.bands,
        metric=conn.metric,
    )
