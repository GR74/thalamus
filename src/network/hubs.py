"""Hub detection and classification for seizure network analysis.

Identifies provincial hubs (dominant within a community) and connector hubs
(bridging multiple communities) using a composite score from node strength,
betweenness centrality, and participation coefficient.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd

from src.config import PipelineConfig
from src.network.metrics import GraphMetrics, compute_metrics

THALAMIC_NUCLEI = {"ANT", "PuM", "CM", "MD"}


@dataclass
class HubResult:
    """Result of hub detection for a single graph snapshot."""

    hub_scores: dict[str, float] = field(default_factory=dict)
    hub_classification: dict[str, str] = field(default_factory=dict)
    provincial_hubs: list[str] = field(default_factory=list)
    connector_hubs: list[str] = field(default_factory=list)
    global_hub_score: dict[str, float] = field(default_factory=dict)


def _normalize_metric(metric_dict: dict[str, float]) -> dict[str, float]:
    """Normalize metric values to [0, 1] range.

    Parameters
    ----------
    metric_dict : dict[str, float]
        Raw metric values keyed by node name.

    Returns
    -------
    dict[str, float]
        Normalized values in [0, 1].
    """
    if not metric_dict:
        return {}

    values = np.array(list(metric_dict.values()))
    v_min = values.min()
    v_max = values.max()
    denom = v_max - v_min + 1e-10

    return {
        node: (val - v_min) / denom
        for node, val in metric_dict.items()
    }


def detect_hubs(
    G: nx.Graph,
    metrics: GraphMetrics,
    config: PipelineConfig | None = None,
) -> HubResult:
    """Detect and classify hubs in a brain network graph.

    Computes a composite hub score from normalized node strength, betweenness
    centrality, and participation coefficient. Nodes above the threshold
    percentile are classified as either connector hubs (high participation
    coefficient, bridging communities) or provincial hubs (low participation,
    dominant within their own community).

    Parameters
    ----------
    G : nx.Graph
        Weighted brain network graph.
    metrics : GraphMetrics
        Pre-computed graph metrics from ``compute_metrics``.
    config : PipelineConfig, optional
        Pipeline configuration. If provided, hub detection weights and
        thresholds are read from ``config.hub_detection``. Otherwise,
        defaults are used (w_strength=0.4, w_betweenness=0.3,
        w_participation=0.3, threshold_percentile=75,
        connector_threshold=0.3).

    Returns
    -------
    HubResult
        Hub scores, classifications, and lists of provincial/connector hubs.
    """
    if G.number_of_nodes() == 0:
        return HubResult()

    # Read weights and thresholds from config or use defaults
    if config is not None:
        w_strength = config.hub_detection.weight_strength
        w_betweenness = config.hub_detection.weight_betweenness
        w_participation = config.hub_detection.weight_participation
        threshold_percentile = config.hub_detection.threshold_percentile
        connector_threshold = config.hub_detection.connector_threshold
    else:
        w_strength = 0.4
        w_betweenness = 0.3
        w_participation = 0.3
        threshold_percentile = 75.0
        connector_threshold = 0.3

    # Normalize each metric to [0, 1]
    norm_strength = _normalize_metric(metrics.node_strength)
    norm_betweenness = _normalize_metric(metrics.betweenness)
    norm_participation = _normalize_metric(metrics.participation_coef)

    # Compute composite hub score
    nodes = list(G.nodes())
    hub_scores: dict[str, float] = {}
    for node in nodes:
        score = (
            w_strength * norm_strength.get(node, 0.0)
            + w_betweenness * norm_betweenness.get(node, 0.0)
            + w_participation * norm_participation.get(node, 0.0)
        )
        hub_scores[node] = score

    # Normalize composite scores to [0, 1] for global_hub_score
    global_hub_score = _normalize_metric(hub_scores)

    # Determine hub threshold
    score_values = list(hub_scores.values())
    hub_threshold = np.percentile(score_values, threshold_percentile)

    # Classify nodes
    hub_classification: dict[str, str] = {}
    provincial_hubs: list[str] = []
    connector_hubs: list[str] = []

    for node in nodes:
        if hub_scores[node] >= hub_threshold:
            # Hub -- check participation coefficient to sub-classify
            pc = metrics.participation_coef.get(node, 0.0)
            if pc > connector_threshold:
                hub_classification[node] = "connector_hub"
                connector_hubs.append(node)
            else:
                hub_classification[node] = "provincial_hub"
                provincial_hubs.append(node)
        else:
            hub_classification[node] = "non_hub"

    return HubResult(
        hub_scores=hub_scores,
        hub_classification=hub_classification,
        provincial_hubs=provincial_hubs,
        connector_hubs=connector_hubs,
        global_hub_score=global_hub_score,
    )


def compute_dynamic_hubs(
    graphs: list[nx.Graph],
    times: np.ndarray,
    config: PipelineConfig | None = None,
) -> pd.DataFrame:
    """Compute hub detection across a sequence of time-windowed graphs.

    For each graph, computes graph metrics and runs hub detection, then
    assembles results into a long-form DataFrame suitable for temporal
    analysis of hub dynamics.

    Parameters
    ----------
    graphs : list[nx.Graph]
        Sequence of weighted brain network graphs (one per time window).
    times : np.ndarray
        Time points corresponding to each graph.
    config : PipelineConfig, optional
        Pipeline configuration for hub detection parameters.

    Returns
    -------
    pd.DataFrame
        Columns: time, roi, tissue_type, hub_score, classification, is_hub.
    """
    rows: list[dict] = []

    for t_idx, (G, t) in enumerate(zip(graphs, times)):
        if G.number_of_nodes() == 0:
            continue

        gm = compute_metrics(G)
        hub_result = detect_hubs(G, gm, config)

        for roi in G.nodes():
            tissue_type = G.nodes[roi].get("tissue_type", "cortex")
            classification = hub_result.hub_classification.get(roi, "non_hub")
            hub_score = hub_result.hub_scores.get(roi, 0.0)

            rows.append({
                "time": t,
                "roi": roi,
                "tissue_type": tissue_type,
                "hub_score": hub_score,
                "classification": classification,
                "is_hub": classification != "non_hub",
            })

    return pd.DataFrame(rows)


def compare_interictal_ictal_hubs(
    interictal_hub_df: pd.DataFrame,
    ictal_hub_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compare hub status between interictal and ictal periods.

    Identifies nodes that emerge as hubs during seizures but are not hubs
    during interictal periods (emergent hubs), which may indicate key nodes
    in seizure propagation networks.

    Parameters
    ----------
    interictal_hub_df : pd.DataFrame
        Output of ``compute_dynamic_hubs`` for an interictal period.
        Expected columns: roi, tissue_type, hub_score, is_hub.
    ictal_hub_df : pd.DataFrame
        Output of ``compute_dynamic_hubs`` for an ictal period.
        Expected columns: roi, tissue_type, hub_score, is_hub.

    Returns
    -------
    pd.DataFrame
        Columns: roi, tissue_type, interictal_hub_score, ictal_hub_score,
        change, is_emergent_hub.
    """
    # Compute mean hub score per ROI for each condition
    interictal_mean = (
        interictal_hub_df.groupby("roi", observed=False)
        .agg(
            interictal_hub_score=("hub_score", "mean"),
            tissue_type=("tissue_type", "first"),
            interictal_is_hub=("is_hub", lambda x: x.any()),
        )
        .reset_index()
    )

    ictal_mean = (
        ictal_hub_df.groupby("roi", observed=False)
        .agg(
            ictal_hub_score=("hub_score", "mean"),
            ictal_is_hub=("is_hub", lambda x: x.any()),
        )
        .reset_index()
    )

    # Merge on ROI
    merged = pd.merge(interictal_mean, ictal_mean, on="roi", how="outer")

    # Fill missing values for ROIs present in only one condition
    merged["interictal_hub_score"] = merged["interictal_hub_score"].fillna(0.0)
    merged["ictal_hub_score"] = merged["ictal_hub_score"].fillna(0.0)
    merged["interictal_is_hub"] = merged["interictal_is_hub"].fillna(False)
    merged["ictal_is_hub"] = merged["ictal_is_hub"].fillna(False)

    # Fill tissue_type from ictal if missing from interictal
    if "tissue_type_x" in merged.columns:
        merged["tissue_type"] = merged["tissue_type_x"].fillna(
            merged.get("tissue_type_y", "unknown")
        )
        merged.drop(
            columns=[c for c in merged.columns if c.startswith("tissue_type_")],
            inplace=True,
        )
    elif "tissue_type" not in merged.columns:
        merged["tissue_type"] = "unknown"

    # Compute change and emergent hub status
    merged["change"] = merged["ictal_hub_score"] - merged["interictal_hub_score"]
    merged["is_emergent_hub"] = (~merged["interictal_is_hub"]) & merged["ictal_is_hub"]

    # Select and order final columns
    result = merged[
        [
            "roi",
            "tissue_type",
            "interictal_hub_score",
            "ictal_hub_score",
            "change",
            "is_emergent_hub",
        ]
    ].copy()

    return result.reset_index(drop=True)
