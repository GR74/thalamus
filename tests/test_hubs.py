"""Tests for hub detection and classification module."""

import networkx as nx
import numpy as np
import pandas as pd

from src.network.hubs import (
    detect_hubs,
    compute_dynamic_hubs,
    compare_interictal_ictal_hubs,
    HubResult,
)
from src.network.metrics import compute_metrics


def _make_star_graph(n_leaves: int = 5) -> nx.Graph:
    """Create a weighted star graph with tissue_type attributes."""
    G = nx.star_graph(n_leaves)
    for u, v in G.edges():
        G[u][v]["weight"] = 1.0
    for node in G.nodes():
        G.nodes[node]["tissue_type"] = "cortex"
    G.nodes[0]["tissue_type"] = "thalamus"
    return G


def _make_simple_graph_sequence(n_graphs: int = 3) -> list[nx.Graph]:
    """Create a sequence of simple weighted graphs for dynamic hub tests."""
    graphs = []
    for i in range(n_graphs):
        G = nx.Graph()
        nodes = [f"ROI_{j}" for j in range(6)]
        for node in nodes:
            G.add_node(node, tissue_type="thalamus" if "0" in node else "cortex")
        # Connect all pairs with varying weight
        for j in range(len(nodes)):
            for k in range(j + 1, len(nodes)):
                G.add_edge(nodes[j], nodes[k], weight=0.5 + 0.1 * (i + j))
        graphs.append(G)
    return graphs


def test_detect_hubs_known_hub():
    """Star graph center node should be detected as a hub."""
    G = _make_star_graph(5)
    metrics = compute_metrics(G)
    hub_result = detect_hubs(G, metrics)

    assert isinstance(hub_result, HubResult)
    # Center node (0) should have the highest hub score
    center_score = hub_result.hub_scores[0]
    for node in range(1, 6):
        assert center_score >= hub_result.hub_scores[node], (
            f"Center score {center_score} should be >= leaf score "
            f"{hub_result.hub_scores[node]}"
        )
    # Center should be classified as a hub
    assert hub_result.hub_classification[0] in ("connector_hub", "provincial_hub")


def test_detect_hubs_empty_graph():
    """Empty graph should produce an empty HubResult."""
    G = nx.Graph()
    metrics = compute_metrics(G)
    hub_result = detect_hubs(G, metrics)

    assert isinstance(hub_result, HubResult)
    assert hub_result.hub_scores == {}
    assert hub_result.hub_classification == {}
    assert hub_result.provincial_hubs == []
    assert hub_result.connector_hubs == []
    assert hub_result.global_hub_score == {}


def test_hub_classification_types():
    """Every node should be classified as connector_hub, provincial_hub, or non_hub."""
    G = _make_star_graph(5)
    metrics = compute_metrics(G)
    hub_result = detect_hubs(G, metrics)

    valid_types = {"connector_hub", "provincial_hub", "non_hub"}
    for node in G.nodes():
        assert node in hub_result.hub_classification
        assert hub_result.hub_classification[node] in valid_types, (
            f"Node {node} has invalid classification: "
            f"{hub_result.hub_classification[node]}"
        )

    # Every connector hub should appear in connector_hubs list
    for node, cls in hub_result.hub_classification.items():
        if cls == "connector_hub":
            assert node in hub_result.connector_hubs
        elif cls == "provincial_hub":
            assert node in hub_result.provincial_hubs
        else:
            assert node not in hub_result.connector_hubs
            assert node not in hub_result.provincial_hubs


def test_dynamic_hubs_dataframe():
    """compute_dynamic_hubs should return a DataFrame with expected columns."""
    graphs = _make_simple_graph_sequence(3)
    times = np.array([0.0, 1.0, 2.0])
    df = compute_dynamic_hubs(graphs, times)

    assert isinstance(df, pd.DataFrame)
    expected_columns = {"time", "roi", "tissue_type", "hub_score", "classification", "is_hub"}
    assert expected_columns.issubset(set(df.columns)), (
        f"Missing columns: {expected_columns - set(df.columns)}"
    )
    # Should have 6 ROIs x 3 time points = 18 rows
    assert len(df) == 6 * 3
    # All classification values should be valid
    valid_types = {"connector_hub", "provincial_hub", "non_hub"}
    assert set(df["classification"].unique()).issubset(valid_types)
    # is_hub should be boolean
    assert df["is_hub"].dtype == bool
    # Times should match input
    assert sorted(df["time"].unique()) == [0.0, 1.0, 2.0]


def test_compare_interictal_ictal():
    """compare_interictal_ictal_hubs should detect emergent hubs correctly."""
    # Build interictal DataFrame: ROI_A is not a hub, ROI_B is a hub
    interictal_df = pd.DataFrame({
        "time": [0.0, 0.0, 1.0, 1.0],
        "roi": ["ROI_A", "ROI_B", "ROI_A", "ROI_B"],
        "tissue_type": ["cortex", "thalamus", "cortex", "thalamus"],
        "hub_score": [0.1, 0.8, 0.15, 0.75],
        "classification": ["non_hub", "connector_hub", "non_hub", "connector_hub"],
        "is_hub": [False, True, False, True],
    })

    # Build ictal DataFrame: ROI_A becomes a hub, ROI_B remains a hub
    ictal_df = pd.DataFrame({
        "time": [0.0, 0.0, 1.0, 1.0],
        "roi": ["ROI_A", "ROI_B", "ROI_A", "ROI_B"],
        "tissue_type": ["cortex", "thalamus", "cortex", "thalamus"],
        "hub_score": [0.85, 0.9, 0.80, 0.85],
        "classification": ["connector_hub", "connector_hub", "connector_hub", "connector_hub"],
        "is_hub": [True, True, True, True],
    })

    result = compare_interictal_ictal_hubs(interictal_df, ictal_df)

    assert isinstance(result, pd.DataFrame)
    expected_columns = {
        "roi", "tissue_type", "interictal_hub_score",
        "ictal_hub_score", "change", "is_emergent_hub",
    }
    assert expected_columns.issubset(set(result.columns))

    # ROI_A should be an emergent hub (not hub interictal, hub ictal)
    roi_a = result[result["roi"] == "ROI_A"].iloc[0]
    assert roi_a["is_emergent_hub"] is True or roi_a["is_emergent_hub"] == True

    # ROI_B should NOT be emergent (was already a hub interictal)
    roi_b = result[result["roi"] == "ROI_B"].iloc[0]
    assert roi_b["is_emergent_hub"] is False or roi_b["is_emergent_hub"] == False

    # Change should be positive for both since ictal scores are higher
    assert roi_a["change"] > 0
    assert roi_b["change"] > 0
