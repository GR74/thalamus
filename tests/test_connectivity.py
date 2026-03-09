"""Tests for connectivity and network modules."""

import numpy as np
import pytest
import networkx as nx

from src.preprocessing.pipeline import preprocess
from src.connectivity.core import compute_connectivity
from src.connectivity.roi import aggregate_to_roi
from src.network.build import build_graph
from src.network.metrics import compute_metrics


@pytest.fixture(scope="module")
def preproc_raw(synthetic_result, config):
    contacts = synthetic_result.contacts
    return preprocess(synthetic_result.raw.copy(), contacts, config)


@pytest.fixture(scope="module")
def conn_result(preproc_raw, synthetic_result, config):
    sz = synthetic_result.seizures.iloc[0]
    tmin = max(0, sz["onset_time"] - 5)
    tmax = min(preproc_raw.raw.times[-1], sz["end_time"] + 5)
    return compute_connectivity(preproc_raw.raw, tmin, tmax, config)


def test_connectivity_shape(conn_result, preproc_raw, config):
    n_ch = len(preproc_raw.raw.ch_names)
    n_bands = len(config.frequency_bands.as_dict())
    assert conn_result.adjacency.shape[1] == n_ch
    assert conn_result.adjacency.shape[2] == n_ch
    assert conn_result.adjacency.shape[3] == n_bands


def test_connectivity_has_windows(conn_result):
    assert conn_result.adjacency.shape[0] > 0
    assert len(conn_result.times) == conn_result.adjacency.shape[0]


def test_connectivity_bands(conn_result, config):
    assert conn_result.bands == list(config.frequency_bands.as_dict().keys())


def test_roi_aggregation(conn_result):
    roi_mapping = {
        "SOZ": [conn_result.ch_names[0]],
        "other": conn_result.ch_names[1:3],
    }
    roi_conn = aggregate_to_roi(conn_result, roi_mapping)
    assert roi_conn.adjacency.shape[1] == 2  # 2 ROIs
    assert roi_conn.adjacency.shape[2] == 2


def test_graph_build(conn_result, config):
    roi_mapping = {
        "A": conn_result.ch_names[:5],
        "B": conn_result.ch_names[5:10],
        "C": conn_result.ch_names[10:15],
    }
    roi_conn = aggregate_to_roi(conn_result, roi_mapping)
    G = build_graph(roi_conn, 0, roi_conn.bands[0], config)
    assert isinstance(G, nx.Graph)
    assert G.number_of_nodes() == 3


def test_graph_metrics():
    G = nx.Graph()
    G.add_node("A", tissue_type="cortex")
    G.add_node("B", tissue_type="thalamus")
    G.add_node("C", tissue_type="cortex")
    G.add_edge("A", "B", weight=0.5)
    G.add_edge("B", "C", weight=0.3)
    G.add_edge("A", "C", weight=0.8)

    gm = compute_metrics(G)
    assert len(gm.node_strength) == 3
    assert len(gm.betweenness) == 3
    assert len(gm.participation_coef) == 3
    assert gm.modularity is not None


def test_graph_metrics_empty():
    G = nx.Graph()
    gm = compute_metrics(G)
    assert gm.modularity == 0.0
    assert len(gm.node_strength) == 0
