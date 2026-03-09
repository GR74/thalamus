"""Graph-theoretic metrics for brain networks.

Includes participation coefficient via manual computation
(avoids hard bctpy dependency).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd


@dataclass
class GraphMetrics:
    node_strength: dict[str, float] = field(default_factory=dict)
    betweenness: dict[str, float] = field(default_factory=dict)
    eigenvector: dict[str, float] = field(default_factory=dict)
    clustering: dict[str, float] = field(default_factory=dict)
    participation_coef: dict[str, float] = field(default_factory=dict)
    modularity: float = 0.0
    communities: list[set[str]] = field(default_factory=list)


def _participation_coefficient(
    G: nx.Graph, communities: list[set[str]],
) -> dict[str, float]:
    """Compute participation coefficient for each node.

    P_i = 1 - sum_m (k_im / k_i)^2

    where k_im = edges from node i to community m, k_i = total degree of i.
    High P means the node connects across many communities.
    """
    # Map node -> community index
    node_to_comm = {}
    for c_idx, comm in enumerate(communities):
        for node in comm:
            node_to_comm[node] = c_idx

    pc = {}
    for node in G.nodes():
        ki = G.degree(node, weight="weight")
        if ki == 0:
            pc[node] = 0.0
            continue

        # Count strength to each community
        comm_strength = {}
        for neighbor in G.neighbors(node):
            c = node_to_comm.get(neighbor, -1)
            w = G[node][neighbor].get("weight", 1.0)
            comm_strength[c] = comm_strength.get(c, 0) + w

        sum_sq = sum((kim / ki) ** 2 for kim in comm_strength.values())
        pc[node] = 1.0 - sum_sq

    return pc


def compute_metrics(G: nx.Graph) -> GraphMetrics:
    """Compute all graph metrics for a single graph.

    Parameters
    ----------
    G : nx.Graph
        Weighted graph.

    Returns
    -------
    GraphMetrics
    """
    if G.number_of_nodes() == 0:
        return GraphMetrics()

    # Node strength (weighted degree)
    node_strength = dict(G.degree(weight="weight"))

    # Betweenness centrality
    if G.number_of_edges() > 0:
        betweenness = nx.betweenness_centrality(G, weight="weight", normalized=True)
    else:
        betweenness = {n: 0.0 for n in G.nodes()}

    # Eigenvector centrality
    try:
        eigenvector = nx.eigenvector_centrality(G, max_iter=1000, weight="weight")
    except (nx.NetworkXError, nx.PowerIterationFailedConvergence):
        eigenvector = {n: 0.0 for n in G.nodes()}

    # Clustering coefficient
    clustering = nx.clustering(G, weight="weight")

    # Community detection + modularity
    try:
        from networkx.algorithms.community import greedy_modularity_communities, modularity
        communities_frozen = greedy_modularity_communities(G, weight="weight")
        communities = [set(c) for c in communities_frozen]
        mod_value = modularity(G, communities, weight="weight")
    except Exception:
        communities = [set(G.nodes())]
        mod_value = 0.0

    # Participation coefficient
    participation = _participation_coefficient(G, communities)

    return GraphMetrics(
        node_strength=node_strength,
        betweenness=betweenness,
        eigenvector=eigenvector,
        clustering=clustering,
        participation_coef=participation,
        modularity=mod_value,
        communities=communities,
    )


def compute_dynamic_metrics(
    graphs: list[nx.Graph],
    times: np.ndarray,
) -> pd.DataFrame:
    """Compute metrics for a sequence of graphs.

    Returns
    -------
    pd.DataFrame
        Long-form table: time, roi, metric_name, value.
    """
    rows = []
    metric_names = [
        "node_strength", "betweenness", "eigenvector",
        "clustering", "participation_coef",
    ]

    for t_idx, (G, t) in enumerate(zip(graphs, times)):
        gm = compute_metrics(G)

        for metric_name in metric_names:
            metric_dict = getattr(gm, metric_name)
            for roi, value in metric_dict.items():
                rows.append({
                    "time": t,
                    "window_idx": t_idx,
                    "roi": roi,
                    "metric": metric_name,
                    "value": value,
                    "tissue_type": G.nodes[roi].get("tissue_type", "unknown"),
                })

        # Add modularity as a global metric
        rows.append({
            "time": t,
            "window_idx": t_idx,
            "roi": "_global_",
            "metric": "modularity",
            "value": gm.modularity,
            "tissue_type": "global",
        })

    return pd.DataFrame(rows)
