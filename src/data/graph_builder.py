"""Build heterogeneous asset graph adjacency matrices.

Paper §4.1 — edge types: sector, protocol_dep, correlation, liquidity

Returns a list of E adjacency matrices (N, N) matching the HAN edge-type order:
  [adj_sector, adj_protocol_dep, adj_correlation, adj_liquidity]

Call build() after loading the universe config. Correlation edges are computed
from the actual return data (requires processed data); the others come from
the universe config.
"""
from __future__ import annotations

import torch

from .universe import Universe


EDGE_TYPES = ["sector", "protocol_dep", "correlation", "liquidity"]


def build(
    universe: Universe,
    corr_matrix: torch.Tensor | None = None,
    corr_threshold: float = 0.75,
) -> list[torch.Tensor]:
    """
    universe:       Universe object with sector_map, graph config
    corr_matrix:    (N, N) empirical return correlation matrix (from training data)
    corr_threshold: τ for C7 and correlation edges

    Returns list of 4 adjacency matrices, each (N, N), for HAN.
    """
    N = universe.N

    # ── Sector edges ──────────────────────────────────────────────────────────
    adj_sector = torch.zeros(N, N)
    for _, idx_list in universe.sector_map.items():
        for i in idx_list:
            for j in idx_list:
                if i != j:
                    adj_sector[i, j] = 1.0

    # ── Protocol dependency edges (from universe config graph.protocol_deps) ──
    adj_protocol = torch.zeros(N, N)
    a2i = universe.asset_to_idx
    protocol_deps = universe.static_features.get("__graph_protocol_deps__", [])
    for child, parent in protocol_deps:
        if child in a2i and parent in a2i:
            adj_protocol[a2i[child], a2i[parent]] = 1.0
            adj_protocol[a2i[parent], a2i[child]] = 1.0  # bidirectional

    # ── Correlation edges ────────────────────────────────────────────────────
    adj_corr = torch.zeros(N, N)
    if corr_matrix is not None:
        adj_corr = (corr_matrix.abs() > corr_threshold).float()
        adj_corr.fill_diagonal_(0.0)  # no self-loops

    # ── Liquidity edges (from universe config graph.liquidity_pairs) ─────────
    adj_liquidity = torch.zeros(N, N)
    liquidity_pairs = universe.static_features.get("__graph_liquidity_pairs__", [])
    for pair in liquidity_pairs:
        if len(pair) == 2:
            i_str, j_str = pair
            if i_str in a2i and j_str in a2i:
                i, j = a2i[i_str], a2i[j_str]
                adj_liquidity[i, j] = 1.0
                adj_liquidity[j, i] = 1.0

    return [adj_sector, adj_protocol, adj_corr, adj_liquidity]
