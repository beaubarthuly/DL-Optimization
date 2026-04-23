"""Heterogeneous Graph Attention Network (HAN) — cross-asset Module 3 graph path.

Paper §4.1, eqs 36–40.

Two-level attention:
  1. Node-level: for each edge type e, each node i attends to its type-e neighbors
     using LeakyReLU-gated coefficients (eqs 37–38).
  2. Semantic-level: across edge types, a second attention decides which relationship
     category matters most for each asset (eqs 39–40).

This file avoids PyG dependency for clarity; call with dense adjacency matrices
per edge type. For large N a sparse implementation (see graph_builder.py) is faster.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class NodeLevelGAT(nn.Module):
    """Single GAT layer for one edge type.

    Args:
        d:       hidden dimension
        dropout: applied to attention coefficients
    """

    def __init__(self, d: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.W = nn.Linear(d, d, bias=False)
        self.a = nn.Linear(2 * d, 1, bias=False)
        self.leaky = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.Sigmoid()

    def forward(self, F: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        F:   (B, N, d)   — node features
        adj: (B, N, N) or (N, N)  — binary adjacency for this edge type

        Returns z^(e): (B, N, d)
        """
        B, N, d = F.shape
        Wf = self.W(F)  # (B, N, d)

        # Compute attention logits for all pairs (B, N, N)
        Wf_i = Wf.unsqueeze(2).expand(-1, -1, N, -1)  # (B, N, N, d)
        Wf_j = Wf.unsqueeze(1).expand(-1, N, -1, -1)  # (B, N, N, d)
        e = self.leaky(self.a(torch.cat([Wf_i, Wf_j], dim=-1)).squeeze(-1))  # (B, N, N)

        # Mask non-neighbors with -inf before softmax
        if adj.dim() == 2:
            adj = adj.unsqueeze(0).expand(B, -1, -1)
        mask = adj == 0
        e = e.masked_fill(mask, float("-inf"))
        alpha = torch.softmax(e, dim=-1)  # (B, N, N)
        alpha = self.dropout(alpha)
        # Replace NaN rows (fully masked nodes) with 0
        alpha = torch.nan_to_num(alpha, nan=0.0)

        # Aggregate (eq 38)
        z = self.activation(torch.bmm(alpha, Wf))  # (B, N, d)
        return z


class HeterogeneousGraphAttentionNetwork(nn.Module):
    """HAN with E edge types and semantic-level attention across edge types.

    Args:
        d:          hidden dimension
        n_edge_types: E (e.g. 4: sector, protocol_dep, correlation, liquidity)
        dropout:    applied inside GAT and to semantic weights
    """

    def __init__(self, d: int, n_edge_types: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.E = n_edge_types

        # One GAT per edge type
        self.gats = nn.ModuleList([NodeLevelGAT(d, dropout=dropout) for _ in range(n_edge_types)])

        # Semantic-level attention (eqs 39–40)
        self.W_s = nn.Linear(d, d)
        self.q = nn.Parameter(torch.randn(d) * 0.02)
        self.norm = nn.LayerNorm(d)

    def forward(
        self,
        F: torch.Tensor,
        adjs: list[torch.Tensor],
    ) -> torch.Tensor:
        """
        F:    (B, N, d)          — fused asset embeddings f_i
        adjs: list of E (N, N)   — adjacency matrix per edge type

        Returns z_HAN: (B, N, d)
        """
        # Node-level: one aggregation per edge type
        z_per_type = [gat(F, adj) for gat, adj in zip(self.gats, adjs)]  # E × (B, N, d)

        # Semantic-level (eq 39)
        # Score each edge-type representation
        z_stack = torch.stack(z_per_type, dim=2)  # (B, N, E, d)
        tanh_out = torch.tanh(self.W_s(z_stack))  # (B, N, E, d)
        scores = torch.einsum("bned,d->bne", tanh_out, self.q)  # (B, N, E)
        beta = torch.softmax(scores, dim=-1)  # (B, N, E)

        # Weighted sum (eq 40)
        z_han = (beta.unsqueeze(-1) * z_stack).sum(dim=2)  # (B, N, d)
        return self.norm(z_han)
