"""Gated HAN + Set Transformer combination with skip connection.

Paper §4.3, eqs 43–44.

g_i   = σ(W_comb [z_HAN; z_Set] + b_comb) ∈ R^d    (element-wise gate)
c_i   = LayerNorm(g_i ⊙ z_HAN + (1 − g_i) ⊙ z_Set + f_i)

The skip from f_i prevents over-smoothing (all assets converging to the
same representation after repeated message passing).
"""
import torch
import torch.nn as nn


class CrossAssetCombiner(nn.Module):
    """
    Args:
        d: hidden dimension
    """

    def __init__(self, d: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(d)

    def forward(
        self,
        z_han: torch.Tensor,
        z_set: torch.Tensor,
        f: torch.Tensor,
    ) -> torch.Tensor:
        """
        z_han: (B, N, d)  — HAN output
        z_set: (B, N, d)  — Set Transformer output
        f:     (B, N, d)  — fused embedding (skip connection)

        Returns c: (B, N, d)
        """
        g = self.gate(torch.cat([z_han, z_set], dim=-1))  # (B, N, d)
        c = self.norm(g * z_han + (1 - g) * z_set + f)
        return c
