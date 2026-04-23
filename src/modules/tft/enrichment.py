"""Static Enrichment layer.

Paper §2.6, eq 23.

θ(t, n) = GRN_θ(φ̃(t, n), c_e)

Injects static asset identity into every temporal position after the LSTM
so that the same price pattern is interpreted differently per asset type.
"""
import torch
import torch.nn as nn

from .grn import GatedResidualNetwork


class StaticEnrichment(nn.Module):
    """
    Args:
        d: hidden dimension
        d_context: dimension of c_e (= d for our architecture)
    """

    def __init__(self, d: int, d_context: int) -> None:
        super().__init__()
        self.grn = GatedResidualNetwork(d, d_context=d_context)

    def forward(self, phi: torch.Tensor, c_e: torch.Tensor) -> torch.Tensor:
        """
        phi:  (B*N, T+tau, d)  — LSTM gated output
        c_e:  (B*N, d_context) — static enrichment context

        Returns theta: (B*N, T+tau, d)
        """
        # Broadcast c_e across time dimension
        c_e_expanded = c_e.unsqueeze(1).expand_as(phi)  # (B*N, T+tau, d)
        return self.grn(phi, c_e_expanded)
