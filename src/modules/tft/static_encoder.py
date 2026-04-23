"""Static Covariate Encoder — produces four context vectors.

Paper §2.3, eqs 12–16.

Inputs: static metadata s_i ∈ R^n_s
Outputs:
    c_s  — context for temporal variable selection
    c_e  — context for static enrichment
    c_c  — LSTM cell state initialization
    c_h  — LSTM hidden state initialization
"""
import torch
import torch.nn as nn

from .grn import GatedResidualNetwork
from .vsn import VariableSelectionNetwork


class StaticCovariateEncoder(nn.Module):
    """Encodes static per-asset metadata into four GRN context vectors.

    Args:
        d_static: dimension of raw static covariate vector s_i
        d:        shared hidden dimension
    """

    def __init__(self, d_static: int, d: int) -> None:
        super().__init__()
        # Variable-select across static features
        # Treat each static feature as its own "modality" of dim 1 → project to d first
        self.static_proj = nn.Linear(d_static, d)
        self.vsn_static = VariableSelectionNetwork(d, M=1)  # single "modality" for simplicity

        # Four GRNs producing the four context vectors
        self.grn_cs = GatedResidualNetwork(d)
        self.grn_ce = GatedResidualNetwork(d)
        self.grn_cc = GatedResidualNetwork(d)
        self.grn_ch = GatedResidualNetwork(d)

    def forward(
        self, s: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        s: (B, N, d_static)  — per-asset static covariates

        Returns (c_s, c_e, c_c, c_h), each (B, N, d).
        """
        zeta = self.static_proj(s)          # (B, N, d)
        zeta, _, _ = self.vsn_static([zeta])

        c_s = self.grn_cs(zeta)
        c_e = self.grn_ce(zeta)
        c_c = self.grn_cc(zeta)
        c_h = self.grn_ch(zeta)

        return c_s, c_e, c_c, c_h
