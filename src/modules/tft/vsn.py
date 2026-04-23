"""Variable Selection Network (VSN).

Paper §2.4, eqs 17–19.

At each time step the VSN computes softmax weights over M modalities,
conditioned on static context c_s, then returns the weighted sum of
per-modality GRN outputs. These weights are the primary interpretability
output of Module 1.
"""
import torch
import torch.nn as nn

from .grn import GatedResidualNetwork


class VariableSelectionNetwork(nn.Module):
    """VSN for M modalities of shared dimension d.

    Args:
        d:        shared hidden dimension
        M:        number of modalities
        d_context: dimension of static context c_s
        dropout:  applied inside each GRN
    """

    def __init__(self, d: int, M: int, d_context: int = 0, dropout: float = 0.0) -> None:
        super().__init__()
        self.d = d
        self.M = M

        # GRN that maps [Ξ_t, c_s] → v_t ∈ R^M  (softmax selection weights)
        self.grn_select = GatedResidualNetwork(M * d, d_context=d_context, dropout=dropout)
        self.select_proj = nn.Linear(M * d, M)  # project to M scalars before softmax

        # Per-modality GRN (each modality gets its own nonlinear transform)
        self.grn_modality = nn.ModuleList([
            GatedResidualNetwork(d, dropout=dropout) for _ in range(M)
        ])

    def forward(
        self,
        xi: list[torch.Tensor],
        c_s: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """
        xi:  list of M tensors, each (..., d)  — projected modality embeddings
        c_s: (..., d_context) or None

        Returns:
            xi_tilde:     (..., d)  — weighted combination (eq 19)
            v:            (..., M)  — selection weights (interpretability output)
            xi_j_tilde:   list of M (..., d) — per-modality GRN outputs (used by fusion module)
        """
        # Concatenate all modalities: (..., M*d)
        Xi = torch.cat(xi, dim=-1)

        # Compute selection weights (eq 17)
        grn_out = self.grn_select(Xi, c_s)
        v = torch.softmax(self.select_proj(grn_out), dim=-1)  # (..., M)

        # Per-modality GRN transforms (eq 18)
        xi_j_tilde = [self.grn_modality[j](xi[j]) for j in range(self.M)]

        # Weighted combination (eq 19)
        xi_tilde = sum(
            v[..., j : j + 1] * xi_j_tilde[j] for j in range(self.M)
        )  # (..., d)

        return xi_tilde, v, xi_j_tilde
