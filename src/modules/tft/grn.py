"""Gated Residual Network (GRN) and Gated Linear Unit (GLU).

Paper §2.2, eqs 8–11.

GRN(a, c) = LayerNorm(a + GLU(W1·ELU(W2·a + W3·c + b2) + b1))
GLU(γ)    = σ(W4·γ + b4) ⊙ (W5·γ + b5)

When σ(·) ≈ 0 the GRN reduces to identity (skip connection dominates).
When σ(·) ≈ 1 the full nonlinear path applies.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedLinearUnit(nn.Module):
    """GLU — eq 11."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.W4 = nn.Linear(d, d)
        self.W5 = nn.Linear(d, d)

    def forward(self, gamma: torch.Tensor) -> torch.Tensor:
        # gamma: (..., d) → (..., d)
        return torch.sigmoid(self.W4(gamma)) * self.W5(gamma)


class GatedResidualNetwork(nn.Module):
    """GRN — eqs 8–10.

    Args:
        d:        primary input / output dimension
        d_context: context vector dimension (0 = no context)
        dropout:  applied to η₂ before the linear layer
    """

    def __init__(self, d: int, d_context: int = 0, dropout: float = 0.0) -> None:
        super().__init__()
        self.d = d
        self.d_context = d_context

        # η₂ = ELU(W2·a + W3·c + b2)
        self.W2 = nn.Linear(d, d)
        self.W3 = nn.Linear(d_context, d, bias=False) if d_context > 0 else None

        # η₁ = W1·η₂ + b1
        self.W1 = nn.Linear(d, d)

        self.dropout = nn.Dropout(dropout)
        self.glu = GatedLinearUnit(d)
        self.norm = nn.LayerNorm(d)

    def forward(self, a: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
        """
        a: (..., d)
        c: (..., d_context) or None
        → (..., d)
        """
        eta2 = self.W2(a)
        if self.W3 is not None and c is not None:
            eta2 = eta2 + self.W3(c)
        eta2 = F.elu(eta2)
        eta2 = self.dropout(eta2)
        eta1 = self.W1(eta2)
        return self.norm(a + self.glu(eta1))
