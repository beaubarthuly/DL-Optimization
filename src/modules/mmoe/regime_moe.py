"""Regime-Aware Mixture of Experts — Module 4 (§5, eqs 45–49).

K=3 experts (feed-forward networks) specialize on different market regimes
(trending, crash, range-bound) through training — not by explicit supervision.

The gate uses:
  ρ   — observable regime features (realized vol, BTC dominance, funding rates, breadth)
  c̄   — mean-pooled portfolio context from cross-asset module

Load-balancing loss (eq 49) prevents routing collapse (gate always picks one expert).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):
    """Single feed-forward expert — eq 45."""

    def __init__(self, d: int, d_ff: int | None = None) -> None:
        super().__init__()
        d_ff = d_ff or 4 * d
        self.net = nn.Sequential(
            nn.Linear(d, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RegimeMMoE(nn.Module):
    """Regime-conditioned soft Mixture of Experts.

    Args:
        d:        hidden dimension
        K:        number of experts
        d_regime: dimension of observable regime features ρ
    """

    def __init__(self, d: int, K: int = 3, d_regime: int = 8) -> None:
        super().__init__()
        self.K = K
        self.experts = nn.ModuleList([Expert(d) for _ in range(K)])
        # Gate: [ρ; c̄] → K expert weights (eq 47)
        self.gate = nn.Linear(d_regime + d, K)

    def forward(
        self,
        c: torch.Tensor,
        rho: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        c:   (B, N, d)    — cross-asset contextual embeddings c_i
        rho: (B, d_regime) — observable regime features

        Returns:
            a:     (B, N, d)   — regime-adapted embeddings a_i  (eq 48)
            g:     (B, K)      — expert weights (for balance loss)
        """
        B, N, d = c.shape

        # Mean-pooled portfolio context c̄ (eq 46)
        c_bar = c.mean(dim=1)  # (B, d)

        # Gate (eq 47)
        gate_input = torch.cat([rho, c_bar], dim=-1)  # (B, d_regime + d)
        g = torch.softmax(self.gate(gate_input), dim=-1)  # (B, K)

        # Expert outputs
        expert_out = torch.stack([exp(c) for exp in self.experts], dim=-1)  # (B, N, d, K)

        # Weighted sum (eq 48)
        a = (expert_out * g.view(B, 1, 1, self.K)).sum(dim=-1)  # (B, N, d)

        return a, g

    @staticmethod
    def balance_loss(g: torch.Tensor, lambda_bal: float = 0.01) -> torch.Tensor:
        """Load-balancing loss — eq 49.

        Penalizes routing collapse by encouraging uniform expert usage.
        """
        K = g.shape[-1]
        return lambda_bal * K * g.var(dim=-1).mean()
