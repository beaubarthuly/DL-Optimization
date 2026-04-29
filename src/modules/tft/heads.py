"""Quantile output heads.

Paper §2.8, eq 28.

ŷ(q, t, τ) = W_q · ψ̃(t, τ) + b_q,  q ∈ {0.1, 0.5, 0.9}

Predicting three quantiles (rather than a point estimate) expresses the
model's distributional uncertainty explicitly. The 10th percentile is the
pessimistic downside; 90th is the optimistic upside.
"""
from typing import Sequence

import torch
import torch.nn as nn


class QuantileHeads(nn.Module):
    """One linear head per quantile, applied to the last hidden state.

    Args:
        d:         input dimension (= model hidden dim)
        quantiles: quantile levels, e.g. [0.1, 0.5, 0.9]
        tau:       forecast horizon (number of future steps)
    """

    def __init__(self, d: int, quantiles: Sequence[float], tau: int) -> None:
        super().__init__()
        self.quantiles = list(quantiles)
        self.tau = tau
        # One head per quantile; each outputs a scalar applied independently to each
        # decoder step — eq 28: ŷ(q, t, τ) = W_q ψ̃(t, τ) + b_q
        self.heads = nn.ModuleList([nn.Linear(d, 1) for _ in quantiles])

    def forward(self, psi_tilde: torch.Tensor) -> torch.Tensor:
        """
        psi_tilde: (B*N, T+tau, d)  — TFT output

        Per eq 28: ŷ(q, t, τ) = W_q ψ̃(t, τ) + b_q
        Each decoder position τ ∈ {1,...,τ} produces one horizon forecast.
        The same W_q is shared across all horizons (weight-tying over time).

        Returns y_hat: (B*N, Q, tau)  where Q = len(quantiles)
        """
        # Decoder outputs: last tau positions of psi_tilde (positions T,...,T+tau-1)
        dec = psi_tilde[:, -self.tau:, :]  # (B*N, tau, d)
        # Each head: (B*N, tau, d) → (B*N, tau, 1) → (B*N, tau)
        return torch.stack(
            [head(dec).squeeze(-1) for head in self.heads], dim=1
        )  # (B*N, Q, tau)
