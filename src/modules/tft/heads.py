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
        # One head per quantile; each head predicts all tau horizons at once
        self.heads = nn.ModuleList([nn.Linear(d, tau) for _ in quantiles])

    def forward(self, psi_tilde: torch.Tensor) -> torch.Tensor:
        """
        psi_tilde: (B*N, T+tau, d)  — TFT output

        We use only the last T positions (past context) to predict.
        For multi-horizon we use all future positions of the decoder output.
        Here we take the forecast-origin hidden state (position T-1) as input
        and each head directly outputs tau horizon predictions.

        Returns y_hat: (B*N, Q, tau)  where Q = len(quantiles)
        """
        # Use the forecast-origin position (last encoder step)
        h = psi_tilde[:, -self.tau - 1, :]  # (B*N, d)
        return torch.stack([head(h) for head in self.heads], dim=1)  # (B*N, Q, tau)
