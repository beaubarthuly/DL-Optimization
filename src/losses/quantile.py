"""Pinball (quantile) loss — Stage 1 objective.

Paper §8.1, eqs 72–73.

QL(y, ŷ, q) = q·(y − ŷ)₊ + (1−q)·(ŷ − y)₊

Asymmetric: for q=0.1, underprediction costs less than overprediction.
This forces the model to learn different parts of the return distribution.
"""
import torch


def quantile_loss(
    y: torch.Tensor,
    y_hat: torch.Tensor,
    quantiles: list[float],
) -> torch.Tensor:
    """
    y:        (B, N, tau)     — realized returns
    y_hat:    (B, N, Q, tau)  — predicted quantiles for Q quantile levels
    quantiles: list of Q floats, e.g. [0.1, 0.5, 0.9]

    Returns scalar loss (eq 72).
    """
    total = 0.0
    Q = len(quantiles)
    for q_idx, q in enumerate(quantiles):
        yhat_q = y_hat[:, :, q_idx, :]  # (B, N, tau)
        error = y - yhat_q
        loss_q = torch.maximum(q * error, (q - 1) * error)  # eq 73
        total = total + loss_q.mean()  # type: ignore[assignment]
    return total / Q  # type: ignore[return-value]
