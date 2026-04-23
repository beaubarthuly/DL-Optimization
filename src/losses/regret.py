"""Portfolio regret loss — Stage 3 primary objective.

Paper §8.3, eq 76.

L_regret = 1/B * Σ_b [ r_b^T w*_oracle_b − r_b^T w*_pred_b ]

Measures how much money the model left on the table vs. perfect-foresight
oracle. This is more decision-relevant than forecasting MSE because it is
insensitive to prediction errors that don't affect the portfolio allocation.

Gradients from this loss flow back through the QP solver (via KKT conditions)
all the way to the TFT encoder — this is the "end-to-end" in the architecture.
"""
import torch


def regret_loss(
    r_realized: torch.Tensor,
    w_oracle: torch.Tensor,
    w_pred: torch.Tensor,
) -> torch.Tensor:
    """
    r_realized: (B, N)  — realized returns for the forecast horizon
    w_oracle:   (B, N)  — weights from oracle QP (using realized returns)
    w_pred:     (B, N)  — weights from model QP (using predicted returns)

    Returns scalar regret (positive = model underperformed oracle).
    """
    oracle_return = (r_realized * w_oracle).sum(dim=-1)   # (B,)
    pred_return = (r_realized * w_pred).sum(dim=-1)        # (B,)
    return (oracle_return - pred_return).mean()
