"""MMoE load-balancing loss — eq 49.

L_balance = λ_bal · K · Var(g)

Penalizes routing collapse where the gate always activates the same expert.
"""
import torch


def balance_loss(g: torch.Tensor, lambda_bal: float = 0.01) -> torch.Tensor:
    """
    g:          (B, K)  — expert gate weights (softmax output)
    lambda_bal: λ_bal coefficient

    Returns scalar loss.
    """
    K = g.shape[-1]
    return lambda_bal * K * g.var(dim=-1).mean()
