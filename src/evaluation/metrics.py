"""Portfolio evaluation metrics — §8.4.

Sharpe, Max Drawdown, Calmar, Turnover.
All metrics accept a returns series as a 1-D tensor of periodic returns.
"""
import torch


def sharpe(returns: torch.Tensor, annualization: int = 8760) -> float:
    """Annualized Sharpe ratio (eq 78).

    annualization: periods per year (8760 for hourly, 252 for daily, 52 for weekly).
    """
    mu = returns.mean()
    sigma = returns.std()
    if sigma.item() == 0:
        return 0.0
    return (mu / sigma * annualization ** 0.5).item()


def max_drawdown(equity_curve: torch.Tensor) -> float:
    """Max drawdown as a fraction (eq 79)."""
    peak = equity_curve.cummax(dim=0).values
    dd = (peak - equity_curve) / (peak + 1e-8)
    return dd.max().item()


def calmar(returns: torch.Tensor, annualization: int = 8760) -> float:
    """Calmar ratio = Annualized Return / Max Drawdown (eq 80)."""
    ann_return = (1 + returns).prod() ** (annualization / len(returns)) - 1
    equity = (1 + returns).cumprod(dim=0)
    mdd = max_drawdown(equity)
    if mdd == 0:
        return float("inf")
    return (ann_return / mdd).item()


def turnover(w_series: torch.Tensor) -> float:
    """Average one-way turnover per rebalancing step.

    w_series: (T, N) sequence of portfolio weights.
    """
    diffs = (w_series[1:] - w_series[:-1]).abs().sum(dim=-1)
    return diffs.mean().item()
