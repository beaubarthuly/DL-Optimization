"""Loss function smoke tests."""
import torch
import pytest
from tests.conftest import N, B, TAU, M, D, K


def test_quantile_loss_positive():
    from src.losses.quantile import quantile_loss
    y = torch.randn(B, N, TAU)
    y_hat = torch.randn(B, N, 3, TAU)
    loss = quantile_loss(y, y_hat, [0.1, 0.5, 0.9])
    assert loss.item() >= 0


def test_quantile_loss_zero_at_perfect_median():
    from src.losses.quantile import quantile_loss
    y = torch.zeros(B, N, TAU)
    y_hat = torch.zeros(B, N, 3, TAU)  # perfect prediction
    loss = quantile_loss(y, y_hat, [0.1, 0.5, 0.9])
    assert loss.item() < 1e-6


def test_balance_loss():
    from src.losses.balance import balance_loss
    # Uniform gate → variance = 0 → loss = 0
    g_uniform = torch.full((B, K), 1.0 / K)
    loss = balance_loss(g_uniform)
    assert loss.item() < 1e-6

    # Collapsed gate → high variance → high loss
    g_collapsed = torch.zeros(B, K)
    g_collapsed[:, 0] = 1.0
    loss_collapsed = balance_loss(g_collapsed)
    assert loss_collapsed.item() > 0


def test_contrastive_loss():
    from src.losses.contrastive import contrastive_loss
    m1 = torch.randn(B, N, D)
    m2 = torch.randn(B, N, D)
    loss = contrastive_loss(m1, m2)
    assert loss.item() >= 0

    # Perfect positive pairs (same vector) → lower loss
    m2_same = m1.clone()
    loss_same = contrastive_loss(m1, m2_same)
    assert loss_same.item() < loss.item()


def test_regret_loss():
    from src.losses.regret import regret_loss
    r = torch.randn(B, N)
    w = torch.ones(B, N) / N
    # Oracle = pred → regret = 0
    loss = regret_loss(r, w, w)
    assert abs(loss.item()) < 1e-6
