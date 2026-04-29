"""End-to-end test: full forward pass through all 6 modules (no QP).

Uses tiny synthetic universe (N=4, T=16, τ=4) to verify:
1. All 6 modules wire together without shape errors
2. Gradients reach the TFT encoder from the SNGP loss (proxy for regret)
3. Safety floors are respected in module 5→6 boundary
"""
import torch
import pytest
from tests.conftest import N, T, TAU, D, M, B, K, R, D_RF, S, D_REGIME, DIM_INPUTS, DIM_FUTURE, DIM_STATIC


def test_full_forward_backward(full_model, synth_past, synth_future, synth_static, synth_rho, synth_adj):
    """Forward + backward through modules 1–5 (QP excluded from this test)."""
    model = full_model.train()  # enable gradients

    out = model(
        x_past=synth_past,
        x_future=synth_future,
        s=synth_static,
        rho=synth_rho,
        adj_matrices=synth_adj,
        w_prev=torch.ones(B, N) / N,
        r_scenarios=torch.randn(B, S, N),
        drawdown=torch.zeros(B),
        solve_qp=False,
    )

    # Proxy loss: MSE on mu (stands in for regret in this unit test)
    r_target = torch.randn(B, N)
    loss = torch.nn.functional.mse_loss(out["mu"], r_target)
    loss.backward()

    # Check that TFT input projections received gradients
    tft_grad = model.tft.input_projs[0].weight.grad
    assert tft_grad is not None, "TFT input projection has no gradient — check forward wiring"
    assert tft_grad.abs().sum().item() > 0, "TFT gradient is zero"


def test_output_shapes_tiny(full_model, synth_past, synth_future, synth_static, synth_rho, synth_adj):
    with torch.no_grad():
        out = full_model(
            x_past=synth_past, x_future=synth_future, s=synth_static, rho=synth_rho,
            adj_matrices=synth_adj, w_prev=torch.ones(B, N) / N,
            r_scenarios=torch.randn(B, S, N), drawdown=torch.zeros(B), solve_qp=False,
        )
    assert out["mu"].shape == (B, N)
    assert out["sigma2"].shape == (B, N)
    assert out["L"].shape == (B, N, R)
    assert out["delta"].shape == (B,)
    assert out["sigma_target"].shape == (B, N)
    assert out["expert_weights"].shape == (B, K)
    assert out["w_star"].shape == (B, N)  # equal-weight fallback when QP not used


def test_safety_floors_not_violated(full_model, synth_past, synth_future, synth_static, synth_rho, synth_adj):
    """Apply_floors must always respect hardcoded constants."""
    from src.modules.optimization.safety_floors import apply_floors, E_MIN_FLOOR, C_MIN_FLOOR, W_BAR

    with torch.no_grad():
        out = full_model(
            x_past=synth_past, x_future=synth_future, s=synth_static, rho=synth_rho,
            adj_matrices=synth_adj, w_prev=torch.ones(B, N) / N,
            r_scenarios=torch.randn(B, S, N), drawdown=torch.zeros(B), solve_qp=False,
        )

    floored = apply_floors(out["delta"], out["sigma_target"], torch.zeros(B), l_base=0.005, sigma2=out["sigma2"])

    assert (floored["E_min"] >= E_MIN_FLOOR - 1e-5).all(), "E_min floor violated"
    assert (floored["C_min"] >= C_MIN_FLOOR - 1e-5).all(), "C_min floor violated"
    assert (floored["pos_cap"] <= W_BAR + 1e-5).all(), "W_bar floor violated"
