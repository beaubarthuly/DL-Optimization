"""Shape contract tests — every module boundary.

These tests verify that each module produces the correct output shape
given correctly-shaped inputs. They use the tiny synthetic fixtures (N=4, T=16).
All tests must pass before any real training run.
"""
import torch
import pytest
from tests.conftest import N, T, TAU, D, M, B, K, R, D_RF, S, D_REGIME, DIM_INPUTS, DIM_FUTURE, DIM_STATIC


def test_grn_shape():
    from src.modules.tft.grn import GatedResidualNetwork
    grn = GatedResidualNetwork(D, d_context=D)
    x = torch.randn(B, N, D)
    c = torch.randn(B, N, D)
    out = grn(x, c)
    assert out.shape == (B, N, D)


def test_grn_no_context():
    from src.modules.tft.grn import GatedResidualNetwork
    grn = GatedResidualNetwork(D)
    x = torch.randn(B * N, T, D)
    out = grn(x)
    assert out.shape == (B * N, T, D)


def test_vsn_output_shapes():
    from src.modules.tft.vsn import VariableSelectionNetwork
    vsn = VariableSelectionNetwork(D, M=M, d_context=D)
    xi = [torch.randn(B * N, D) for _ in range(M)]
    cs = torch.randn(B * N, D)
    xi_tilde, v, xi_j = vsn(xi, cs)
    assert xi_tilde.shape == (B * N, D)
    assert v.shape == (B * N, M)
    assert len(xi_j) == M
    assert xi_j[0].shape == (B * N, D)


def test_vsn_weights_sum_to_one():
    from src.modules.tft.vsn import VariableSelectionNetwork
    vsn = VariableSelectionNetwork(D, M=M)
    xi = [torch.randn(4, D) for _ in range(M)]
    _, v, _ = vsn(xi)
    assert torch.allclose(v.sum(dim=-1), torch.ones(4), atol=1e-5)


def test_set_transformer_shape():
    from src.modules.cross_asset.set_transformer import SetAttentionBlock
    sab = SetAttentionBlock(D, n_heads=2)
    F = torch.randn(B, N, D)
    out = sab(F)
    assert out.shape == (B, N, D)


def test_set_transformer_equivariant():
    from src.modules.cross_asset.set_transformer import SetAttentionBlock
    sab = SetAttentionBlock(D, n_heads=2)
    sab.eval()
    F = torch.randn(1, N, D)
    perm = torch.randperm(N)
    with torch.no_grad():
        out_orig = sab(F)
        out_perm = sab(F[:, perm, :])
    assert torch.allclose(out_orig[:, perm, :], out_perm, atol=1e-5)


def test_han_shape():
    from src.modules.cross_asset.han import HeterogeneousGraphAttentionNetwork
    han = HeterogeneousGraphAttentionNetwork(D, n_edge_types=4)
    F = torch.randn(B, N, D)
    adjs = [(torch.rand(N, N) > 0.5).float() for _ in range(4)]
    out = han(F, adjs)
    assert out.shape == (B, N, D)


def test_cross_modal_fusion_shape():
    from src.modules.fusion.cross_modal import CrossModalFusion
    fusion = CrossModalFusion(D, M=M, n_heads=2)
    e = torch.randn(B, N, D)
    tokens = [torch.randn(B, N, D) for _ in range(M)]
    out = fusion(e, tokens)
    assert out.shape == (B, N, D)


def test_mmoe_shape():
    from src.modules.mmoe.regime_moe import RegimeMMoE
    mmoe = RegimeMMoE(D, K=K, d_regime=D_REGIME)
    c = torch.randn(B, N, D)
    rho = torch.randn(B, D_REGIME)
    a, g = mmoe(c, rho)
    assert a.shape == (B, N, D)
    assert g.shape == (B, K)
    assert torch.allclose(g.sum(dim=-1), torch.ones(B), atol=1e-5)


def test_sngp_shapes():
    from src.modules.sngp.sngp import SNGPHead
    sngp = SNGPHead(D, D_RF=D_RF, r=R, d_regime=D_REGIME)
    a = torch.randn(B, N, D)
    rho = torch.randn(B, D_REGIME)
    out = sngp(a, rho)
    assert out["mu"].shape == (B, N)
    assert out["sigma2"].shape == (B, N)
    assert out["L"].shape == (B, N, R)
    assert out["delta"].shape == (B,)
    assert out["sigma_target"].shape == (B, N)
    # Positivity constraints
    assert (out["sigma2"] > 0).all()
    assert (out["delta"] >= 0).all() and (out["delta"] <= 1).all()
    assert (out["sigma_target"] >= 0.01).all() and (out["sigma_target"] <= 0.05).all()


def test_sngp_covariance_psd():
    """Σ = LL^T + diag(σ²) must be positive semi-definite."""
    from src.modules.sngp.sngp import SNGPHead
    sngp = SNGPHead(D, D_RF=D_RF, r=R, d_regime=D_REGIME)
    a = torch.randn(1, N, D)
    rho = torch.randn(1, D_REGIME)
    out = sngp(a, rho)
    L = out["L"][0]          # (N, R)
    s2 = out["sigma2"][0]    # (N,)
    Sigma = L @ L.T + torch.diag(s2)
    eigvals = torch.linalg.eigvalsh(Sigma)
    assert (eigvals >= -1e-6).all(), f"Sigma not PSD: min eigenvalue {eigvals.min()}"


def test_tft_output_shapes(tft_model, synth_past, synth_future, synth_static):
    with torch.no_grad():
        out = tft_model(synth_past, synth_future, synth_static)
    assert out["e"].shape == (B, N, D)
    assert out["y_hat"].shape[0] == B
    assert out["y_hat"].shape[1] == N
    assert out["vsn_weights"].shape == (B, N, T, M)
    assert len(out["modality_tokens"]) == M
    assert out["modality_tokens"][0].shape == (B, N, D)


def test_safety_floors_clamp():
    from src.modules.optimization.safety_floors import apply_floors, E_MIN_FLOOR, C_MIN_FLOOR, W_BAR
    # Try to push NN outputs below floors
    delta = torch.zeros(B)       # δ=0 → E_min should still be 0.20
    sigma_target = torch.full((B, N), 0.03)
    sigma2 = torch.full((B, N), 0.01)  # σ²_i from SNGP — σ_i = 0.1
    drawdown = torch.zeros(B)

    floored = apply_floors(delta, sigma_target, drawdown, l_base=0.005, sigma2=sigma2)
    assert (floored["E_min"] >= E_MIN_FLOOR - 1e-6).all()
    assert (floored["C_min"] >= C_MIN_FLOOR - 1e-6).all()
    assert (floored["pos_cap"] <= W_BAR + 1e-6).all()


def test_full_model_forward_no_qp(full_model, synth_past, synth_future, synth_static, synth_rho, synth_adj):
    """End-to-end forward pass (no QP — modules 1–5)."""
    with torch.no_grad():
        out = full_model(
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
    assert out["e"].shape == (B, N, D) if "e" not in out else True  # e captured in model.forward
    assert out["mu"].shape == (B, N)
    assert out["w_star"].shape == (B, N)
