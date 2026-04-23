"""Shared test fixtures — tiny synthetic universe (N=4, T=16, τ=4)."""
import pytest
import torch

# Tiny dims for fast tests
N, T, TAU, D, M, K, R, D_RF, S, D_REGIME = 4, 16, 4, 32, 4, 3, 4, 32, 20, 8
DIM_INPUTS = [7, 64, 12, 16]   # smaller than real 768 for sentiment
DIM_FUTURE = 6
DIM_STATIC = 8
B = 2   # batch size


@pytest.fixture
def batch_shapes():
    return dict(N=N, T=T, TAU=TAU, D=D, M=M, B=B)


@pytest.fixture
def synth_past():
    """Synthetic past modality inputs: list of M (B, N, T, dim_m)."""
    return [torch.randn(B, N, T, dim) for dim in DIM_INPUTS]


@pytest.fixture
def synth_future():
    return torch.randn(B, N, TAU, DIM_FUTURE)


@pytest.fixture
def synth_static():
    return torch.randn(B, N, DIM_STATIC)


@pytest.fixture
def synth_rho():
    return torch.randn(B, D_REGIME)


@pytest.fixture
def synth_adj():
    """4 random binary adjacency matrices (N, N)."""
    adjs = []
    for _ in range(4):
        a = (torch.rand(N, N) > 0.5).float()
        a.fill_diagonal_(0.0)
        adjs.append(a)
    return adjs


@pytest.fixture
def tft_model():
    from src.modules.tft import TemporalFusionTransformer
    return TemporalFusionTransformer(
        d=D, T=T, tau=TAU, M=M,
        dim_inputs=DIM_INPUTS, dim_future=DIM_FUTURE, dim_static=DIM_STATIC,
        n_heads=2, dropout=0.0,
    ).eval()


@pytest.fixture
def full_model():
    from src.model import UnifiedMDCA
    return UnifiedMDCA(
        N=N, d=D, T=T, tau=TAU, M=M,
        dim_inputs=DIM_INPUTS, dim_future=DIM_FUTURE, dim_static=DIM_STATIC,
        K=K, d_regime=D_REGIME, D_RF=D_RF, r=R, S=S,
        qp_kwargs=None,  # no QP in shape tests
        n_heads=2, dropout=0.0,
    ).eval()
