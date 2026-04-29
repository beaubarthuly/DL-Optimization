"""UnifiedMDCA — end-to-end model wiring all six modules.

Data flow (see docs/architecture_plan.pdf Fig. 1):
  x_past, x_future, s, rho
      → TFT (Module 1)          → e_i, modality_tokens, y_hat
      → CrossModalFusion (M2)   → f_i
      → HAN + SAB (M3)          → z_han, z_set → c_i
      → RegimeMMoE (M4)         → a_i
      → SNGPHead (M5)           → mu, sigma2, L, delta, sigma_target
      → PortfolioQPLayer (M6)   → w*

This class contains only wiring — all mathematical logic lives in the
individual module files under src/modules/.
"""
from __future__ import annotations
from typing import Any, Sequence

import torch
import torch.nn as nn

from .modules.tft import TemporalFusionTransformer
from .modules.fusion import CrossModalFusion
from .modules.cross_asset.han import HeterogeneousGraphAttentionNetwork
from .modules.cross_asset.set_transformer import SetAttentionBlock
from .modules.cross_asset.combiner import CrossAssetCombiner
from .modules.mmoe import RegimeMMoE
from .modules.sngp import SNGPHead
from .modules.optimization import PortfolioQPLayer, apply_floors


class UnifiedMDCA(nn.Module):
    """Unified Multimodal Decision-Connected Architecture.

    Args:
        N:              number of assets
        d:              hidden dimension
        T:              lookback window (hours)
        tau:            forecast horizon (hours)
        M:              number of modalities
        dim_inputs:     list of raw modality dims, e.g. [7, 768, 12, 32]
        dim_future:     future input dim (6)
        dim_static:     static covariate dim
        K:              number of MMoE experts
        d_regime:       observable regime feature dim
        D_RF:           random Fourier feature dim
        r:              covariance factor rank
        S:              number of CVaR scenarios
        qp_kwargs:      kwargs forwarded to PortfolioQPLayer
        quantiles:      quantile levels for TFT heads
        n_heads:        attention heads
        dropout:        dropout rate
    """

    def __init__(
        self,
        N: int,
        d: int = 128,
        T: int = 168,
        tau: int = 24,
        M: int = 4,
        dim_inputs: Sequence[int] = (7, 768, 22, 32),
        dim_future: int = 6,
        dim_static: int = 16,
        K: int = 3,
        d_regime: int = 8,
        D_RF: int = 256,
        r: int = 10,
        S: int = 500,
        qp_kwargs: dict[str, Any] | None = None,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        n_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.N = N
        self.d = d
        self.T = T
        self.tau = tau
        self.M = M

        # ── Module 1: TFT ──────────────────────────────────────────────────────
        self.tft = TemporalFusionTransformer(
            d=d, T=T, tau=tau, M=M,
            dim_inputs=dim_inputs, dim_future=dim_future, dim_static=dim_static,
            n_heads=n_heads, quantiles=quantiles, dropout=dropout,
        )

        # ── Module 2: Cross-Modal Fusion ───────────────────────────────────────
        self.fusion = CrossModalFusion(d=d, M=M, n_heads=n_heads, dropout=dropout)

        # ── Module 3: Cross-Asset Interaction ─────────────────────────────────
        self.han = HeterogeneousGraphAttentionNetwork(d=d, dropout=dropout)
        self.set_transformer = SetAttentionBlock(d=d, n_heads=n_heads, dropout=dropout)
        self.cross_asset_combine = CrossAssetCombiner(d=d)

        # ── Module 4: Regime MMoE ──────────────────────────────────────────────
        self.mmoe = RegimeMMoE(d=d, K=K, d_regime=d_regime)

        # ── Module 5: SNGP ─────────────────────────────────────────────────────
        self.sngp = SNGPHead(d=d, D_RF=D_RF, r=r, d_regime=d_regime, dropout=dropout)

        # ── Module 6: QP Layer ─────────────────────────────────────────────────
        if qp_kwargs is not None:
            self.qp = PortfolioQPLayer(N=N, S=S, **qp_kwargs)
        else:
            self.qp = None  # type: ignore[assignment]
            # QP not initialized — call init_qp() after setting universe

    def init_qp(self, **qp_kwargs: Any) -> None:
        """Initialize QP layer after universe is known."""
        self.qp = PortfolioQPLayer(N=self.N, **qp_kwargs)

    def forward(
        self,
        x_past: list[torch.Tensor],
        x_future: torch.Tensor,
        s: torch.Tensor,
        rho: torch.Tensor,
        adj_matrices: list[torch.Tensor],
        w_prev: torch.Tensor,
        r_scenarios: torch.Tensor,
        drawdown: torch.Tensor,
        l_base: float = 0.005,
        solve_qp: bool = True,
    ) -> dict[str, torch.Tensor]:
        """
        x_past:       list of M (B, N, T, dim_m)  — past modality inputs
        x_future:     (B, N, tau, dim_future)
        s:            (B, N, dim_static)
        rho:          (B, d_regime)                — observable regime features
        adj_matrices: list of E (N, N)             — adjacency per edge type
        w_prev:       (B, N)                       — previous portfolio weights
        r_scenarios:  (B, S, N)                    — CVaR historical scenarios
        drawdown:     (B,)                         — current portfolio drawdown
        l_base:       float                        — CVaR budget base
        solve_qp:     bool                         — False during stage1/2 to skip QP

        Returns dict with all intermediate and final outputs.
        """
        out: dict[str, torch.Tensor] = {}

        # ── M1 ─────────────────────────────────────────────────────────────────
        tft_out = self.tft(x_past, x_future, s)
        e = tft_out["e"]                           # (B, N, d)
        out["e"] = e
        out["y_hat"] = tft_out["y_hat"]            # (B, N, Q, tau)
        out["vsn_weights"] = tft_out["vsn_weights"]

        # ── M2 ─────────────────────────────────────────────────────────────────
        f = self.fusion(e, tft_out["modality_tokens"])   # (B, N, d)
        out["modality_tokens"] = torch.stack(tft_out["modality_tokens"], dim=2)  # (B, N, M, d)

        # ── M3 ─────────────────────────────────────────────────────────────────
        z_han = self.han(f, adj_matrices)          # (B, N, d)
        z_set = self.set_transformer(f)             # (B, N, d)
        c = self.cross_asset_combine(z_han, z_set, f)  # (B, N, d)

        # ── M4 ─────────────────────────────────────────────────────────────────
        a, g = self.mmoe(c, rho)                   # (B, N, d), (B, K)
        out["expert_weights"] = g

        # ── M5 ─────────────────────────────────────────────────────────────────
        sngp_out = self.sngp(a, rho)
        out.update(sngp_out)  # mu, sigma2, L, delta, sigma_target

        if not solve_qp or self.qp is None:
            out["w_star"] = torch.full((e.shape[0], self.N), 1.0 / self.N, device=e.device)
            return out

        # ── M6 ─────────────────────────────────────────────────────────────────
        floored = apply_floors(
            delta=sngp_out["delta"],
            sigma_target=sngp_out["sigma_target"],
            drawdown=drawdown,
            l_base=l_base,
            sigma2=sngp_out["sigma2"],
        )
        w_star = self.qp(
            mu=sngp_out["mu"],
            L=sngp_out["L"],
            sigma2=sngp_out["sigma2"],
            w_prev=w_prev,
            r_scenarios=r_scenarios,
            floored_params=floored,
        )
        out["w_star"] = w_star  # (B, N)

        return out
