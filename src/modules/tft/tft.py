"""Temporal Fusion Transformer — Module 1 (§2, eqs 1–29).

Processes each asset independently with shared weights.
Produces:
  e_i        — (B, N, d)   temporal summary embedding
  y_hat      — (B, N, Q, tau)  quantile forecasts
  vsn_weights — (B, N, T, M)  variable selection weights (interpretability)
  modality_tokens — list of M tensors (B, N, d)  for cross-modal fusion
"""
from __future__ import annotations
from typing import Sequence

import torch
import torch.nn as nn

from .grn import GatedResidualNetwork
from .vsn import VariableSelectionNetwork
from .static_encoder import StaticCovariateEncoder
from .lstm_ed import LSTMEncoderDecoder
from .enrichment import StaticEnrichment
from .attention import InterpretableMultiHeadAttention
from .heads import QuantileHeads


class TemporalFusionTransformer(nn.Module):
    """Full TFT as described in §2.

    Args:
        d:          hidden dimension
        T:          past lookback window (hours)
        tau:        forecast horizon (hours)
        M:          number of modalities
        dim_inputs: list of raw input dims per modality, e.g. [7, 768, 12, 32]
        dim_future: raw future input dim
        dim_static: raw static covariate dim
        n_heads:    attention heads
        quantiles:  quantile levels
        dropout:    dropout rate
    """

    def __init__(
        self,
        d: int,
        T: int,
        tau: int,
        M: int,
        dim_inputs: Sequence[int],
        dim_future: int,
        dim_static: int,
        n_heads: int = 4,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d = d
        self.T = T
        self.tau = tau
        self.M = M

        # Input projections: each modality → d  (eq 7)
        self.input_projs = nn.ModuleList([
            nn.Linear(dim_in, d) for dim_in in dim_inputs
        ])
        self.future_proj = nn.Linear(dim_future, d)

        # Static covariate encoder → (c_s, c_e, c_c, c_h)
        self.static_enc = StaticCovariateEncoder(dim_static, d)

        # Variable Selection Network (per-timestep)
        self.vsn = VariableSelectionNetwork(d, M=M, d_context=d, dropout=dropout)

        # Known-future VSN (no static context needed — future features are calendar-based)
        self.vsn_future = VariableSelectionNetwork(d, M=1, dropout=dropout)

        # LSTM encoder–decoder
        self.lstm_ed = LSTMEncoderDecoder(d, dropout=dropout)

        # Static enrichment
        self.enrichment = StaticEnrichment(d, d_context=d)

        # Interpretable multi-head attention
        self.attention = InterpretableMultiHeadAttention(d, n_heads=n_heads, dropout=dropout)

        # Quantile heads
        self.quant_heads = QuantileHeads(d, quantiles, tau)

    def forward(
        self,
        x_past: list[torch.Tensor],
        x_future: torch.Tensor,
        s: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        x_past:   list of M tensors, each (B, N, T, dim_m)
        x_future: (B, N, tau, dim_future)
        s:        (B, N, dim_static)

        Returns dict with keys:
            'e'              → (B, N, d)        — temporal summary embedding
            'y_hat'          → (B, N, Q, tau)   — quantile forecasts
            'vsn_weights'    → (B, N, T, M)     — selection weights
            'modality_tokens'→ list of M (B, N, d)  — for cross-modal fusion
        """
        B, N, T, _ = x_past[0].shape
        tau = x_future.shape[2]

        # --- Static encoder ---
        c_s, c_e, c_c, c_h = self.static_enc(s)   # each (B, N, d)

        # Flatten B*N for per-asset processing (shared weights)
        def bn(t: torch.Tensor) -> torch.Tensor:
            return t.view(B * N, *t.shape[2:])

        c_s_bn = bn(c_s)   # (B*N, d)
        c_e_bn = bn(c_e)
        c_c_bn = bn(c_c)
        c_h_bn = bn(c_h)

        # --- Input projections ---
        xi_past: list[torch.Tensor] = []
        for j, proj in enumerate(self.input_projs):
            xi_j = proj(bn(x_past[j]))  # (B*N, T, d)
            xi_past.append(xi_j)

        xi_future_raw = self.future_proj(bn(x_future))  # (B*N, tau, d)

        # --- VSN (per time step) ---
        # Process each time step; vsn expects (..., d) inputs
        # We transpose to (T, B*N, d) for step-by-step processing, then stack
        xi_t_list = [xi.unbind(dim=1) for xi in xi_past]  # each: T tensors of (B*N, d)
        vsn_out_list: list[torch.Tensor] = []
        v_list: list[torch.Tensor] = []
        xi_j_tilde_accum: list[list[torch.Tensor]] = [[] for _ in range(self.M)]

        for t_idx in range(T):
            xi_t = [xi_t_list[j][t_idx] for j in range(self.M)]
            xi_tilde_t, v_t, xi_j_tilde_t = self.vsn(xi_t, c_s_bn)
            vsn_out_list.append(xi_tilde_t)
            v_list.append(v_t)
            for j in range(self.M):
                xi_j_tilde_accum[j].append(xi_j_tilde_t[j])

        xi_past_seq = torch.stack(vsn_out_list, dim=1)  # (B*N, T, d)
        vsn_weights = torch.stack(v_list, dim=1)         # (B*N, T, M)

        # Per-modality temporal-mean tokens for cross-modal fusion (eq 30)
        modality_tokens_bn = [
            torch.stack(xi_j_tilde_accum[j], dim=1).mean(dim=1) for j in range(self.M)
        ]  # each (B*N, d)

        # Future VSN (treats future features as a single modality)
        xi_future_list = list(xi_future_raw.unbind(dim=1))  # tau tensors of (B*N, d)
        fu_vsn_out: list[torch.Tensor] = []
        for t_idx in range(tau):
            xi_fu_t, _, _ = self.vsn_future([xi_future_list[t_idx]])
            fu_vsn_out.append(xi_fu_t)
        xi_future_seq = torch.stack(fu_vsn_out, dim=1)  # (B*N, tau, d)

        # --- LSTM encoder–decoder ---
        phi_past, phi_future = self.lstm_ed(xi_past_seq, xi_future_seq, c_h_bn, c_c_bn)

        # Concatenate past and future for unified attention
        phi_all = torch.cat([phi_past, phi_future], dim=1)  # (B*N, T+tau, d)

        # --- Static enrichment ---
        theta = self.enrichment(phi_all, c_e_bn)  # (B*N, T+tau, d)

        # --- Interpretable attention ---
        # phi_all is passed as the eq-27 skip residual (φ̃), per spec §2.7
        psi_tilde, _ = self.attention(theta, phi_tilde=phi_all, causal_mask=True)  # (B*N, T+tau, d)

        # --- Quantile heads ---
        y_hat = self.quant_heads(psi_tilde)   # (B*N, Q, tau)

        # Temporal summary embedding e_i = ψ̃(t₀, 0) — eq 29
        # t₀ position is the last encoder step (index T-1)
        e = psi_tilde[:, T - 1, :]  # (B*N, d)

        # Reshape back to (B, N, ...)
        def nb(t: torch.Tensor, *extra: int) -> torch.Tensor:
            return t.view(B, N, *extra)

        Q = y_hat.shape[1]
        return {
            "e": nb(e, self.d),                                           # (B, N, d)
            "y_hat": nb(y_hat, Q, tau),                                   # (B, N, Q, tau)
            "vsn_weights": nb(vsn_weights, T, self.M),                    # (B, N, T, M)
            "modality_tokens": [nb(m, self.d) for m in modality_tokens_bn],  # M × (B, N, d)
        }
