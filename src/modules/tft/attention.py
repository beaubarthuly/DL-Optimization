"""Interpretable Multi-Head Attention.

Paper §2.7, eqs 24–27.

Standard MHA shares Q/K projections across heads but uses a SINGLE shared
value projection W_V. This makes the averaged attention matrix Ã directly
interpretable as temporal importance scores (which past steps matter most).

The decoder masking ensures causality: Ã_ij = 0 for i < j.
After self-attention, a position-wise GRN + gated skip produces ψ̃(t, n).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .grn import GatedLinearUnit, GatedResidualNetwork


class InterpretableMultiHeadAttention(nn.Module):
    """
    Args:
        d:       model dimension
        n_heads: number of attention heads
        dropout: applied to attention weights
    """

    def __init__(self, d: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert d % n_heads == 0
        self.d = d
        self.n_heads = n_heads
        self.d_head = d // n_heads

        # Per-head Q and K projections
        self.W_Q = nn.Linear(d, d)
        self.W_K = nn.Linear(d, d)
        # Single shared value projection (key TFT modification)
        self.W_V = nn.Linear(d, self.d_head)
        self.W_H = nn.Linear(self.d_head, d)

        self.attn_dropout = nn.Dropout(dropout)

        # Post-attention feed-forward with gated skip (eqs 26–27)
        self.grn_psi = GatedResidualNetwork(d, dropout=dropout)
        self.glu_skip = GatedLinearUnit(d)
        self.norm_out = nn.LayerNorm(d)

    def forward(
        self,
        x: torch.Tensor,
        phi_tilde: torch.Tensor | None = None,
        causal_mask: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        x:          (batch, seq_len, d)  — θ from static enrichment (attention input)
        phi_tilde:  (batch, seq_len, d)  — φ̃ from LSTM gated skip (eq 27 residual).
                    When provided, this is used as the residual in eq 27 instead of x,
                    matching the spec which says ψ̃ = LayerNorm(φ̃ + GLU(ψ)).

        Returns:
            psi_tilde: (batch, seq_len, d)  — final TFT output
            attn:      (batch, seq_len, seq_len)  — averaged attention (interpretability)
        """
        B, L, _ = x.shape

        # Compute Q/K for all heads, V once
        Q = self.W_Q(x).view(B, L, self.n_heads, self.d_head).transpose(1, 2)  # (B, H, L, d_h)
        K = self.W_K(x).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        V = self.W_V(x)  # (B, L, d_head) — shared

        # Scaled dot-product per head, then average (eq 25)
        scale = math.sqrt(self.d_head)
        A_raw = torch.einsum("bhid,bhjd->bhij", Q, K) / scale  # (B, H, L, L)

        if causal_mask:
            mask = torch.triu(torch.ones(L, L, device=x.device), diagonal=1).bool()
            A_raw = A_raw.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        A = torch.softmax(A_raw, dim=-1)  # (B, H, L, L)
        A = self.attn_dropout(A)
        A_avg = A.mean(dim=1)  # (B, L, L) — averaged across heads for interpretability

        # Attend to shared V, average-pool across heads
        H_tilde = (A_avg @ V)  # (B, L, d_head)
        H_tilde = self.W_H(H_tilde)  # (B, L, d)

        # Position-wise GRN + gated skip (eqs 26–27)
        psi = self.grn_psi(H_tilde)
        # Eq 27: ψ̃ = LayerNorm(φ̃ + GLU(ψ)) — residual from pre-enrichment LSTM output
        residual = phi_tilde if phi_tilde is not None else x
        psi_tilde = self.norm_out(residual + self.glu_skip(psi))

        return psi_tilde, A_avg
