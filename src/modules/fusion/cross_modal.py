"""Cross-Modal Fusion — Module 2 (§3, eqs 30–35).

Takes:
  e_i              — (B, N, d)  TFT temporal summary
  modality_tokens  — list of M (B, N, d)  per-modality summaries

Produces:
  f_i              — (B, N, d)  fused embedding

Key operations:
1. Add learnable modality-type embeddings p^(j) (eq 31)
2. Multi-head self-attention across M tokens (eq 32)
3. Pool cross-modal outputs (eq 33)
4. Gated combination with TFT summary (eqs 34–35)
"""
import torch
import torch.nn as nn


class CrossModalFusion(nn.Module):
    """
    Args:
        d:       hidden dimension
        M:       number of modalities
        n_heads: attention heads for cross-modal attention
        dropout: applied to attention weights
    """

    def __init__(self, d: int, M: int, n_heads: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.d = d
        self.M = M

        # Learnable modality-type embeddings p^(j) ∈ R^d  (eq 31)
        self.modality_emb = nn.Parameter(torch.randn(M, d) * 0.02)

        # Multi-head self-attention across M tokens (eq 32)
        self.mha = nn.MultiheadAttention(d, num_heads=n_heads, dropout=dropout, batch_first=True)

        # Gating network (eq 34): gate_proj maps [e_i; r_pool] → g_i ∈ R^d
        self.gate_proj = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.Sigmoid(),
        )

        self.norm = nn.LayerNorm(d)

    def forward(
        self,
        e: torch.Tensor,
        modality_tokens: list[torch.Tensor],
        modality_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        e:              (B, N, d)    — TFT temporal summary e_i
        modality_tokens: list of M (B, N, d)
        modality_mask:  (B, N, M) bool, True = modality missing (will be zeroed + masked)

        Returns f: (B, N, d)
        """
        B, N, d = e.shape
        M = self.M

        # Stack tokens: (B*N, M, d)
        BN = B * N
        M_hat = torch.stack([
            tok.view(BN, d) + self.modality_emb[j]    # eq 31
            for j, tok in enumerate(modality_tokens)
        ], dim=1)  # (B*N, M, d)

        # Build key padding mask for missing modalities
        key_padding_mask: torch.Tensor | None = None
        if modality_mask is not None:
            key_padding_mask = modality_mask.view(BN, M)  # True = ignore

        # Cross-modal attention (eq 32)
        r, _ = self.mha(M_hat, M_hat, M_hat, key_padding_mask=key_padding_mask)  # (B*N, M, d)

        # Pool (eq 33)
        r_pool = r.mean(dim=1)  # (B*N, d)

        # Gated combination (eqs 34–35)
        e_flat = e.view(BN, d)
        g = self.gate_proj(torch.cat([e_flat, r_pool], dim=-1))  # (B*N, d)
        f_flat = self.norm(g * r_pool + (1 - g) * e_flat)

        return f_flat.view(B, N, d)
