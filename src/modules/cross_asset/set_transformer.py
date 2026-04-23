"""Set Attention Block (SAB) — permutation-equivariant cross-asset interaction.

Paper §4.2, eqs 41–42.

SAB is the core of the Set Transformer. It is permutation-equivariant:
SAB(πF) = π·SAB(F) for any permutation π.
This is essential — portfolio weights should not depend on asset ordering.

With N=25–53 assets, the O(N²) self-attention is trivially cheap (~2809 ops/layer).
"""
import torch
import torch.nn as nn


class SetAttentionBlock(nn.Module):
    """
    Args:
        d:       hidden dimension
        n_heads: attention heads
        d_ff:    inner dimension of row-wise feed-forward (default 4d)
        dropout: attention + FF dropout
    """

    def __init__(self, d: int, n_heads: int = 4, d_ff: int | None = None, dropout: float = 0.0) -> None:
        super().__init__()
        d_ff = d_ff or 4 * d
        self.attn = nn.MultiheadAttention(d, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d)

    def forward(self, F: torch.Tensor) -> torch.Tensor:
        """
        F: (B, N, d)  — all asset embeddings (F = [f_1,...,f_N]^T)

        Returns SAB(F): (B, N, d)  — same shape, permutation-equivariant
        """
        # Eq 41: H = LayerNorm(F + MHA(F, F, F))
        attn_out, _ = self.attn(F, F, F)
        H = self.norm1(F + attn_out)

        # Eq 42: SAB(F) = LayerNorm(H + rFF(H))
        return self.norm2(H + self.ff(H))
