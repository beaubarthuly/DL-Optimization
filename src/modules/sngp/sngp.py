"""SNGP Uncertainty Quantification — Module 5 (§6, eqs 50–57).

Spectral-Normalized Neural Gaussian Process output layer.

Key outputs per asset i:
  μ_i        — expected return  (eq 52)
  σ²_i       — diagonal variance / uncertainty  (eq 53)
  ℓ_i ∈ R^r — low-rank covariance factor  (eq 54)
  δ          — defensive intensity scalar  (eq 56)
  σ_target,i — per-asset vol budget  (eq 57)

Distance-awareness: spectral norm keeps features well-separated so inputs
far from training data produce high σ²_i, making the QP solver cautious.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _spectral_norm_linear(in_features: int, out_features: int) -> nn.Linear:
    """Linear layer with spectral normalization applied (eq 50)."""
    layer = nn.Linear(in_features, out_features)
    return nn.utils.parametrize.register_parametrization(
        layer, "weight", nn.utils.parametrizations.spectral_norm(layer).parametrizations.weight[0]  # type: ignore[arg-type]
    ) or layer  # fallback if parametrize path differs across torch versions


class SpectralNormFFN(nn.Module):
    """Two-layer spectral-normalized feed-forward network — eq 50."""

    def __init__(self, d: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.utils.parametrizations.spectral_norm(nn.Linear(d, d))
        self.fc2 = nn.utils.parametrizations.spectral_norm(nn.Linear(d, d))
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(self.act(self.fc1(x))))


class SNGPHead(nn.Module):
    """Full SNGP output head.

    Args:
        d:      input dimension (= model hidden dim)
        D_RF:   random Fourier feature dimension
        r:      low-rank covariance factor rank
        d_regime: regime feature dim (for constraint head)
        dropout: applied inside SN-FFN
    """

    def __init__(self, d: int, D_RF: int = 256, r: int = 10, d_regime: int = 8, dropout: float = 0.0) -> None:
        super().__init__()
        self.d = d
        self.D_RF = D_RF
        self.r = r

        # Spectral-normalized feature extractor (eq 50)
        self.sn_ffn = SpectralNormFFN(d, dropout=dropout)

        # Random Fourier Features — W_RF ~ N(0, I), FIXED (not learned), eq 51
        W_RF = torch.randn(D_RF, d)
        b_RF = torch.rand(D_RF) * 2 * torch.pi
        self.register_buffer("W_RF", W_RF)
        self.register_buffer("b_RF", b_RF)

        # Output heads
        self.beta = nn.Linear(D_RF, 1, bias=False)        # μ_i = β^T φ(a_i)  — eq 52
        self.w_sigma = nn.Linear(d, 1)                     # σ²_i                — eq 53
        self.W_L = nn.Linear(d, r)                         # ℓ_i ∈ R^r          — eq 54

        # Constraint parameter head (eqs 56–57)
        self.delta_head = nn.Linear(d + d_regime, 1)      # δ ∈ [0,1]
        self.vol_head = nn.Linear(d, 1)                    # σ_target,i ∈ [0.01, 0.05]

    def _rff(self, h: torch.Tensor) -> torch.Tensor:
        """Random Fourier feature map — eq 51.

        φ(a_i) = sqrt(2/D_RF) * cos(W_RF·h + b_RF)
        """
        scale = (2.0 / self.D_RF) ** 0.5
        return scale * torch.cos(F.linear(h, self.W_RF, self.b_RF))  # (..., D_RF)

    def forward(
        self,
        a: torch.Tensor,
        rho: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        a:   (B, N, d)    — regime-adapted embeddings
        rho: (B, d_regime) — observable regime features

        Returns dict with:
            'mu'           → (B, N)    — expected returns
            'sigma2'       → (B, N)    — diagonal variances
            'L'            → (B, N, r) — low-rank cov factors
            'delta'        → (B,)      — defensive intensity
            'sigma_target' → (B, N)    — per-asset vol budgets
        """
        B, N, d = a.shape

        # Spectral-normalized hidden representation h_i  (eq 51)
        h = self.sn_ffn(a)  # (B, N, d)

        # Random Fourier features φ(a_i)
        phi = self._rff(h)  # (B, N, D_RF)

        # Expected returns — eq 52
        mu = self.beta(phi).squeeze(-1)  # (B, N)

        # Diagonal variance — eq 53
        sigma2 = F.softplus(self.w_sigma(h).squeeze(-1))  # (B, N), > 0

        # Low-rank covariance factors — eq 54
        L = self.W_L(h)  # (B, N, r)

        # Constraint head — eqs 56–57
        a_bar = a.mean(dim=1)  # (B, d) — mean-pooled portfolio context
        delta_input = torch.cat([a_bar, rho], dim=-1)  # (B, d + d_regime)
        delta = torch.sigmoid(self.delta_head(delta_input)).squeeze(-1)  # (B,)

        sigma_target = 0.01 + 0.04 * torch.sigmoid(self.vol_head(h).squeeze(-1))  # (B, N) ∈ [0.01, 0.05]

        return {
            "mu": mu,
            "sigma2": sigma2,
            "L": L,
            "delta": delta,
            "sigma_target": sigma_target,
        }
