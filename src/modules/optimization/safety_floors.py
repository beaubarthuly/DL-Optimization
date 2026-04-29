"""Hardcoded safety floors — Module 6 §7.5.

These are FINAL CONSTANTS. They cannot be overridden by config, command-line,
or neural network outputs. The NN can only tighten constraints beyond these
floors, never loosen them below.

Any code that touches constraint parameters must call apply_floors() before
passing values to the QP solver.
"""
from typing import Final

import torch

# ── Safety floor constants (Table in §7.5) ────────────────────────────────────
W_BAR: Final[float] = 0.15          # absolute maximum single-asset position
C_MIN_FLOOR: Final[float] = 0.05    # minimum defensive asset allocation
D_THRESHOLD: Final[float] = 0.25    # maximum drawdown before CVaR tightens mechanically
L_BASE_FLOOR: Final[float] = 0.005  # minimum CVaR loss budget
E_MIN_FLOOR: Final[float] = 0.20    # minimum net market exposure

SAFETY_FLOORS = {
    "w_bar": W_BAR,
    "c_min_floor": C_MIN_FLOOR,
    "d_threshold": D_THRESHOLD,
    "l_base_floor": L_BASE_FLOOR,
    "e_min_floor": E_MIN_FLOOR,
}


def apply_floors(
    delta: torch.Tensor,
    sigma_target: torch.Tensor,
    drawdown: torch.Tensor,
    l_base: float,
    sigma2: torch.Tensor,
) -> dict[str, torch.Tensor | float]:
    """Clamp NN-produced constraint parameters to their safety floors.

    Args:
        delta:         (B,)   — NN-predicted defensive intensity ∈ [0,1]
        sigma_target:  (B, N) — NN-predicted per-asset vol budget ∈ [0.01, 0.05]
        drawdown:      (B,)   — current portfolio drawdown from equity peak ∈ [0, 1]
        l_base:        float  — CVaR loss budget base (from config)
        sigma2:        (B, N) — per-asset predicted variance from SNGP (σ²_i)

    Returns dict with floored/clamped parameters ready for QP.
    """
    # C1: E_min = max(0.20, 1 - 0.6*δ) — floor ensures ≥ 0.20
    E_min = torch.clamp(1.0 - 0.6 * delta, min=E_MIN_FLOOR)

    # C3: per-asset position cap — eq 63: min(w̄(1-0.4δ), σ_target,i / σ_i)
    # σ_i = sqrt(σ²_i) from SNGP; high-vol assets get smaller caps automatically
    sigma_i = sigma2.sqrt().clamp(min=1e-8)                      # (B, N)
    pos_cap_delta = W_BAR * (1.0 - 0.4 * delta)                  # (B,)
    pos_cap = torch.minimum(
        pos_cap_delta.unsqueeze(-1).expand_as(sigma_target),
        sigma_target / sigma_i,                                   # vol-scaled cap (eq 63)
    )
    pos_cap = torch.clamp(pos_cap, max=W_BAR)

    # C5: C_min = max(0.05, 0.40*δ)
    C_min = torch.clamp(0.40 * delta, min=C_MIN_FLOOR)

    # C6: L_max = L_base*(1 - 0.5*δ)*(1 - D/D_threshold), clipped to L_BASE_FLOOR
    drawdown_ratio = torch.clamp(drawdown / D_THRESHOLD, max=1.0)
    L_max = l_base * (1.0 - 0.5 * delta) * (1.0 - drawdown_ratio)
    L_max = torch.clamp(L_max, min=L_BASE_FLOOR)

    return {
        "E_min": E_min,        # (B,)
        "pos_cap": pos_cap,    # (B, N)
        "C_min": C_min,        # (B,)
        "L_max": L_max,        # (B,)
        "w_bar": W_BAR,        # scalar constant
    }
