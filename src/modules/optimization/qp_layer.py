"""Differentiable Portfolio QP Layer — Module 6 (§7, eqs 58–71).

Uses CVXPYLayers to solve the mean-variance optimization problem inside the
forward pass and differentiate through the KKT optimality conditions on the
backward pass. This is what enables end-to-end decision-focused training.

Objective (eq 59):
  min_w   w^T Σ w  −  λ μ^T w  +  Σ_i γ_i |w_i − w_i^prev|

Subject to constraints C1–C7 (eqs 61–70).

NOTE: CVXPYLayers solves one batch item at a time internally when using
    some constraint structures. For large N or S (CVaR scenarios), Stage 3
    training will be the pipeline bottleneck. This is expected and documented.

NOTE: The absolute-value transaction cost |w_i − w_i^prev| is linearized via
    auxiliary variables t_i ≥ 0 with  t_i ≥ w_i − w_prev_i  and
    t_i ≥ w_prev_i − w_i, giving a linear term γ^T t in the objective.
"""
from __future__ import annotations

import cvxpy as cp
import torch
import torch.nn as nn
from cvxpylayers.torch import CvxpyLayer


class PortfolioQPLayer(nn.Module):
    """Differentiable QP layer for a fixed asset universe of size N.

    Args:
        N:               number of assets
        S:               number of CVaR scenarios
        sector_map:      dict mapping sector_name → list of asset indices
        defensive_idx:   list of indices for defensive assets (D set)
        gamma:           (N,) per-asset transaction cost vector
        lambda_ret:      risk-aversion / return weight λ in objective
        sector_caps:     dict sector_name → max exposure fraction
        corr_pairs:      list of (i, j) index pairs with corr > τ
        pair_max:        P_max for correlated pairs (default 0.20)
        cvar_alpha:      CVaR tail probability α (default 0.05)
    """

    def __init__(
        self,
        N: int,
        S: int,
        r: int = 10,
        sector_map: dict[str, list[int]] | None = None,
        defensive_idx: list[int] | None = None,
        gamma: torch.Tensor | None = None,
        lambda_ret: float = 1.0,
        sector_caps: dict[str, float] | None = None,
        corr_pairs: list[tuple[int, int]] | None = None,
        pair_max: float = 0.20,
        cvar_alpha: float = 0.05,
    ) -> None:
        super().__init__()
        self.N = N
        self.S = S
        self.r = r
        sector_map = sector_map or {}
        defensive_idx = defensive_idx or []
        if gamma is None:
            gamma = torch.zeros(N)
        self.sector_map = sector_map
        self.defensive_idx = defensive_idx
        self.lambda_ret = lambda_ret
        self.pair_max = pair_max
        self.cvar_alpha = cvar_alpha
        self.register_buffer("gamma", gamma)

        sector_caps = sector_caps or {}
        corr_pairs = corr_pairs or []

        # Build CVXPY problem with parameters for differentiable inputs
        self._build_cvxpy_problem(N, S, r, sector_map, defensive_idx, sector_caps, corr_pairs, pair_max, cvar_alpha)

    def _build_cvxpy_problem(
        self,
        N: int,
        S: int,
        r: int,
        sector_map: dict[str, list[int]],
        defensive_idx: list[int],
        sector_caps: dict[str, float],
        corr_pairs: list[tuple[int, int]],
        pair_max: float,
        cvar_alpha: float,
    ) -> None:
        """Construct the CVXPY problem and wrap it in CvxpyLayer."""
        # Decision variables
        w = cp.Variable(N, name="w")          # portfolio weights
        t = cp.Variable(N, nonneg=True)       # transaction cost auxiliary |w - w_prev|
        nu = cp.Variable()                    # CVaR VaR threshold
        u = cp.Variable(S, nonneg=True)       # CVaR auxiliary variables

        # Parameters (these are the differentiable inputs)
        mu_p = cp.Parameter(N, name="mu")                     # expected returns
        L_p = cp.Parameter((N, r), name="L")                  # low-rank cov factor (rank r)
        sigma2_p = cp.Parameter(N, nonneg=True, name="sigma2") # diagonal variances
        w_prev_p = cp.Parameter(N, name="w_prev")             # previous weights
        r_scenarios_p = cp.Parameter((S, N), name="r_scen")   # historical return scenarios
        E_min_p = cp.Parameter(nonneg=True, name="E_min")     # adaptive net exposure floor
        pos_cap_p = cp.Parameter(N, nonneg=True, name="pos_cap")  # per-asset position cap
        C_min_p = cp.Parameter(nonneg=True, name="C_min")     # defensive asset floor
        L_max_p = cp.Parameter(nonneg=True, name="L_max")     # CVaR budget

        # Objective: risk − return + transaction cost (eq 59)
        # Risk = ‖L^T w‖² + w^T diag(σ²) w  (efficient low-rank decomp, eq 60)
        risk = cp.sum_squares(L_p.T @ w) + cp.sum(cp.multiply(sigma2_p, cp.square(w)))
        ret = mu_p @ w
        txn_cost = self.gamma.numpy() @ t  # type: ignore[union-attr]

        objective = cp.Minimize(risk - self.lambda_ret * ret + txn_cost)

        constraints = [
            # C1: adaptive net exposure
            w @ cp.ones(N) >= E_min_p,
            w @ cp.ones(N) <= 1.0,
            # C2: long-only
            w >= 0,
            # C3: volatility-scaled position caps
            w <= pos_cap_p,
            # Transaction cost linearization
            t >= w - w_prev_p,
            t >= w_prev_p - w,
            # C5: defensive asset floor
            cp.sum(w[defensive_idx]) >= C_min_p,
            # C6: CVaR constraint (Rockafellar–Uryasev, eqs 66–68)
            nu + (1.0 / (cvar_alpha * S)) * cp.sum(u) <= L_max_p,
            u >= -r_scenarios_p @ w - nu,
        ]

        # C4: sector exposure limits
        for sector, idx in sector_map.items():
            if idx and sector in sector_caps:
                constraints.append(cp.sum(w[idx]) <= sector_caps[sector])

        # C7: correlated pair concentration
        for i, j in corr_pairs:
            constraints.append(w[i] + w[j] <= pair_max)

        problem = cp.Problem(objective, constraints)
        assert problem.is_dcp(), "QP problem must be DCP for CvxpyLayer to differentiate it."

        self.layer = CvxpyLayer(
            problem,
            parameters=[mu_p, L_p, sigma2_p, w_prev_p, r_scenarios_p, E_min_p, pos_cap_p, C_min_p, L_max_p],
            variables=[w],
        )

    def forward(
        self,
        mu: torch.Tensor,
        L: torch.Tensor,
        sigma2: torch.Tensor,
        w_prev: torch.Tensor,
        r_scenarios: torch.Tensor,
        floored_params: dict[str, torch.Tensor | float],
    ) -> torch.Tensor:
        """
        mu:         (B, N)   — expected returns from SNGP
        L:          (B, N, r)— low-rank cov factor from SNGP
        sigma2:     (B, N)   — diagonal variances from SNGP
        w_prev:     (B, N)   — previous portfolio weights
        r_scenarios:(B, S, N)— historical return scenarios for CVaR
        floored_params: output of apply_floors()

        Returns w*: (B, N)   — optimal portfolio weights
        """
        B = mu.shape[0]
        E_min = floored_params["E_min"]       # (B,)
        pos_cap = floored_params["pos_cap"]   # (B, N)
        C_min = floored_params["C_min"]       # (B,)
        L_max = floored_params["L_max"]       # (B,)

        solutions = []
        for b in range(B):
            (w_star,) = self.layer(
                mu[b], L[b], sigma2[b], w_prev[b], r_scenarios[b],
                E_min[b : b + 1], pos_cap[b], C_min[b : b + 1], L_max[b : b + 1],
                solver_args={"solve_method": "ECOS"},
            )
            solutions.append(w_star)

        return torch.stack(solutions, dim=0)  # (B, N)
