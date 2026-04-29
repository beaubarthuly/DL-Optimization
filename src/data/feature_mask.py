"""Feature availability mask for on-chain modality.

Produces a binary mask tensor of shape (N, F) where mask[i, j] = 1 if
feature j is available for asset i, else 0 (zero-filled in the input tensor).

Usage in TFT forward pass:
    The mask is concatenated as an additional channel to x^(3) (on-chain input),
    making dim_inputs[2] = 11 features + 11 mask bits = 22. The TFT's VSN then
    learns to down-weight masked (zero-filled) channels automatically.

    Alternatively, pass mask as a static covariate — both approaches are valid.
    Zero-fill + mask channel is the standard approach in the irregular time-series
    literature (GRU-D, mTAND) and composes cleanly with TFT's variable selection.

See docs/feature_decision.md for the full per-(asset, feature) source matrix.
"""
from __future__ import annotations

import torch


# Canonical feature ordering (F8 dropped — see feature_decision.md)
FEATURE_NAMES = [
    "f1_active_addresses",
    "f2_tx_volume_usd",
    "f3_exchange_inflow",
    "f4_exchange_outflow",
    "f5_network_growth",
    "f6_mvrv_ratio",
    "f7_nvt_ratio",       # computed: f2 / market_cap — masked where f2 masked
    "f9_velocity",        # computed: f2 / supply    — masked where f2 masked
    "f10_supply_on_ex",
    "f11_tvl",
    "f12_dev_activity",
]
N_FEATURES = len(FEATURE_NAMES)  # 11
F = {name: i for i, name in enumerate(FEATURE_NAMES)}  # name → index


def build_mask(assets: list[str]) -> torch.Tensor:
    """Build the (N, F) feature availability mask for a given asset list.

    Args:
        assets: list of lowercase ticker symbols in the order used by the model

    Returns:
        mask: bool tensor of shape (N, 11), True where feature is available
    """
    N = len(assets)
    mask = torch.zeros(N, N_FEATURES, dtype=torch.bool)

    for i, asset in enumerate(assets):
        a = asset.lower()

        # F1: active addresses — CM community (18/25) + BIC patch
        if a not in {"sol", "avax", "atom", "shib", "pepe", "grt", "fil"}:
            mask[i, F["f1_active_addresses"]] = True

        # F2: tx volume USD — BIC scrape for most, Dune for ERC-20s
        # Expected missing: PAXG, XAUT (no BIC coverage, no Dune)
        if a not in {"paxg", "xaut"}:
            mask[i, F["f2_tx_volume_usd"]] = True

        # F3/F4: exchange flows — CM (BTC/ETH) + Dune (ERC-20s)
        evm_tokens = {"shib","pepe","uni","aave","mkr","crv","ldo","link","grt","dai"}
        if a in {"btc", "eth"} | evm_tokens:
            mask[i, F["f3_exchange_inflow"]]  = True
            mask[i, F["f4_exchange_outflow"]] = True

        # F5: network growth — BIC scrape
        # Missing: SHIB, PEPE, GRT, FIL, ATOM (not on BIC or no data)
        if a not in {"shib", "pepe", "grt", "fil", "atom", "paxg", "xaut"}:
            mask[i, F["f5_network_growth"]] = True

        # F6: MVRV ratio — CM community (18/25)
        if a not in {"sol", "avax", "atom", "shib", "pepe", "grt", "fil"}:
            mask[i, F["f6_mvrv_ratio"]] = True

        # F7: NVT (computed from F2 + market cap) — wherever F2 exists
        if mask[i, F["f2_tx_volume_usd"]]:
            mask[i, F["f7_nvt_ratio"]] = True

        # F9: velocity (computed from F2 + supply) — wherever F2 exists
        if mask[i, F["f2_tx_volume_usd"]]:
            mask[i, F["f9_velocity"]] = True

        # F10: supply on exchanges — CM (BTC/ETH) or reconstructed from F3-F4 cumsum
        # Available wherever F3/F4 are available (cumsum reconstruction)
        if mask[i, F["f3_exchange_inflow"]]:
            mask[i, F["f10_supply_on_ex"]] = True

        # F11: TVL — DefiLlama, DeFi assets only
        defi = {"uni", "aave", "mkr", "crv", "ldo", "dai"}
        if a in defi:
            mask[i, F["f11_tvl"]] = True

        # F12: developer activity — GitHub API (most assets have public repos)
        no_gh = {"doge", "shib", "pepe", "xrp", "ltc", "xlm", "paxg", "xaut"}
        if a not in no_gh:
            mask[i, F["f12_dev_activity"]] = True

    return mask


def apply_mask(
    x: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-fill missing features and concatenate the mask as extra channels.

    Args:
        x:    (B, N, T, F) on-chain feature tensor — NaN where missing
        mask: (N, F) bool availability mask from build_mask()

    Returns:
        x_filled: (B, N, T, F)    — NaNs replaced with 0.0
        x_masked: (B, N, T, 2*F)  — x_filled concat mask broadcast to same shape
    """
    # Broadcast mask to (1, N, 1, F) then expand
    m = mask.float().unsqueeze(0).unsqueeze(2)  # (1, N, 1, F)
    m = m.expand_as(x)                           # (B, N, T, F)

    x_filled = torch.nan_to_num(x, nan=0.0) * m  # zero out masked positions
    x_masked = torch.cat([x_filled, m], dim=-1)  # (B, N, T, 2*F)

    return x_filled, x_masked


def reconstruct_f10(
    f3_inflow: torch.Tensor,
    f4_outflow: torch.Tensor,
) -> torch.Tensor:
    """Reconstruct supply-on-exchanges from cumulative exchange flows.

    F10[t] = cumsum(F3[t] - F4[t])

    The intercept (absolute level on day 0) is unknown — treated as a per-asset
    learned bias in the model. The series captures flow dynamics correctly.

    Args:
        f3_inflow:  (B, N, T) exchange inflow in USD
        f4_outflow: (B, N, T) exchange outflow in USD

    Returns:
        f10: (B, N, T) reconstructed supply on exchanges (flow-derived, zero-intercept)
    """
    net_flow = f3_inflow - f4_outflow          # (B, N, T)
    return torch.cumsum(net_flow, dim=-1)       # (B, N, T)
