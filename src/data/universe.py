"""Universe utilities — load asset list, sectors, defensive set from config.

The actual asset universe lives in configs/universe/<name>.yaml.
Nothing here hardcodes N — everything is derived from the loaded config.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class Universe:
    """Parsed asset universe with all metadata."""
    assets: list[str]
    sector_map: dict[str, list[int]]   # sector_name → list of asset indices
    defensive_idx: list[int]
    transaction_costs: list[float]     # γ_i per asset
    static_features: dict[str, dict[str, Any]]  # raw feature dicts
    adj_matrices: dict[str, torch.Tensor] | None = field(default=None)

    @property
    def N(self) -> int:
        return len(self.assets)

    @property
    def asset_to_idx(self) -> dict[str, int]:
        return {a: i for i, a in enumerate(self.assets)}

    def gamma(self) -> torch.Tensor:
        return torch.tensor(self.transaction_costs, dtype=torch.float32)


def from_config(universe_cfg: dict[str, Any]) -> Universe:
    """Parse a universe config dict into a Universe object."""
    assets = universe_cfg["assets"]
    if not assets:
        raise ValueError("Universe config has empty 'assets' list.")

    asset_to_idx = {a: i for i, a in enumerate(assets)}

    # Sector map: sector_name → list of int indices
    sector_map: dict[str, list[int]] = {}
    for sector, ticker_list in universe_cfg.get("sectors", {}).items():
        sector_map[sector] = [asset_to_idx[t] for t in ticker_list if t in asset_to_idx]

    # Defensive set
    defensive_idx = [
        asset_to_idx[t]
        for t in universe_cfg.get("defensive_set", [])
        if t in asset_to_idx
    ]

    # Transaction costs
    txn_cfg = universe_cfg.get("transaction_costs", {})
    default_cost = 0.001
    transaction_costs = [txn_cfg.get(a, default_cost) for a in assets]

    static_features = dict(universe_cfg.get("static_features", {}))
    # Stash graph topology under magic keys so graph_builder can read them
    graph_cfg = universe_cfg.get("graph", {})
    static_features["__graph_protocol_deps__"] = graph_cfg.get("protocol_deps", [])
    static_features["__graph_liquidity_pairs__"] = graph_cfg.get("liquidity_pairs", [])

    return Universe(
        assets=assets,
        sector_map=sector_map,
        defensive_idx=defensive_idx,
        transaction_costs=transaction_costs,
        static_features=static_features,
    )


def encode_static(universe: Universe, dim_static: int) -> torch.Tensor:
    """One-hot-ish encode per-asset static features → (N, dim_static).

    This is a simple reference encoder. For production, expand to handle
    ordinal encodings, embeddings, etc.
    """
    known_categoricals = {
        "chain_type": ["L1", "L2", "EVM", "ERC20", "other"],
        "sector": ["L1", "L2", "DeFi", "Meme", "Gold", "Stable", "Infra", "Payments", "Exchange"],
    }
    known_binary = ["is_meme", "is_stablecoin", "is_gold"]

    rows: list[list[float]] = []
    for asset in universe.assets:
        feats = universe.static_features.get(asset, {})
        row: list[float] = []
        for feat_name, categories in known_categoricals.items():
            val = feats.get(feat_name, "other")
            row.extend([1.0 if val == c else 0.0 for c in categories])
        for feat_name in known_binary:
            row.append(1.0 if feats.get(feat_name, False) else 0.0)
        # Pad or truncate to dim_static
        row = row[:dim_static] + [0.0] * max(0, dim_static - len(row))
        rows.append(row)

    return torch.tensor(rows, dtype=torch.float32)  # (N, dim_static)
