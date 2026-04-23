#!/usr/bin/env python3
"""Build and save the heterogeneous asset graph adjacency matrices.

Reads sector/protocol_dep/liquidity structure from the universe config.
Computes correlation edges from processed return data.
Saves 4 adjacency matrices to data/processed/adj_matrices.pt.
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import argparse
import torch
from omegaconf import OmegaConf

parser = argparse.ArgumentParser()
parser.add_argument("--universe", default="tiny_synthetic")
args = parser.parse_args()

cfg = OmegaConf.merge(
    OmegaConf.load(ROOT / "configs" / "default.yaml"),
    OmegaConf.load(ROOT / "configs" / f"universe/{args.universe}.yaml"),
)

from src.data.universe import from_config
from src.data.graph_builder import build

universe = from_config(OmegaConf.to_container(cfg.get("universe", cfg), resolve=True))  # type: ignore

# Try to load returns for correlation matrix
processed_dir = ROOT / cfg.paths.data_processed
corr_matrix = None
returns_path = processed_dir / "returns.pt"
if returns_path.exists():
    r = torch.load(returns_path, map_location="cpu", weights_only=True)  # (steps, N, 1)
    r = r.squeeze(-1)  # (steps, N)
    corr_matrix = torch.corrcoef(r.T)  # (N, N)
    print(f"Computed correlation matrix from {len(r)} hourly steps.")
else:
    print("No processed returns found — correlation edges will be empty.")
    print("Run run_02_preprocess.py first for correlation-based edges.")

adjs = build(universe, corr_matrix=corr_matrix)

out_path = processed_dir / "adj_matrices.pt"
processed_dir.mkdir(parents=True, exist_ok=True)
torch.save(adjs, out_path)
print(f"Saved {len(adjs)} adjacency matrices to {out_path}")
for etype, adj in zip(["sector", "protocol_dep", "correlation", "liquidity"], adjs):
    n_edges = int(adj.sum().item())
    print(f"  {etype:<15} {n_edges} edges")
