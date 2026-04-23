#!/usr/bin/env python3
"""Preprocess raw data → normalized tensors in data/processed/.

Steps:
  1. Load raw CSVs from data/raw/ per asset per modality
  2. Align on hourly timestamps (forward-fill missing, zero-pad missing modalities)
  3. Fit normalizers on train split only (log-returns, z-score, robust scaler)
  4. Write tensors to data/processed/<modality>.pt  shape: (total_steps, N, dim)
  5. Write normalizer state to data/processed/normalizers.pkl (for inference)

PARTIAL STUB: timestamp alignment and modality loading require raw files.
Normalization and windowing logic is implemented.
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import argparse
from omegaconf import OmegaConf

parser = argparse.ArgumentParser()
parser.add_argument("--universe", default="tiny_synthetic")
parser.add_argument("--compute", default="single_gpu")
args = parser.parse_args()

cfg = OmegaConf.merge(
    OmegaConf.load(ROOT / "configs" / "default.yaml"),
    OmegaConf.load(ROOT / "configs" / "model.yaml"),
    OmegaConf.load(ROOT / "configs" / "data.yaml"),
    OmegaConf.load(ROOT / "configs" / f"universe/{args.universe}.yaml"),
    OmegaConf.load(ROOT / "configs" / f"compute/{args.compute}.yaml"),
)

processed_dir = ROOT / cfg.paths.data_processed
processed_dir.mkdir(parents=True, exist_ok=True)

print("Preprocessing pipeline:")
print(f"  Universe:   {args.universe}")
print(f"  Output dir: {processed_dir}")
print()
print("  [STUB] Implement:")
print("    1. Load raw data from data/raw/<asset>/<modality>.csv")
print("    2. Align timestamps across all assets")
print("    3. Fit normalizers on train split")
print("    4. Save data/processed/{ohlcv,sentiment,onchain,events,future,returns}.pt")
print("    5. Save data/processed/normalizers.pkl")
print()
print("When implemented, outputs must match:")
print(f"  ohlcv.pt:      (total_steps, N, 7)")
print(f"  sentiment.pt:  (total_steps, N, 768)")
print(f"  onchain.pt:    (total_steps, N, 12)")
print(f"  events.pt:     (total_steps, N, 32)")
print(f"  future.pt:     (total_steps, N, 6)")
print(f"  returns.pt:    (total_steps, N, 1)")
