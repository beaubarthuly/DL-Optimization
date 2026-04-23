#!/usr/bin/env python3
"""Rolling walk-forward backtest.

Loads the Stage 3 checkpoint and runs rolling backtest per §8.4.
Outputs results/backtest_results.parquet and equity curve plot.

STUB — implement after run_02_preprocess.py is complete.
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--universe", default="tiny_synthetic")
parser.add_argument("--compute", default="single_gpu")
parser.add_argument("--stage3-ckpt", required=False)
args = parser.parse_args()

print("Backtest script — stub.")
print("Implement src/evaluation/backtest.py rolling_backtest() then wire here.")
print("Expected outputs:")
print("  results/equity_curve.csv")
print("  results/metrics.json  (Sharpe, MaxDD, Calmar, Turnover)")
print("  results/regime_slices.json  (2020-03, 2021-05, 2022-11)")
