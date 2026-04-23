#!/usr/bin/env python3
"""Final evaluation: metrics, Diebold-Mariano test, regime slices, interpretability.

STUB — implement after backtest results are available.
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

print("Evaluation script — stub.")
print("Implement after run_07_backtest.py produces results/equity_curve.csv.")
print("Planned outputs:")
print("  Sharpe, MaxDD, Calmar, Turnover printed to stdout")
print("  Diebold-Mariano p-value vs. equal-weight baseline")
print("  Per-regime Sharpe (bull, bear, range, crash)")
print("  VSN weight heatmaps saved to results/interpretability/")
print("  δ trajectory over time saved to results/delta_trajectory.csv")
