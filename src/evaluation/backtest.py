"""Rolling walk-forward backtest — §8.4.

Trains on a rolling window, tests on the next unseen period.
Returns a DataFrame of realized portfolio returns per step.
"""
from __future__ import annotations

from typing import Any

import torch


def rolling_backtest(
    model: Any,
    data_cfg: Any,
    universe: Any,
    n_folds: int = 5,
    device: str = "cpu",
) -> dict[str, Any]:
    """Stub — implement after run_02_preprocess.py produces processed data.

    Args:
        model:     trained UnifiedMDCA
        data_cfg:  data config (date_start, date_end, backtest settings)
        universe:  Universe object
        n_folds:   number of walk-forward folds
        device:    torch device

    Returns dict with:
        'w_series':    (steps, N) portfolio weights per rebalancing step
        'r_realized':  (steps,)  realized portfolio returns
        'equity_curve':(steps,)  cumulative portfolio value (starting at 1.0)
    """
    raise NotImplementedError(
        "Implement after run_02_preprocess.py is complete and produces "
        "data/processed/*.pt files. See scripts/run_07_backtest.py for driver."
    )
