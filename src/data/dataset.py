"""MultimodalWindowDataset — rolling-window dataset over processed parquet files.

Yields one training sample per (asset group, time window):
    x_past:    list of M tensors (N, T, dim_m)   — past modality inputs
    x_future:  (N, tau, dim_future)               — known future covariates
    s:         (N, dim_static)                    — static covariates (shared across windows)
    y:         (N, tau)                           — realized returns (forecast target)
    r_realized:(N, tau)                           — same as y (used for regret loss)
    rho:       (d_regime,)                        — observable regime features
    w_prev:    (N,)                               — equal-weight init or previous step

The dataset expects data in `data/processed/<asset>_<modality>.parquet` format,
written by scripts/run_02_preprocess.py.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


class MultimodalWindowDataset(Dataset):
    """Rolling-window dataset for the full architecture.

    Args:
        processed_dir: path to data/processed/
        assets:        list of asset tickers
        T:             lookback window
        tau:           forecast horizon
        modality_dims: dict with keys 'ohlcv', 'sentiment', 'onchain', 'events'
        static_tensor: (N, dim_static) pre-encoded static covariates
        split:         'train' | 'val' | 'test'  (from splits.py index)
        window_indices: list of int start indices for this split
    """

    def __init__(
        self,
        processed_dir: str | Path,
        assets: list[str],
        T: int,
        tau: int,
        modality_dims: dict[str, int],
        static_tensor: torch.Tensor,
        split: str = "train",
        window_indices: list[int] | None = None,
    ) -> None:
        self.processed_dir = Path(processed_dir)
        self.assets = assets
        self.N = len(assets)
        self.T = T
        self.tau = tau
        self.static_tensor = static_tensor  # (N, dim_static)

        # Load pre-processed tensors from parquet
        # Shape convention: (total_steps, N, feature_dim) per modality
        self._data: dict[str, torch.Tensor] = {}
        self._load_data()

        total_steps = next(iter(self._data.values())).shape[0]
        max_start = total_steps - T - tau

        if window_indices is None:
            self.indices = list(range(max_start))
        else:
            self.indices = [i for i in window_indices if i < max_start]

    def _load_data(self) -> None:
        """Load parquet files into memory as tensors.

        Stub — run_02_preprocess.py must write these files first.
        Expected files: data/processed/{modality}.pt (torch tensors, shape [steps, N, dim])
        """
        for modality in ["ohlcv", "sentiment", "onchain", "events", "future", "returns"]:
            fpath = self.processed_dir / f"{modality}.pt"
            if fpath.exists():
                self._data[modality] = torch.load(fpath, map_location="cpu", weights_only=True)
            else:
                raise FileNotFoundError(
                    f"Processed data not found: {fpath}. Run scripts/run_02_preprocess.py first."
                )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        start = self.indices[idx]
        end_past = start + self.T
        end_future = end_past + self.tau

        x_past = [
            self._data["ohlcv"][start:end_past],       # (T, N, 7)
            self._data["sentiment"][start:end_past],   # (T, N, 768)
            self._data["onchain"][start:end_past],     # (T, N, 22)  — 11 features + 11 mask channels
            self._data["events"][start:end_past],      # (T, N, 32)
        ]
        # Reshape to (N, T, dim) convention expected by model
        x_past = [x.permute(1, 0, 2) for x in x_past]  # each (N, T, dim)

        x_future = self._data["future"][end_past:end_future].permute(1, 0, 2)  # (N, tau, 6)
        y = self._data["returns"][end_past:end_future].permute(1, 0, 2).squeeze(-1)  # (N, tau)

        # Simple regime proxy: last-step realized vol of BTC (index 0)
        # Replace with real regime signal in run_02_preprocess.py
        rho = torch.zeros(8)  # (d_regime,) — stub

        return {
            "x_past": x_past,
            "x_future": x_future,
            "s": self.static_tensor,   # (N, dim_static)
            "y": y,
            "r_realized": y,
            "rho": rho,
            "w_prev": torch.ones(self.N) / self.N,  # equal weight init
        }
