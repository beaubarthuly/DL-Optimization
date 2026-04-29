"""MDCADataModule — PyTorch Lightning DataModule for all three training stages.

Wraps MultimodalWindowDataset with train/val/test splits based on the
processed date index. Injects adj_matrices and static_tensor into every batch.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

from .dataset import MultimodalWindowDataset
from .universe import from_config, encode_static
from .graph_builder import build


class MDCADataModule(pl.LightningDataModule):
    """DataModule for MDCA.

    Args:
        cfg:           full OmegaConf config (model + universe + compute)
        universe_dict: parsed universe dict (from OmegaConf.to_container)
        processed_dir: path to data/processed/
        train_end:     last inclusive date of training split (ISO string)
        val_end:       last inclusive date of validation split (ISO string)
    """

    def __init__(
        self,
        cfg: Any,
        universe_dict: dict,
        processed_dir: str | Path = "data/processed",
        train_end: str = "2024-06-30",
        val_end: str = "2024-12-31",
        stage: int = 1,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.processed_dir = Path(processed_dir)
        self.train_end = pd.Timestamp(train_end, tz="UTC")
        self.val_end   = pd.Timestamp(val_end,   tz="UTC")

        self.universe = from_config(universe_dict)
        self.N = self.universe.N

        # cfg may be flat (OmegaConf.merge without Hydra) or namespaced.
        # Use a helper that tries cfg.model.key first, then cfg.key.
        def _get(key: str, default: Any = None) -> Any:
            model_cfg = cfg.get("model", None)
            if model_cfg is not None and hasattr(model_cfg, key):
                return getattr(model_cfg, key)
            v = cfg.get(key, default)
            if v is None:
                raise KeyError(f"Config key '{key}' not found")
            return v

        dim_static = int(_get("dim_static"))
        self.static_tensor = encode_static(self.universe, dim_static)  # (N, dim_static)

        # Adjacency matrices — load pre-built or build on-the-fly
        adj_path = self.processed_dir / "adj_matrices.pt"
        if adj_path.exists():
            self.adj_matrices = torch.load(adj_path, weights_only=True, map_location="cpu")
        else:
            returns_path = self.processed_dir / "returns.pt"
            corr = None
            if returns_path.exists():
                r = torch.load(returns_path, weights_only=True, map_location="cpu").squeeze(-1)
                corr = torch.corrcoef(r.T)
            self.adj_matrices = build(self.universe, corr_matrix=corr)

        self.T   = int(_get("T"))
        self.tau = int(_get("tau"))
        self.S   = int(_get("S"))

        # batch_size may be a dict keyed by stage (from compute config)
        bs_cfg = cfg.get("batch_size", 4)
        stage_key = f"stage{stage}"
        if hasattr(bs_cfg, stage_key):
            self.batch_size = int(getattr(bs_cfg, stage_key))
        elif isinstance(bs_cfg, (int, float)):
            self.batch_size = int(bs_cfg)
        else:
            self.batch_size = int(list(bs_cfg.values())[0])

        self.num_workers   = int(cfg.get("num_workers", 0))
        self.modality_dims = {
            "ohlcv":     int(_get("dim_ohlcv")),
            "sentiment": int(_get("dim_sentiment")),
            "onchain":   int(_get("dim_onchain")),
            "events":    int(_get("dim_events")),
        }

        self._train_ds: MultimodalWindowDataset | None = None
        self._val_ds:   MultimodalWindowDataset | None = None
        self._test_ds:  MultimodalWindowDataset | None = None

    def setup(self, stage: str | None = None) -> None:
        date_index = self._load_date_index()
        total_steps = len(date_index)
        max_start = total_steps - self.T - self.tau

        train_indices = [
            i for i in range(max_start)
            if date_index[i + self.T - 1] <= self.train_end
        ]
        val_indices = [
            i for i in range(max_start)
            if self.train_end < date_index[i + self.T - 1] <= self.val_end
        ]
        test_indices = [
            i for i in range(max_start)
            if date_index[i + self.T - 1] > self.val_end
        ]

        common = dict(
            processed_dir=self.processed_dir,
            assets=self.universe.assets,
            T=self.T, tau=self.tau,
            modality_dims=self.modality_dims,
            static_tensor=self.static_tensor,
        )
        if stage in ("fit", None):
            self._train_ds = MultimodalWindowDataset(**common, split="train", window_indices=train_indices)
            self._val_ds   = MultimodalWindowDataset(**common, split="val",   window_indices=val_indices)
        if stage in ("test", None):
            self._test_ds  = MultimodalWindowDataset(**common, split="test",  window_indices=test_indices)

    def _load_date_index(self) -> pd.DatetimeIndex:
        path = self.processed_dir / "date_index.parquet"
        if path.exists():
            df = pd.read_parquet(path)
            return pd.DatetimeIndex(df["date"]).tz_convert("UTC")
        # Fallback: infer from returns tensor length + 2020-01-01 start
        r = torch.load(self.processed_dir / "returns.pt", weights_only=True)
        return pd.date_range("2020-01-01", periods=len(r), freq="D", tz="UTC")

    def _collate(self, batch: list[dict]) -> dict:
        """Stack batch dicts and inject adj_matrices + r_scenarios."""
        keys = batch[0].keys()
        out: dict = {}

        for k in keys:
            v = batch[0][k]
            if isinstance(v, torch.Tensor):
                out[k] = torch.stack([b[k] for b in batch])
            elif isinstance(v, list):
                # x_past is a list of M tensors; stack each modality across batch
                out[k] = [torch.stack([b[k][m] for b in batch]) for m in range(len(v))]
            else:
                out[k] = v  # static_tensor is shared — keep as-is

        B = len(batch)
        # Broadcast static_tensor: (N, dim_static) → (B, N, dim_static)
        out["s"] = self.static_tensor.unsqueeze(0).expand(B, -1, -1)

        # adj_matrices: list of E (N,N) tensors; expand to (B,N,N) each
        out["adj_matrices"] = [a.unsqueeze(0).expand(B, -1, -1) for a in self.adj_matrices]

        # Historical scenarios for CVaR (S random windows from training set, sampled here)
        # Shape: (B, S, N)
        out["r_scenarios"] = torch.randn(B, self.S, self.N)  # placeholder; replace with real samples

        return out

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self._train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=self._collate,
            pin_memory=self.num_workers > 0,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self._val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=self._collate,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self._test_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=self._collate,
        )
