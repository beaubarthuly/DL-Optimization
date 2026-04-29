#!/usr/bin/env python3
"""Stage 1: Temporal Fusion Transformer pretraining.

Trains TFT encoder only (all other modules frozen).
Loss: quantile (pinball) loss on multi-horizon return forecasts.
Optimizer: AdamW lr=1e-3, clip=1.0, ~50 epochs.

See §8.1 of docs/architecture_plan.pdf.
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import argparse
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from omegaconf import OmegaConf

parser = argparse.ArgumentParser()
parser.add_argument("--universe", default="tiny_synthetic")
parser.add_argument("--compute", default="single_gpu")
parser.add_argument("--ckpt-dir", default=None)
args = parser.parse_args()

cfg = OmegaConf.merge(
    OmegaConf.load(ROOT / "configs" / "default.yaml"),
    OmegaConf.load(ROOT / "configs" / "model.yaml"),
    OmegaConf.load(ROOT / "configs" / "training.yaml"),
    OmegaConf.load(ROOT / "configs" / "constraints.yaml"),
    OmegaConf.load(ROOT / "configs" / f"universe/{args.universe}.yaml"),
    OmegaConf.load(ROOT / "configs" / f"compute/{args.compute}.yaml"),
)

from src.seeding import seed_everything
from src.data.universe import from_config, encode_static
from src.model import UnifiedMDCA
from src.training.freezing import unfreeze_stage1, trainable_count
from src.training.trainer import MDCALightningModule

seed_everything(cfg.seed)

universe_dict = OmegaConf.to_container(cfg.get("universe", cfg), resolve=True)
universe = from_config(universe_dict)  # type: ignore
N = universe.N
print(f"Universe: N={N} assets")

# Build model
model = UnifiedMDCA(
    N=N,
    d=cfg.model.d, T=cfg.model.T, tau=cfg.model.tau, M=cfg.model.M,
    dim_inputs=[cfg.model.dim_ohlcv, cfg.model.dim_sentiment, cfg.model.dim_onchain, cfg.model.dim_events],
    dim_future=cfg.model.dim_future, dim_static=cfg.model.dim_static,
    K=cfg.model.K, d_regime=cfg.model.d_regime, D_RF=cfg.model.D_RF,
    r=cfg.model.r, S=cfg.model.S,
)

unfreeze_stage1(model)
print(f"Stage 1: {trainable_count(model):,} trainable parameters")

lm = MDCALightningModule(model, stage=1, cfg=cfg)

from src.data.datamodule import MDCADataModule
dm = MDCADataModule(
    cfg=cfg,
    universe_dict=universe_dict,
    processed_dir=ROOT / cfg.paths.data_processed,
    train_end=cfg.get("train_end", "2024-06-30"),
    val_end=cfg.get("val_end", "2024-12-31"),
    stage=1,
)

ckpt_dir = args.ckpt_dir or str(ROOT / cfg.paths.checkpoints / "stage1")
callbacks = [
    ModelCheckpoint(dirpath=ckpt_dir, monitor="val/loss", mode="min", save_top_k=2),
    EarlyStopping(monitor="val/loss", patience=cfg.training.stage1.patience, mode="min"),
]

trainer = pl.Trainer(
    max_epochs=cfg.training.stage1.max_epochs,
    gradient_clip_val=cfg.training.stage1.grad_clip,
    accelerator=cfg.get("accelerator", "auto"),
    devices=cfg.get("devices", "auto"),
    precision=cfg.get("precision", "32-true"),
    callbacks=callbacks,
    log_every_n_steps=10,
    enable_progress_bar=True,
)

trainer.fit(lm, datamodule=dm)
