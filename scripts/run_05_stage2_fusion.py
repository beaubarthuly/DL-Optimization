#!/usr/bin/env python3
"""Stage 2: Fusion + Cross-Asset + MMoE + SNGP training.

Loads Stage 1 checkpoint. Unfreeze: fusion, cross-asset, MMoE, SNGP.
TFT input projections remain frozen; higher TFT layers fine-tune.
Loss: MSE + contrastive + balance.
Optimizer: AdamW lr=5e-4, ~30 epochs.

See §8.2 of docs/architecture_plan.pdf.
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
parser.add_argument("--stage1-ckpt", default=None, help="Path to Stage 1 checkpoint")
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
from src.data.universe import from_config
from src.model import UnifiedMDCA
from src.training.freezing import unfreeze_stage2, trainable_count
from src.training.trainer import MDCALightningModule

seed_everything(cfg.seed)

universe = from_config(OmegaConf.to_container(cfg.get("universe", cfg), resolve=True))  # type: ignore
N = universe.N

model = UnifiedMDCA(
    N=N,
    d=cfg.model.d, T=cfg.model.T, tau=cfg.model.tau, M=cfg.model.M,
    dim_inputs=[cfg.model.dim_ohlcv, cfg.model.dim_sentiment, cfg.model.dim_onchain, cfg.model.dim_events],
    dim_future=cfg.model.dim_future, dim_static=cfg.model.dim_static,
    K=cfg.model.K, d_regime=cfg.model.d_regime, D_RF=cfg.model.D_RF,
    r=cfg.model.r, S=cfg.model.S,
)

if args.stage1_ckpt:
    state = torch.load(args.stage1_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state["state_dict"], strict=False)
    print(f"Loaded Stage 1 checkpoint: {args.stage1_ckpt}")

unfreeze_stage2(model)
print(f"Stage 2: {trainable_count(model):,} trainable parameters")

lm = MDCALightningModule(model, stage=2, cfg=cfg)

from src.data.datamodule import MDCADataModule
universe_dict = OmegaConf.to_container(cfg.get("universe", cfg), resolve=True)
dm = MDCADataModule(
    cfg=cfg,
    universe_dict=universe_dict,
    processed_dir=ROOT / cfg.paths.data_processed,
    train_end=cfg.get("train_end", "2024-06-30"),
    val_end=cfg.get("val_end", "2024-12-31"),
    stage=2,
)

ckpt_dir = str(ROOT / cfg.paths.checkpoints / "stage2")
callbacks = [
    ModelCheckpoint(dirpath=ckpt_dir, monitor="val/loss", mode="min", save_top_k=2),
    EarlyStopping(monitor="val/loss", patience=10, mode="min"),
]

trainer = pl.Trainer(
    max_epochs=cfg.training.stage2.max_epochs,
    gradient_clip_val=cfg.training.stage2.grad_clip,
    accelerator=cfg.get("accelerator", "auto"),
    devices=cfg.get("devices", "auto"),
    precision=cfg.get("precision", "32-true"),
    callbacks=callbacks,
)

trainer.fit(lm, datamodule=dm)
