#!/usr/bin/env python3
"""Stage 3: Decision-focused fine-tuning (full unfreeze).

Loads Stage 2 checkpoint. All modules trainable.
Loss: regret + 0.1·MSE + 0.05·quantile + balance.
Optimizer: AdamW lr=1e-4, clip=0.5, ~20 epochs.

Gradients flow from regret loss all the way through the QP solver
(via KKT conditions in CVXPYLayers) into every upstream module.

THIS IS THE MOST COMPUTATIONALLY INTENSIVE STAGE — each backward pass
calls the QP solver's implicit differentiation. Plan for 3–5× longer
wall-clock time per epoch compared to Stage 2.

See §8.3 of docs/architecture_plan.pdf.
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import argparse
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from omegaconf import OmegaConf

parser = argparse.ArgumentParser()
parser.add_argument("--universe", default="tiny_synthetic")
parser.add_argument("--compute", default="single_gpu")
parser.add_argument("--stage2-ckpt", default=None)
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
from src.training.freezing import unfreeze_stage3, trainable_count
from src.training.trainer import MDCALightningModule

seed_everything(cfg.seed)

universe_dict = OmegaConf.to_container(cfg.get("universe", cfg), resolve=True)
universe = from_config(universe_dict)  # type: ignore
N = universe.N

# QP layer requires universe-specific parameters
qp_kwargs = {
    "r": cfg.model.r,
    "sector_map": universe.sector_map,
    "defensive_idx": universe.defensive_idx,
    "gamma": universe.gamma(),
    "sector_caps": OmegaConf.to_container(cfg.constraints.sector_caps),  # type: ignore
    "corr_pairs": [],  # populated from adj_matrices after build_graph
    "pair_max": cfg.constraints.corr_pair_max,
    "cvar_alpha": cfg.constraints.cvar_alpha,
    "S": cfg.model.S,
}

model = UnifiedMDCA(
    N=N,
    d=cfg.model.d, T=cfg.model.T, tau=cfg.model.tau, M=cfg.model.M,
    dim_inputs=[cfg.model.dim_ohlcv, cfg.model.dim_sentiment, cfg.model.dim_onchain, cfg.model.dim_events],
    dim_future=cfg.model.dim_future, dim_static=cfg.model.dim_static,
    K=cfg.model.K, d_regime=cfg.model.d_regime, D_RF=cfg.model.D_RF,
    r=cfg.model.r, qp_kwargs=qp_kwargs,
)

if args.stage2_ckpt:
    state = torch.load(args.stage2_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state["state_dict"], strict=False)
    print(f"Loaded Stage 2 checkpoint: {args.stage2_ckpt}")

unfreeze_stage3(model)
print(f"Stage 3: {trainable_count(model):,} trainable parameters (all)")

lm = MDCALightningModule(model, stage=3, cfg=cfg)

from src.data.datamodule import MDCADataModule
universe_dict = OmegaConf.to_container(cfg.get("universe", cfg), resolve=True)
dm = MDCADataModule(
    cfg=cfg,
    universe_dict=universe_dict,
    processed_dir=ROOT / cfg.paths.data_processed,
    train_end=cfg.get("train_end", "2024-06-30"),
    val_end=cfg.get("val_end", "2024-12-31"),
    stage=3,
)

ckpt_dir = str(ROOT / cfg.paths.checkpoints / "stage3")
callbacks = [
    ModelCheckpoint(dirpath=ckpt_dir, monitor="val/loss", mode="min", save_top_k=3, filename="stage3-{epoch:02d}-{val/loss:.4f}"),
]

trainer = pl.Trainer(
    max_epochs=cfg.training.stage3.max_epochs,
    gradient_clip_val=cfg.training.stage3.grad_clip,
    accumulate_grad_batches=cfg.get("accumulate_grad_batches", {}).get("stage3", 1),
    accelerator=cfg.get("accelerator", "auto"),
    devices=cfg.get("devices", "auto"),
    precision=cfg.get("precision", "32-true"),
    callbacks=callbacks,
)

trainer.fit(lm, datamodule=dm)
