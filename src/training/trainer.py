"""PyTorch Lightning module wrapping UnifiedMDCA for all three training stages.

Shared logic: optimizer, LR scheduling, gradient clipping, logging.
Stage-specific logic: different losses, frozen/unfrozen modules.
"""
from __future__ import annotations
from typing import Any

import torch
import torch.nn as nn
import pytorch_lightning as pl

from ..model import UnifiedMDCA
from ..losses import quantile_loss, contrastive_loss, balance_loss, regret_loss


class MDCALightningModule(pl.LightningModule):
    """Universal Lightning wrapper for stages 1, 2, 3.

    Args:
        model:     UnifiedMDCA instance
        stage:     1 | 2 | 3
        cfg:       full OmegaConf/dict config
        quantiles: TFT quantile levels
    """

    def __init__(
        self,
        model: UnifiedMDCA,
        stage: int,
        cfg: Any,
        quantiles: list[float] = [0.1, 0.5, 0.9],
    ) -> None:
        super().__init__()
        self.model = model
        self.stage = stage
        self.cfg = cfg
        self.quantiles = quantiles
        self.save_hyperparameters(ignore=["model"])

    # ── Stage-specific loss computation ───────────────────────────────────────

    def _compute_loss(self, batch: dict, out: dict) -> tuple[torch.Tensor, dict]:
        stage_cfg = getattr(self.cfg.training, f"stage{self.stage}")
        losses: dict[str, torch.Tensor] = {}

        if self.stage == 1:
            # Quantile loss only (§8.1)
            losses["quantile"] = quantile_loss(batch["y"], out["y_hat"], self.quantiles)
            total = losses["quantile"]

        elif self.stage == 2:
            # MSE + contrastive + balance (§8.2)
            losses["mse"] = nn.functional.mse_loss(
                out["mu"], batch["r_realized"][:, :, 0]  # use first horizon return
            )
            # Contrastive: between modality 0 (OHLCV) and modality 1 (Sentiment)
            m_tokens = out["modality_tokens"]  # (B, N, M, d)
            losses["contrastive"] = contrastive_loss(m_tokens[:, :, 0], m_tokens[:, :, 1])
            losses["balance"] = balance_loss(out["expert_weights"], stage_cfg.lambda_balance)
            total = (
                losses["mse"]
                + stage_cfg.lambda_contrastive * losses["contrastive"]
                + losses["balance"]
            )

        else:  # stage == 3
            # Regret + MSE + quantile + balance (§8.3, eq 77)
            # Oracle weights: QP with perfect-foresight returns (computed externally)
            # For now, treat r_realized as a stand-in target
            r = batch["r_realized"][:, :, 0]
            losses["regret"] = regret_loss(r, batch.get("w_oracle", out["w_star"]), out["w_star"])
            losses["mse"] = nn.functional.mse_loss(out["mu"], r)
            losses["quantile"] = quantile_loss(batch["y"], out["y_hat"], self.quantiles)
            losses["balance"] = balance_loss(out["expert_weights"], stage_cfg.lambda_balance)
            total = (
                losses["regret"]
                + stage_cfg.lambda_mse * losses["mse"]
                + stage_cfg.lambda_quantile * losses["quantile"]
                + losses["balance"]
            )

        return total, losses

    # ── Lightning hooks ───────────────────────────────────────────────────────

    def forward(self, batch: dict, solve_qp: bool = True) -> dict:
        return self.model(
            x_past=batch["x_past"],
            x_future=batch["x_future"],
            s=batch["s"],
            rho=batch["rho"],
            adj_matrices=batch["adj_matrices"],
            w_prev=batch["w_prev"],
            r_scenarios=batch.get("r_scenarios", torch.zeros(
                batch["s"].shape[0], self.model.qp.S if self.model.qp else 500, self.model.N,
                device=self.device,
            )),
            drawdown=batch.get("drawdown", torch.zeros(batch["s"].shape[0], device=self.device)),
            solve_qp=solve_qp and self.stage == 3,
        )

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        out = self(batch, solve_qp=(self.stage == 3))
        total, losses = self._compute_loss(batch, out)
        self.log("train/loss", total, prog_bar=True)
        for k, v in losses.items():
            self.log(f"train/{k}", v)
        return total

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        out = self(batch, solve_qp=(self.stage == 3))
        total, losses = self._compute_loss(batch, out)
        self.log("val/loss", total, prog_bar=True, sync_dist=True)

    def configure_optimizers(self) -> dict:
        stage_cfg = getattr(self.cfg.training, f"stage{self.stage}")
        opt = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=stage_cfg.lr,
            weight_decay=stage_cfg.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=stage_cfg.max_epochs
        )
        return {"optimizer": opt, "lr_scheduler": scheduler}
