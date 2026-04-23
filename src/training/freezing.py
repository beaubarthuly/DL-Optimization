"""Freeze / unfreeze module subsets for staged training.

Each stage has a different set of trainable parameters (§8):
  Stage 1: TFT encoder only
  Stage 2: Fusion, cross-asset, MMoE, SNGP, constraint head (TFT input proj frozen)
  Stage 3: All modules (full unfreeze)
"""
import torch.nn as nn

from ..model import UnifiedMDCA


def _set_grad(module: nn.Module, requires_grad: bool) -> None:
    for p in module.parameters():
        p.requires_grad_(requires_grad)


def freeze_all(model: UnifiedMDCA) -> None:
    _set_grad(model, False)


def unfreeze_stage1(model: UnifiedMDCA) -> None:
    """Stage 1: TFT encoder only (§8.1)."""
    freeze_all(model)
    _set_grad(model.tft, True)


def unfreeze_stage2(model: UnifiedMDCA) -> None:
    """Stage 2: fusion, cross-asset, MMoE, SNGP; keep TFT input proj frozen (§8.2)."""
    freeze_all(model)
    _set_grad(model.fusion, True)
    _set_grad(model.han, True)
    _set_grad(model.set_transformer, True)
    _set_grad(model.cross_asset_combine, True)
    _set_grad(model.mmoe, True)
    _set_grad(model.sngp, True)
    # Keep TFT input projections frozen
    _set_grad(model.tft.input_projs, False)
    _set_grad(model.tft.future_proj, False)
    # Allow TFT's higher-level components to fine-tune
    _set_grad(model.tft.vsn, True)
    _set_grad(model.tft.static_enc, True)
    _set_grad(model.tft.lstm_ed, True)
    _set_grad(model.tft.enrichment, True)
    _set_grad(model.tft.attention, True)
    _set_grad(model.tft.quant_heads, True)


def unfreeze_stage3(model: UnifiedMDCA) -> None:
    """Stage 3: all modules including QP parameters (§8.3)."""
    _set_grad(model, True)


def trainable_count(model: UnifiedMDCA) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
