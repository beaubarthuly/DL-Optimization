"""Freeze / unfreeze module subsets for staged training.

Each stage has a different set of trainable parameters (§8):
  Stage 1: TFT encoder only
  Stage 2: Fusion, cross-asset, MMoE, SNGP — TFT and QP fully frozen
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
    """Stage 2: fusion, cross-asset, MMoE, SNGP only; TFT and QP fully frozen (§8.2).

    Spec: Trainable = Fusion, cross-asset, MMoE, SNGP (incl. constraint head).
          Frozen    = TFT (all layers), QP layer.
    The TFT has already learned temporal representations in Stage 1; unfreezing
    it here would defeat the purpose of staged training.
    """
    freeze_all(model)
    _set_grad(model.fusion, True)
    _set_grad(model.han, True)
    _set_grad(model.set_transformer, True)
    _set_grad(model.cross_asset_combine, True)
    _set_grad(model.mmoe, True)
    _set_grad(model.sngp, True)
    # TFT stays fully frozen — freeze_all already handles this
    # QP stays frozen (it has no learned params, but be explicit if qp is initialized)
    if model.qp is not None:
        _set_grad(model.qp, False)


def unfreeze_stage3(model: UnifiedMDCA) -> None:
    """Stage 3: all modules including QP parameters (§8.3)."""
    _set_grad(model, True)


def trainable_count(model: UnifiedMDCA) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
