"""Config loading — merges Hydra/OmegaConf configs into a single typed object."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any

from omegaconf import DictConfig, OmegaConf


@dataclass
class ModelCfg:
    d: int = 128
    T: int = 168
    tau: int = 24
    M: int = 4
    dim_ohlcv: int = 7
    dim_sentiment: int = 768
    dim_onchain: int = 12
    dim_events: int = 32
    dim_future: int = 6
    dim_static: int = 16
    n_heads: int = 4
    dropout: float = 0.1
    K: int = 3
    d_regime: int = 8
    D_RF: int = 256
    r: int = 10
    S: int = 500


@dataclass
class TrainStageCfg:
    max_epochs: int = 50
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    optimizer: str = "adamw"


@dataclass
class TrainingCfg:
    stage1: TrainStageCfg = field(default_factory=TrainStageCfg)
    stage2: TrainStageCfg = field(default_factory=TrainStageCfg)
    stage3: TrainStageCfg = field(default_factory=TrainStageCfg)


@dataclass
class Cfg:
    """Single merged config object passed to every script."""
    seed: int = 42
    project_name: str = "mdca"
    run_name: str = "run"
    model: ModelCfg = field(default_factory=ModelCfg)
    training: TrainingCfg = field(default_factory=TrainingCfg)
    # Universe and compute are stored as raw dicts (structure varies)
    universe: dict[str, Any] = field(default_factory=dict)
    compute: dict[str, Any] = field(default_factory=dict)
    paths: dict[str, str] = field(default_factory=dict)


def load(cfg: DictConfig) -> Cfg:
    """Convert OmegaConf DictConfig to a structured Cfg dataclass."""
    return OmegaConf.to_object(cfg)  # type: ignore[return-value]


def n_assets(cfg: Cfg) -> int:
    """Derive N from the universe config (never hardcode N elsewhere)."""
    assets = cfg.universe.get("assets", [])
    if not assets:
        raise ValueError("Universe config has no 'assets' list. Set ++universe=<name>.")
    return len(assets)
