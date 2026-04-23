"""Checkpoint save/load with config fingerprinting."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

import torch


def cfg_fingerprint(cfg_dict: dict) -> str:
    serialized = json.dumps(cfg_dict, sort_keys=True, default=str)
    return hashlib.md5(serialized.encode()).hexdigest()[:8]


def save(state: dict, path: Path | str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load(path: Path | str, map_location: str = "cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=False)
