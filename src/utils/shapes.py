"""Runtime shape assertions at module seams.

Usage:
    from src.utils.shapes import assert_shape
    assert_shape(x, (B, N, d), "TFT output e_i")

Set env var MDCA_DEBUG_SHAPES=1 to enable; noop by default to avoid overhead.
"""
import os
from typing import Sequence

import torch


_DEBUG = os.getenv("MDCA_DEBUG_SHAPES", "0") == "1"


def assert_shape(tensor: torch.Tensor, expected: Sequence[int | None], name: str = "") -> None:
    if not _DEBUG:
        return
    actual = tuple(tensor.shape)
    for i, (a, e) in enumerate(zip(actual, expected)):
        if e is not None and a != e:
            raise AssertionError(
                f"Shape mismatch at dim {i} of '{name}': expected {expected}, got {actual}"
            )
    if len(actual) != len(expected):
        raise AssertionError(
            f"Rank mismatch for '{name}': expected rank {len(expected)}, got {len(actual)}"
        )
