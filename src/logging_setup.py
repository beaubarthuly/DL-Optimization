"""Structured logging setup — rich console + optional TensorBoard / W&B."""
import logging
import sys
from pathlib import Path

from rich.logging import RichHandler


def setup(log_dir: str | Path | None = None, level: int = logging.INFO) -> logging.Logger:
    handlers: list[logging.Handler] = [RichHandler(rich_tracebacks=True)]
    if log_dir is not None:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(Path(log_dir) / "run.log")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        handlers.append(fh)

    logging.basicConfig(level=level, handlers=handlers, format="%(message)s", datefmt="[%X]")
    return logging.getLogger("mdca")
