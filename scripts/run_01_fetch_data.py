#!/usr/bin/env python3
"""Fetch raw market data for all assets in the universe.

Data sources (see docs/data_collection.pdf):
  OHLCV:     Binance REST API (GET /api/v3/klines)
             Kraken bulk CSV (XAUT only)
  Sentiment: Pushshift Reddit archive + CryptoBERT embeddings (offline)
  On-chain:  Santiment API, Glassnode API, DefiLlama API
  Events:    CoinMarketCal API + manual halvings/unlock schedule

This script writes raw CSVs/parquet to data/raw/<asset>/<modality>.
Run ONCE to collect historical data, then run_02_preprocess.py.

STUB: actual API calls require keys. Fill in fetch_ohlcv(), fetch_sentiment(),
fetch_onchain(), fetch_events() with your API credentials.
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from omegaconf import OmegaConf

# ── Load config ───────────────────────────────────────────────────────────────
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--universe", default="tiny_synthetic")
parser.add_argument("overrides", nargs="*")
args = parser.parse_args()

cfg = OmegaConf.merge(
    OmegaConf.load(ROOT / "configs" / "default.yaml"),
    OmegaConf.load(ROOT / "configs" / f"universe/{args.universe}.yaml"),
)

from src.data.universe import from_config
universe = from_config(OmegaConf.to_container(cfg.get("universe", cfg), resolve=True))  # type: ignore

print(f"Universe: {universe.N} assets — {universe.assets}")
print("Fetching data...")


def fetch_ohlcv(asset: str, start: str, end: str, out_dir: Path) -> None:
    """Stub: implement Binance GET /api/v3/klines + Kraken CSV fallback."""
    raise NotImplementedError(f"OHLCV fetch not implemented for {asset}. See docs/data_collection.pdf §2.")


def fetch_sentiment(asset: str, subreddit: str, start: str, end: str, out_dir: Path) -> None:
    """Stub: implement Pushshift + CryptoBERT batched embedding."""
    raise NotImplementedError(f"Sentiment fetch not implemented. See docs/data_collection.pdf §3.")


def fetch_onchain(asset: str, start: str, end: str, out_dir: Path) -> None:
    """Stub: implement Santiment / Glassnode / DefiLlama API calls."""
    raise NotImplementedError(f"On-chain fetch not implemented. See docs/data_collection.pdf §4.")


def fetch_events(asset: str, start: str, end: str, out_dir: Path) -> None:
    """Stub: implement CoinMarketCal API + halving/unlock encoding."""
    raise NotImplementedError(f"Event fetch not implemented. See docs/data_collection.pdf §5.")


raw_dir = ROOT / cfg.paths.data_raw
for asset in universe.assets:
    asset_dir = raw_dir / asset
    asset_dir.mkdir(parents=True, exist_ok=True)
    print(f"  [STUB] Would fetch {asset} → {asset_dir}")

print("\nData fetch stubs printed. Implement fetch_* functions and re-run.")
