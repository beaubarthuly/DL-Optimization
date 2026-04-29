#!/usr/bin/env python3
"""Fetch raw market data for all assets in the universe.

Data sources (see docs/data_collection.pdf):
  OHLCV:     Binance REST API (GET /api/v3/klines) — no key required
             Kraken bulk CSV (XAUT only) — no key required
  On-chain:  Santiment API (SANTIMENT_API_KEY)
             Glassnode API (GLASSNODE_API_KEY)
             DefiLlama API — no key required
  Events:    CoinMarketCal API (COINMARKETCAL_API_KEY) + manual halvings
  Sentiment: Pushshift Reddit archive + CryptoBERT (offline, no key needed)

API keys are loaded from .env (copy .env.example → .env and fill in values).
This script writes raw CSVs/parquet to data/raw/<asset>/<modality>.
Run ONCE to collect historical data, then run_02_preprocess.py.
"""
from __future__ import annotations
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Load .env before anything else
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass  # python-dotenv not installed; keys must already be in environment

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

# ── API key validation ─────────────────────────────────────────────────────────
REQUIRED_KEYS = {
    "SANTIMENT_API_KEY":    "on-chain (Santiment)",
    "GLASSNODE_API_KEY":    "on-chain (Glassnode)",
    "COINMARKETCAL_API_KEY": "events (CoinMarketCal)",
}

missing = [k for k, _ in REQUIRED_KEYS.items() if not os.environ.get(k)]
if missing:
    print("\nERROR: Missing API keys. Add them to .env (see .env.example):")
    for k in missing:
        print(f"  {k}  — needed for {REQUIRED_KEYS[k]}")
    sys.exit(1)

SANTIMENT_KEY    = os.environ["SANTIMENT_API_KEY"]
GLASSNODE_KEY    = os.environ["GLASSNODE_API_KEY"]
COINMARKETCAL_KEY = os.environ["COINMARKETCAL_API_KEY"]

print("API keys loaded.\n")


# ── Fetch stubs ────────────────────────────────────────────────────────────────
# Implement each function using the library/endpoint documented in the comments.
# All functions write output to out_dir / <asset>.<ext>.

def fetch_ohlcv(asset: str, start: str, end: str, out_dir: Path) -> None:
    """Fetch hourly OHLCV from Binance (or Kraken CSV for XAUT).

    Binance: pip install python-binance
      client = Client()  # no key needed for public klines
      klines = client.get_historical_klines(f"{asset}USDT", Client.KLINE_INTERVAL_1HOUR, start, end)
      columns: timestamp, open, high, low, close, volume, close_time,
               quote_asset_volume, num_trades, taker_buy_base, taker_buy_quote, ignore
      VWAP = quote_asset_volume / volume  (eq 2 in §2.2)

    XAUT: download Kraken bulk CSV from https://support.kraken.com/articles/360047124832
      No API call needed — manual download or requests.get on the ZIP URL.

    Output: out_dir / f"{asset}.csv" with columns:
      timestamp, open, high, low, close, volume, vwap, trades
    """
    raise NotImplementedError(f"OHLCV fetch not implemented for {asset}. See docs/data_collection.pdf §2.")


def fetch_onchain(asset: str, start: str, end: str, out_dir: Path) -> None:
    """Fetch 12 on-chain features from Santiment + Glassnode + DefiLlama (§4).

    Santiment (features 1–4 hourly, 5–10, 12 daily): pip install sanpy
      import san
      san.ApiConfig.api_key = SANTIMENT_KEY
      df = san.get("daily_active_addresses", slug=<santiment_slug>, from_date=start, to_date=end, interval="1d")
      Slugs: bitcoin, ethereum, solana, cardano, ...

    Glassnode (features 1–4 hourly backup, feature 10 daily): pip install glassnode-sdk  (or use requests)
      GET https://api.glassnode.com/v1/metrics/addresses/active_count
        ?a=BTC&i=1h&s=<start_ts>&u=<end_ts>&api_key=GLASSNODE_KEY

    DefiLlama (feature 11: TVL, daily, free):
      GET https://api.llama.fi/protocol/{slug}  — no key needed
      pip install defillama2

    Features (Table 7):
      1  active_addresses    Santiment / Glassnode  hourly
      2  transaction_volume  Santiment / Glassnode  hourly
      3  exchange_inflow     Santiment / Glassnode  hourly
      4  exchange_outflow    Santiment / Glassnode  hourly
      5  network_growth      Santiment              daily  → forward-fill to hourly
      6  mvrv_ratio          Santiment / Glassnode  daily  → forward-fill
      7  nvt_ratio           Santiment              daily  → forward-fill
      8  mean_coin_age       Santiment              daily  → forward-fill
      9  velocity            Santiment              daily  → forward-fill
      10 supply_on_exchanges Santiment / Glassnode  daily  → forward-fill
      11 tvl                 DefiLlama              daily  → forward-fill (DeFi assets only)
      12 developer_activity  Santiment              daily  → forward-fill

    Output: out_dir / f"{asset}_onchain.parquet"  (N_hours rows × 12 feature cols)
    """
    raise NotImplementedError(f"On-chain fetch not implemented for {asset}. See docs/data_collection.pdf §4.")


def fetch_events(asset: str, start: str, end: str, out_dir: Path) -> None:
    """Fetch structured event records from CoinMarketCal + manual sources (§5).

    CoinMarketCal: pip install requests
      GET https://api.coinmarketcal.com/v1/events
        ?dateRangeStart=<start>&dateRangeEnd=<end>&coins=<coin_id>&x-api-key=COINMARKETCAL_KEY
      Returns: coin, date, category, title, description, confidence_score

    Supplementary sources (manual or scripted):
      - BTC halvings: May 2020, April 2024, ~2028 (hardcoded)
      - TokenUnlocks.app: vesting schedules for major projects
      - Manual: Ethereum Merge, Shapella, Dencun, FTX collapse (Nov 2022)

    Event type taxonomy (Table 13):
      1  Halving / supply reduction
      2  Token unlock / vesting release
      3  Protocol upgrade / hard fork
      4  Exchange listing
      5  Airdrop / token distribution
      6  Partnership announcement
      7  Regulatory action
      8  Security incident / hack
      9  Conference / summit
      10 Mainnet / testnet launch

    Output: data/raw/events.csv (shared across all assets) with columns:
      asset, date, event_type_id, event_title, source, confidence_score
    """
    raise NotImplementedError(f"Event fetch not implemented for {asset}. See docs/data_collection.pdf §5.")


def fetch_sentiment(asset: str, subreddit: str, start: str, end: str, out_dir: Path) -> None:
    """Produce hourly CryptoBERT embeddings from Pushshift Reddit archive (§3).

    NOTE: This is an OFFLINE pipeline — do NOT call at training time.
    The Pushshift archive is ~3.28 TB; download only the target subreddits via torrent.

    Steps:
      1. Download target subreddit .zst files from the Pushshift Academic Torrents archive.
         Torrent client: qBittorrent. Select only the subreddits listed in Table 5.
      2. Parse NDJSON: pip install zstandard
         with zstd.open(path, "rt") as f:
             for line in f: record = json.loads(line)  # fields: body, created_utc, subreddit
      3. Map comments to assets via subreddit name or keyword matching (for r/CryptoCurrency).
         Discard comments that cannot be unambiguously mapped.
      4. Floor timestamps to nearest hour → (asset, hour) bins.
      5. Run CryptoBERT on each comment body:
         from transformers import AutoTokenizer, AutoModel
         tokenizer = AutoTokenizer.from_pretrained("ElKulako/cryptobert")
         model = AutoModel.from_pretrained("ElKulako/cryptobert")
         # ~5,000 comments/sec on A100; batch on GPU
      6. Mean-pool all embeddings within each (asset, hour) bin → x_t^(2) ∈ R^768.
         Zero-fill bins with no comments.

    Output: out_dir / f"{asset}_sentiment.npy"  shape (N_hours, 768), indexed by timestamp.
    """
    raise NotImplementedError("Sentiment is an offline pipeline. See docs/data_collection.pdf §3.")


# ── Main loop ──────────────────────────────────────────────────────────────────
START = "2020-01-01"
END   = "2024-12-31"

raw_dir = ROOT / cfg.paths.data_raw
for asset in universe.assets:
    asset_dir = raw_dir / asset
    asset_dir.mkdir(parents=True, exist_ok=True)
    print(f"  [TODO] {asset} → {asset_dir}")
    # Uncomment as you implement each fetch function:
    # fetch_ohlcv(asset, START, END, asset_dir)
    # fetch_onchain(asset, START, END, asset_dir)
    # fetch_events(asset, START, END, asset_dir)
    # fetch_sentiment(asset, <subreddit>, START, END, asset_dir)

print("\nStubs printed. Implement fetch_* functions above and uncomment the calls.")
