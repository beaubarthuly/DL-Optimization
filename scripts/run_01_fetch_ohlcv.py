#!/usr/bin/env python3
"""Fetch daily OHLCV for all universe assets.

Primary source : yfinance (free, no auth, covers 2020-2024 for 24/25 assets)
XAUT fallback  : Kraken REST API (yfinance has no XAUT data; Kraken verified working)

Output per asset: data/raw/{ASSET}/ohlcv.parquet
Schema: date (datetime64[ns, UTC]), open, high, low, close, volume, vwap
  vwap = (open + high + low + close) / 4  — daily typical-price approximation

Resumable: existing parquet files are skipped if they already cover start→end.

Usage
-----
  python scripts/run_01_fetch_ohlcv.py --universe prod
  python scripts/run_01_fetch_ohlcv.py --universe prod --asset BTC   # single asset
  python scripts/run_01_fetch_ohlcv.py --universe prod --dry-run
  python scripts/run_01_fetch_ohlcv.py --universe prod --start 2020-01-01 --end 2024-12-31
"""
from __future__ import annotations

import argparse
import sys
import time
import urllib.request
import json
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import OmegaConf

# ── Config ──────────────────────────────────────────────────────────────────────

SCHEMA = pa.schema([
    pa.field("date",   pa.timestamp("ns", tz="UTC")),
    pa.field("open",   pa.float64()),
    pa.field("high",   pa.float64()),
    pa.field("low",    pa.float64()),
    pa.field("close",  pa.float64()),
    pa.field("volume", pa.float64()),
    pa.field("vwap",   pa.float64()),
])

# yfinance ticker suffix — all assets except XAUT
YF_TICKER: dict[str, str] = {
    "BTC":  "BTC-USD",
    "ETH":  "ETH-USD",
    "SOL":  "SOL-USD",
    "ADA":  "ADA-USD",
    "AVAX": "AVAX-USD",
    "DOT":  "DOT-USD",
    "ATOM": "ATOM-USD",
    "DOGE": "DOGE-USD",
    "SHIB": "SHIB-USD",
    "PEPE": "PEPE24478-USD",   # CoinGecko id=pepe; yfinance PEPE-USD is a different coin
    "UNI":  "UNI-USD",
    "AAVE": "AAVE-USD",
    "MKR":  "MKR-USD",
    "CRV":  "CRV-USD",
    "LDO":  "LDO-USD",
    "LINK": "LINK-USD",
    "GRT":  "GRT-USD",
    "FIL":  "FIL-USD",
    "XRP":  "XRP-USD",
    "LTC":  "LTC-USD",
    "XLM":  "XLM-USD",
    "BNB":  "BNB-USD",
    "PAXG": "PAXG-USD",
    "XAUT": "XAUT-USD",   # starts 2020-02-07; Kraken only lists from Sep 2025
    "DAI":  "DAI-USD",
}

# Kraken pair names for any assets yfinance can't cover
KRAKEN_PAIR: dict[str, str] = {}  # currently empty — all 25 covered by yfinance

# Assets where CryptoCompare gives better history than yfinance
# (yfinance GRT-USD returns wrong/truncated data)
CRYPTOCOMPARE_SYMBOLS: set[str] = {"GRT", "UNI"}  # yfinance returns stale/wrong data for these
CRYPTOCOMPARE_URL = "https://min-api.cryptocompare.com/data/v2/histoday"

KRAKEN_OHLC_URL = "https://api.kraken.com/0/public/OHLC"
KRAKEN_INTERVAL = 1440  # daily candles


# ── yfinance fetch ──────────────────────────────────────────────────────────────

def _fetch_yfinance(asset: str, start: str, end: str) -> pd.DataFrame:
    """Download daily OHLCV via yfinance. Returns empty DataFrame on failure."""
    import warnings
    import yfinance as yf
    warnings.filterwarnings("ignore")

    ticker = YF_TICKER[asset]
    # end is exclusive in yfinance; add one day so END date is included
    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    df = yf.download(
        ticker,
        start=start,
        end=end_excl,
        interval="1d",
        progress=False,
        auto_adjust=True,
    )
    if df.empty:
        return pd.DataFrame()

    # yfinance sometimes returns MultiIndex columns when downloading a single ticker
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.rename(columns=str.lower)
    df.index = pd.DatetimeIndex(df.index).tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    df.index.name = "date"
    df = df[["open", "high", "low", "close", "volume"]].copy()
    df["vwap"] = (df["open"] + df["high"] + df["low"] + df["close"]) / 4.0
    df = df.astype(float)
    return df.reset_index()


# ── Kraken fetch ────────────────────────────────────────────────────────────────

def _fetch_kraken_ohlc_page(pair: str, since_ts: int) -> tuple[list[list], int]:
    """Single Kraken OHLC request. Returns (rows, last_ts)."""
    url = f"{KRAKEN_OHLC_URL}?pair={pair}&interval={KRAKEN_INTERVAL}&since={since_ts}"
    req = urllib.request.Request(url, headers={"User-Agent": "mdca-ohlcv/1.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        data = json.loads(r.read())
    if data.get("error"):
        raise RuntimeError(f"Kraken API error: {data['error']}")
    result = data["result"]
    last_ts: int = result["last"]
    rows = result.get(pair, [])
    return rows, last_ts


def _fetch_kraken(asset: str, start: str, end: str) -> pd.DataFrame:
    """Paginate Kraken OHLC to cover the full start→end range."""
    pair = KRAKEN_PAIR[asset]
    start_ts = int(datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp())
    end_ts   = int((datetime.fromisoformat(end).replace(tzinfo=timezone.utc).timestamp()) + 86400)

    all_rows: list[list] = []
    since = start_ts

    while since < end_ts:
        rows, last_ts = _fetch_kraken_ohlc_page(pair, since)
        if not rows:
            break
        all_rows.extend(rows)
        if last_ts <= since:
            break
        since = last_ts
        time.sleep(0.5)  # polite delay between pages

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows, columns=["ts", "open", "high", "low", "close", "vwap", "volume", "count"])
    df["date"] = pd.to_datetime(df["ts"].astype(int), unit="s", utc=True)
    df = df[(df["date"] >= pd.Timestamp(start, tz="UTC")) &
            (df["date"] <= pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1))]
    df = df[["date", "open", "high", "low", "close", "volume", "vwap"]].copy()
    df[["open", "high", "low", "close", "volume", "vwap"]] = \
        df[["open", "high", "low", "close", "volume", "vwap"]].astype(float)
    return df.reset_index(drop=True)


# ── CryptoCompare fetch ─────────────────────────────────────────────────────────

def _fetch_cryptocompare(asset: str, start: str, end: str) -> pd.DataFrame:
    """Fetch daily OHLCV from CryptoCompare free tier (no key required).

    Paginates backwards in 2000-day pages. Used for assets where yfinance
    returns wrong/truncated data (e.g. GRT-USD resolves to a different token).
    """
    end_ts = int(pd.Timestamp(end, tz="UTC").timestamp()) + 86400
    sym = asset  # CryptoCompare uses the canonical symbol (BTC, ETH, GRT, ...)

    all_rows: list[dict] = []
    to_ts = end_ts

    while True:
        url = (f"{CRYPTOCOMPARE_URL}?fsym={sym}&tsym=USD"
               f"&limit=2000&toTs={to_ts}&explainPath=false")
        req = urllib.request.Request(url, headers={"User-Agent": "mdca-ohlcv/1.0"})
        data = json.loads(urllib.request.urlopen(req, timeout=20).read())
        page = data.get("Data", {}).get("Data", [])
        page = [r for r in page if r.get("close", 0) > 0]
        if not page:
            break
        all_rows = page + all_rows  # prepend (page is chronological)
        earliest_ts = page[0]["time"]
        start_ts = int(pd.Timestamp(start, tz="UTC").timestamp())
        if earliest_ts <= start_ts:
            break
        to_ts = earliest_ts - 1
        time.sleep(0.3)

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    df["date"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.rename(columns={"volumeto": "volume"})
    df["vwap"] = (df["open"] + df["high"] + df["low"] + df["close"]) / 4.0
    df = df[["date", "open", "high", "low", "close", "volume", "vwap"]].copy()
    df = df[(df["date"] >= pd.Timestamp(start, tz="UTC")) &
            (df["date"] <= pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1))]
    df = df.astype({"open": float, "high": float, "low": float,
                    "close": float, "volume": float, "vwap": float})
    return df.reset_index(drop=True)


# ── I/O helpers ─────────────────────────────────────────────────────────────────

def _out_path(asset: str) -> Path:
    return ROOT / "data" / "raw" / asset / "ohlcv.parquet"


def _already_complete(asset: str, start: str, end: str) -> bool:
    """Return True if the output file exists and spans the full requested range."""
    p = _out_path(asset)
    if not p.exists():
        return False
    meta = pq.read_metadata(p)
    if meta.num_rows == 0:
        return False
    df = pq.read_table(p, columns=["date"]).to_pandas()
    earliest = df["date"].min()
    latest   = df["date"].max()
    # Accept if we have data within 60 days of start (some assets launched after 2020-01-01)
    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts   = pd.Timestamp(end,   tz="UTC")
    return (earliest <= start_ts + pd.Timedelta(days=60)) and (latest >= end_ts - pd.Timedelta(days=7))


def _write(asset: str, df: pd.DataFrame) -> Path:
    p = _out_path(asset)
    p.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df.set_index("date"), schema=SCHEMA, preserve_index=True)
    pq.write_table(table, p, compression="snappy")
    return p


# ── Validation ──────────────────────────────────────────────────────────────────

def _validate(asset: str, df: pd.DataFrame, start: str) -> list[str]:
    warnings: list[str] = []
    if df.empty:
        warnings.append(f"{asset}: empty DataFrame")
        return warnings
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        n = (df[["open", "high", "low", "close"]] <= 0).any(axis=1).sum()
        warnings.append(f"{asset}: {n} rows with non-positive price")
    null_frac = df[["open", "close"]].isnull().mean().mean()
    if null_frac > 0.05:
        warnings.append(f"{asset}: {null_frac:.1%} null close prices")
    # Launch-date assets (SOL, PEPE, LDO, etc.) will be zero-filled before their launch
    launch_cutoff = pd.Timestamp(start, tz="UTC") + pd.Timedelta(days=365)
    if df["date"].min() > launch_cutoff:
        warnings.append(
            f"{asset}: earliest data {df['date'].min().date()} — "
            f"asset launched after {start}; pre-launch rows will be zero-filled in preprocessing"
        )
    return warnings


# ── Main ─────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--universe", default="prod")
    parser.add_argument("--start",    default="2020-01-01")
    parser.add_argument("--end",      default=date.today().isoformat())
    parser.add_argument("--asset",    help="Fetch only this asset (e.g. BTC)")
    parser.add_argument("--force",    action="store_true", help="Re-fetch even if output exists")
    parser.add_argument("--dry-run",  action="store_true")
    args = parser.parse_args()

    cfg = OmegaConf.merge(
        OmegaConf.load(ROOT / "configs" / "default.yaml"),
        OmegaConf.load(ROOT / "configs" / f"universe/{args.universe}.yaml"),
    )
    universe_cfg = OmegaConf.to_container(cfg, resolve=True)
    # universe key may be nested or flat depending on merge
    assets_cfg = universe_cfg.get("universe", universe_cfg)
    assets: list[str] = assets_cfg["assets"]
    data_sources: dict = assets_cfg.get("data_sources", {})

    if args.asset:
        if args.asset not in assets:
            print(f"ERROR: {args.asset} not in universe {args.universe}")
            sys.exit(1)
        assets = [args.asset]

    print(f"OHLCV fetch: {args.universe} universe ({len(assets)} assets)")
    print(f"Date range : {args.start} → {args.end}")
    print(f"Output dir : data/raw/{{ASSET}}/ohlcv.parquet")
    print()

    results: dict[str, str] = {}
    all_warnings: list[str] = []

    for asset in assets:
        out = _out_path(asset)

        if not args.force and _already_complete(asset, args.start, args.end):
            rows = pq.read_metadata(out).num_rows
            print(f"  {asset:<6} SKIP   {rows} rows already written → {out.relative_to(ROOT)}")
            results[asset] = "skipped"
            continue

        # Choose source
        src_override = data_sources.get(asset, {})
        use_kraken = (
            src_override.get("ohlcv") == "kraken"
            or (asset in KRAKEN_PAIR and asset not in YF_TICKER)
        )
        use_cryptocompare = asset in CRYPTOCOMPARE_SYMBOLS

        if args.dry_run:
            if use_kraken:
                source = "kraken"
            elif use_cryptocompare:
                source = "cryptocompare"
            else:
                source = "yfinance"
            print(f"  {asset:<6} DRY-RUN  would fetch via {source} → {out.relative_to(ROOT)}")
            continue

        try:
            if use_kraken:
                df = _fetch_kraken(asset, args.start, args.end)
                source = "kraken"
            elif use_cryptocompare:
                df = _fetch_cryptocompare(asset, args.start, args.end)
                source = "cryptocompare"
            else:
                df = _fetch_yfinance(asset, args.start, args.end)
                source = "yfinance"

            if df.empty:
                print(f"  {asset:<6} WARN   no data returned from {source}")
                results[asset] = "empty"
                all_warnings.append(f"{asset}: no data from {source}")
                continue

            warns = _validate(asset, df, args.start)
            all_warnings.extend(warns)

            p = _write(asset, df)
            print(f"  {asset:<6} OK     {len(df):>5} rows  ({source}) → {p.relative_to(ROOT)}")
            results[asset] = "ok"

        except Exception as exc:
            print(f"  {asset:<6} ERROR  {exc}")
            results[asset] = f"error: {exc}"
            all_warnings.append(f"{asset}: {exc}")

        time.sleep(0.3)  # polite delay between yfinance calls

    # ── Summary ──────────────────────────────────────────────────────────────────
    if not args.dry_run:
        ok      = sum(1 for v in results.values() if v == "ok")
        skipped = sum(1 for v in results.values() if v == "skipped")
        failed  = sum(1 for v in results.values() if v not in ("ok", "skipped"))
        print()
        print(f"Done: {ok} fetched, {skipped} skipped, {failed} failed out of {len(assets)}")

        if all_warnings:
            print("\nWarnings:")
            for w in all_warnings:
                print(f"  ⚠  {w}")

        if failed:
            print(f"\nFailed assets: {[a for a, v in results.items() if v not in ('ok','skipped')]}")
            sys.exit(1)


if __name__ == "__main__":
    main()
