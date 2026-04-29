#!/usr/bin/env python3
"""BitInfoCharts scraper for F2 (transaction volume USD) and F5 (network growth).

BitInfoCharts serves chart data as JSON from internal endpoints discovered by
inspecting network requests — not OCR of images.

Resolution: DAILY (BitInfoCharts is daily-native). Universe: 25 assets.

URL pattern:
  https://bitinfocharts.com/comparison/<metric>-<coin>.html
  → page embeds JSON as: [new Date("YYYY/MM/DD"), value]
  Parser regex: \[new Date\("(\d{4}/\d{2}/\d{2})"\),([\d.]+|null)\]
  (verified 2026-04-25 — old Date.UTC format no longer used)

Metrics available:
  transactions     → F2 proxy (tx count, not USD; convert using daily price)
  sentbyaddress    → F2 alt (sent USD value) — preferred for F2
  activeaddresses  → F1 patch for uncovered assets
  newaddresses     → F5 (network growth)

Coverage: BTC, ETH, LTC, XRP, DOGE, ADA, XLM, BNB + others
NOT covered: SHIB, PEPE, GRT, FIL, ATOM (use mask for these)
"""
from __future__ import annotations

import re
import time
import logging
import json
from pathlib import Path
from datetime import date

import requests
import pandas as pd

log = logging.getLogger(__name__)

BASE_URL = "https://bitinfocharts.com/comparison/{metric}-{coin}.html"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://bitinfocharts.com/",
}

# BitInfoCharts coin slugs — lowercase, matches their URL scheme
BIC_SLUGS: dict[str, str] = {
    "btc":  "bitcoin",
    "eth":  "ethereum",
    "ltc":  "litecoin",
    "xrp":  "ripple",
    "doge": "dogecoin",
    "ada":  "cardano",
    "xlm":  "stellar",
    "bnb":  "bnb",
    "dot":  "polkadot",
    "sol":  "solana",
    "avax": "avalanche",
    "link": "chainlink",
    "fil":  "filecoin",
    "atom": "cosmos",
}

# Assets NOT on BIC (empty Dygraph data or multi-series chart) — zero-filled + masked
# Verified 2026-04-26: sol/ada/avax/dot/atom/link/fil/bnb return empty [] charts
# xlm page is a multi-series BTC+ETH+XLM chart; extracting the XLM column
# requires label-aware parsing — not implemented, treat as unsupported
BIC_UNSUPPORTED = {"shib", "pepe", "uni", "aave", "mkr", "crv", "ldo", "grt",
                   "paxg", "xaut", "dai",
                   "sol", "ada", "avax", "dot", "atom", "link", "fil", "bnb",
                   "xlm"}

# BIC metric slugs
METRIC_SLUGS = {
    "f2": "sentbyaddress",   # sent USD value — closest to TxTfrValAdjUSD
    "f5": "newaddresses",    # new addresses per day
    "f1": "activeaddresses", # patch for assets not on CM community tier
}


def _extract_dygraph_data(html: str) -> list[tuple[str, float]]:
    """Parse [new Date("YYYY/MM/DD"), val, ...] from page JS.

    BIC uses several array widths depending on chart type:
      2-element: [date, val]            — BTC, ETH, LTC, XRP
      3-element: [date, val, null]      — DOGE and others (comparison slot)
    We always take the second element (index 1) which is the primary coin's value.
    Multi-series charts (3+ non-null values per row) are not supported here.
    """
    # Matches 2-element AND 3-element (trailing null) formats — value is always idx 1
    pattern = re.compile(r'\[new Date\("(\d{4}/\d{2}/\d{2})"\),([\d.]+|null)(?:,null)*\]')
    matches = pattern.findall(html)
    if matches:
        return [(dt.replace("/", "-"), float(v)) for dt, v in matches if v != "null"]

    # Legacy fallback: ["YYYY/MM/DD", val]  (pre-2024 format)
    pattern_str = re.compile(r'\["(\d{4}/\d{2}/\d{2})",([\d.]+|null)\]')
    matches2 = pattern_str.findall(html)
    if matches2:
        return [
            (dt.replace("/", "-"), float(v))
            for dt, v in matches2
            if v != "null"
        ]

    return []


def fetch_bic_series(
    asset: str,
    metric: str,
    start: str = "2020-01-01",
    end: str = "2024-12-31",
    sleep: float = 2.0,
) -> pd.Series | None:
    """Fetch a single (asset, metric) time series from BitInfoCharts.

    Args:
        asset:  lowercase ticker (e.g. "btc")
        metric: one of "f1", "f2", "f5"
        start:  ISO date string
        end:    ISO date string
        sleep:  seconds to wait between requests (be polite)

    Returns:
        pd.Series indexed by date string, or None if unsupported/failed.
    """
    if asset in BIC_UNSUPPORTED:
        log.debug("%s not on BitInfoCharts — skipping", asset)
        return None

    slug = BIC_SLUGS.get(asset)
    if slug is None:
        log.warning("No BIC slug for %s — skipping", asset)
        return None

    metric_slug = METRIC_SLUGS[metric]
    url = BASE_URL.format(metric=metric_slug, coin=slug)

    log.info("Fetching %s %s from %s", asset, metric, url)
    time.sleep(sleep)

    try:
        resp = requests.get(url, headers=HEADERS, timeout=30)
        resp.raise_for_status()
    except requests.RequestException as e:
        log.error("Request failed %s %s: %s", asset, metric, e)
        return None

    rows = _extract_dygraph_data(resp.text)
    if not rows:
        log.warning("No data parsed for %s %s — page structure may have changed", asset, metric)
        return None

    s = pd.Series(dict(rows), name=f"{asset}_{metric}")
    s.index = pd.to_datetime(s.index)
    s = s.sort_index()
    s = s[start:end]

    if len(s) == 0:
        log.warning("  %s %s: 0 rows after date filter — no data in range", asset, metric)
        return None

    log.info("  %s %s: %d rows, %s → %s", asset, metric, len(s), s.index[0].date(), s.index[-1].date())
    return s


def fetch_all(
    assets: list[str],
    metrics: list[str],
    start: str = "2020-01-01",
    end: str = "2024-12-31",
    out_dir: str | Path = "data/raw/bitinfocharts",
    sleep: float = 2.5,
) -> dict[str, dict[str, pd.Series]]:
    """Fetch all (asset, metric) combinations and write per-asset parquet files.

    Returns:
        Nested dict: results[asset][metric] = pd.Series
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, pd.Series]] = {}

    for asset in assets:
        asset_data: dict[str, pd.Series] = {}
        for metric in metrics:
            s = fetch_bic_series(asset, metric, start=start, end=end, sleep=sleep)
            if s is not None and len(s) > 0:
                asset_data[metric] = s

        if asset_data:
            df = pd.DataFrame(asset_data)
            df.index.name = "date"
            out_path = out_dir / f"{asset}_bic.parquet"
            df.to_parquet(out_path)
            log.info("Wrote %s: %s", out_path, df.shape)

        results[asset] = asset_data

    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    # Assets where BIC fills gaps (exclude EVM tokens handled by Dune, and PAXG/XAUT/DAI)
    BIC_ASSETS = [
        "btc", "eth", "sol", "ada", "avax", "dot", "atom",
        "doge", "fil", "xrp", "ltc", "xlm", "bnb", "link",
    ]

    results = fetch_all(
        assets=BIC_ASSETS,
        metrics=["f2", "f5"],   # tx volume USD, network growth
        start="2020-01-01",
        end="2024-12-31",
        out_dir="data/raw/bitinfocharts",
        sleep=2.5,              # polite scraping — don't reduce below 2s
    )

    covered = {a: list(m.keys()) for a, m in results.items() if m}
    missing = [a for a in BIC_ASSETS if not results.get(a)]
    print(f"\nCovered: {covered}")
    print(f"Missing (will be zero-filled): {missing}")
