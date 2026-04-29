#!/usr/bin/env python3
"""CoinMetrics Community API client for on-chain feature collection.

Resolution: DAILY for all metrics. Universe: 25 assets.

Coverage (empirically verified 2026-04-25, daily frequency):
  F1  Active addresses  (AdrActCnt)   — 18/25 assets, from 2020+
  F6  MVRV ratio        (CapMVRVCur)  — 18/25 assets, from 2020+
  F9  Velocity base     (SplyCur)     — 18/25 assets (velocity = F2/SplyCur)
  F3  Exchange inflow   (FlowInExUSD) — BTC + ETH only
  F4  Exchange outflow  (FlowOutExUSD)— BTC + ETH only
  F10 Supply on exch.   (SplyExNtv)   — BTC + ETH only (others reconstructed)

NOT available on community tier — sourced elsewhere:
  F2  Transaction volume USD  → BitInfoCharts (14 assets) + Dune (9 ERC-20s)
  F5  Network growth          → BitInfoCharts (14 assets); paywalled on CM
  F7  NVT ratio               → computed: CapMrktCurUSD / F2
  F8  Mean coin age           → DROPPED (UTXO-only concept)
  F11 TVL                     → DefiLlama (5 DeFi assets)
  F12 Dev activity            → GitHub API

No API key required. Rate limit: 10 req / 6 s (≈ 1.6 RPS).
Full 5-year backfill of available metrics completes in < 1 minute.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import warnings
warnings.filterwarnings("ignore")

log = logging.getLogger(__name__)

# ── Metric definitions ────────────────────────────────────────────────────────

# Maps feature number → (cm_metric_id, frequency)
# Only includes metrics confirmed available on the community tier.
AVAILABLE_METRICS: dict[int, tuple[str, str]] = {
    1:  ("AdrActCnt",    "1d"),
    3:  ("FlowInExUSD",  "1d"),
    4:  ("FlowOutExUSD", "1d"),
    6:  ("CapMVRVCur",   "1d"),
    9:  ("SplyCur",      "1d"),  # velocity = TxVol / SplyCur — needs F2 to be useful
}

# Assets where exchange flow metrics (F3/F4) are available
EXCHANGE_FLOW_ASSETS = {"btc", "eth"}

# Assets confirmed to have F1/F6/F9 (others will be skipped with a warning)
COVERED_ASSETS = {
    "btc", "eth", "ada", "dot", "doge", "uni", "aave", "mkr",
    "crv", "ldo", "link", "xrp", "ltc", "xlm", "bnb", "paxg", "xaut", "dai",
}


class RateLimiter:
    """Token-bucket rate limiter — 1.6 RPS community tier."""

    def __init__(self, rps: float = 1.6) -> None:
        self.min_interval = 1.0 / rps
        self._last = 0.0

    def wait(self) -> None:
        elapsed = time.time() - self._last
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last = time.time()


def _get_client():
    from coinmetrics.api_client import CoinMetricsClient
    return CoinMetricsClient()  # community endpoint, no key


def fetch_features(
    assets: list[str],
    features: list[int],
    start: str,
    end: str,
    out_dir: str | Path,
) -> dict[str, pd.DataFrame]:
    """Fetch available CoinMetrics features for a list of assets.

    Args:
        assets:   list of lowercase CM asset slugs (e.g. ["btc", "eth"])
        features: feature numbers to fetch (1–10); unavailable ones are skipped
        start:    ISO date string "YYYY-MM-DD"
        end:      ISO date string "YYYY-MM-DD"
        out_dir:  directory to write per-asset parquet files

    Returns:
        dict mapping asset slug → DataFrame (index=timestamp, cols=feature names)
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    client = _get_client()
    limiter = RateLimiter(rps=1.6)
    results: dict[str, pd.DataFrame] = {}

    for asset in assets:
        asset_frames: list[pd.DataFrame] = []

        for feat in features:
            if feat not in AVAILABLE_METRICS:
                log.warning("F%d not available on CM community tier — skipping for %s", feat, asset)
                continue

            metric_id, freq = AVAILABLE_METRICS[feat]

            # Exchange flow metrics only available for BTC and ETH
            if feat in (3, 4) and asset not in EXCHANGE_FLOW_ASSETS:
                log.warning("F%d (%s) not available for %s — zero-filling", feat, metric_id, asset)
                continue

            # F1/F6/F9 not available for 7 assets
            if feat in (1, 6, 9) and asset not in COVERED_ASSETS:
                log.warning("F%d (%s) not available for %s — zero-filling", feat, metric_id, asset)
                continue

            limiter.wait()
            try:
                df = client.get_asset_metrics(
                    assets=asset,
                    metrics=metric_id,
                    frequency=freq,
                    start_time=start,
                    end_time=end,
                ).to_dataframe()

                if df.empty:
                    log.warning("F%d (%s) returned empty for %s", feat, metric_id, asset)
                    continue

                df = df.set_index("time")[[metric_id]]
                df.columns = [f"f{feat}_{metric_id}"]
                asset_frames.append(df)
                log.info("  %s F%d (%s): %d rows, %s → %s",
                         asset, feat, metric_id, len(df),
                         df.index.min(), df.index.max())

            except Exception as e:
                log.error("Failed %s F%d (%s): %s", asset, feat, metric_id, e)

        if asset_frames:
            merged = pd.concat(asset_frames, axis=1).sort_index()
            out_path = out_dir / f"{asset}_onchain_cm.parquet"
            merged.to_parquet(out_path)
            log.info("Wrote %s (%d rows × %d cols)", out_path, len(merged), len(merged.columns))
            results[asset] = merged
        else:
            log.warning("No CM data for %s", asset)

    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    ASSETS = [
        "btc", "eth", "sol", "ada", "avax", "dot", "atom", "doge", "shib", "pepe",
        "uni", "aave", "mkr", "crv", "ldo", "link", "grt", "fil", "xrp", "ltc",
        "xlm", "bnb", "paxg", "xaut", "dai",
    ]

    results = fetch_features(
        assets=ASSETS,
        features=[1, 3, 4, 6, 9],
        start="2020-01-01",
        end="2024-12-31",
        out_dir="data/raw/coinmetrics",
    )

    print(f"\nDone. {len(results)} assets written.")
    for asset, df in results.items():
        print(f"  {asset}: {df.shape}")
