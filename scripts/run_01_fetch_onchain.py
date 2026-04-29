#!/usr/bin/env python3
"""Fetch all on-chain features (F1–F12, excl. F7/F9 which are computed).

Sources
-------
  CoinMetrics Community  → F1 (AdrActCnt), F3/F4 (flows BTC/ETH), F6 (MVRV),
                           SplyCur (velocity denominator), SplyExNtv (F10 BTC/ETH)
  BitInfoCharts scrape   → F2 (sentbyaddress), F5 (newaddresses)  [14 assets]
  DefiLlama              → F11 TVL  [UNI, AAVE, MKR, CRV, LDO, DAI]
  GitHub API             → F12 daily commit count  [17 assets]
  Dune Analytics API     → F3/F4 ERC-20 exchange flows  [10 ERC-20 tokens]

Output directories
------------------
  data/raw/coinmetrics/{asset}_onchain_cm.parquet
  data/raw/bitinfocharts/{asset}_bic.parquet
  data/raw/defillama/{asset}_tvl.parquet
  data/raw/github/{asset}_commits.parquet
  data/raw/dune/erc20_exchange_flows.parquet

Usage
-----
  python scripts/run_01_fetch_onchain.py --universe prod
  python scripts/run_01_fetch_onchain.py --source coinmetrics
  python scripts/run_01_fetch_onchain.py --source github --start 2020-01-01
  python scripts/run_01_fetch_onchain.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import urllib.request
import urllib.parse
from datetime import date, datetime, timezone, timedelta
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

log = logging.getLogger(__name__)

# ── Universe defaults ─────────────────────────────────────────────────────────

ALL_ASSETS = [
    "btc","eth","sol","ada","avax","dot","atom","uni","aave","mkr","crv","ldo",
    "doge","shib","pepe","link","grt","fil","xrp","ltc","xlm","bnb","paxg","xaut","dai",
]


def _load_assets(universe: str) -> list[str]:
    cfg = OmegaConf.merge(
        OmegaConf.load(ROOT / "configs" / "default.yaml"),
        OmegaConf.load(ROOT / "configs" / f"universe/{universe}.yaml"),
    )
    raw = OmegaConf.to_container(cfg, resolve=True)
    assets_cfg = raw.get("universe", raw)
    return [a.lower() for a in assets_cfg["assets"]]


# ═══════════════════════════════════════════════════════════════════════════════
# 1. CoinMetrics Community
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_coinmetrics(assets: list[str], start: str, end: str, force: bool) -> None:
    """F1, F3, F4, F6, SplyCur (F9 base), SplyExNtv (F10 BTC/ETH)."""
    from scripts.coinmetrics_client import fetch_features

    out_dir = ROOT / "data" / "raw" / "coinmetrics"

    if not force:
        already = {p.stem.replace("_onchain_cm", "") for p in out_dir.glob("*_onchain_cm.parquet")}
        pending = [a for a in assets if a not in already]
    else:
        pending = assets

    if not pending:
        log.info("CoinMetrics: all assets already present, skipping (use --force to re-fetch)")
        return

    log.info("CoinMetrics: fetching %d assets → %s", len(pending), out_dir)
    fetch_features(
        assets=pending,
        features=[1, 3, 4, 6, 9],   # SplyCur stored as f9_SplyCur
        start=start,
        end=end,
        out_dir=str(out_dir),
    )

    # F10 (SplyExNtv) for BTC and ETH only — separate pass
    btc_eth = [a for a in ["btc", "eth"] if a in pending or force]
    if btc_eth:
        from coinmetrics.api_client import CoinMetricsClient
        client = CoinMetricsClient()
        for asset in btc_eth:
            try:
                df = client.get_asset_metrics(
                    assets=asset, metrics="SplyExNtv", frequency="1d",
                    start_time=start, end_time=end,
                ).to_dataframe()
                if df.empty:
                    continue
                df = df.set_index("time")[["SplyExNtv"]].rename(columns={"SplyExNtv": "f10_SplyExNtv"})
                out = out_dir / f"{asset}_onchain_cm.parquet"
                if out.exists():
                    existing = pd.read_parquet(out)
                    df = existing.join(df, how="outer")
                df.to_parquet(out)
                log.info("  %s F10 (SplyExNtv): %d rows", asset, len(df))
                time.sleep(0.7)
            except Exception as exc:
                log.warning("  %s F10 failed: %s", asset, exc)


# ═══════════════════════════════════════════════════════════════════════════════
# 2. BitInfoCharts
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_bitinfocharts(assets: list[str], start: str, end: str, force: bool) -> None:
    """F2 (tx volume USD), F5 (network growth) for 14 L1/payment assets."""
    from scripts.bitinfocharts_scraper import fetch_all, BIC_UNSUPPORTED

    out_dir = ROOT / "data" / "raw" / "bitinfocharts"

    # Skip EVM tokens and unsupported assets
    bic_assets = [a for a in assets if a not in BIC_UNSUPPORTED]

    if not force:
        already = {p.stem.replace("_bic", "") for p in out_dir.glob("*_bic.parquet")}
        bic_assets = [a for a in bic_assets if a not in already]

    if not bic_assets:
        log.info("BitInfoCharts: all assets already present, skipping")
        return

    log.info("BitInfoCharts: fetching %d assets (F2+F5) ~%.0fs ...",
             len(bic_assets), len(bic_assets) * 2 * 2.5)
    fetch_all(
        assets=bic_assets,
        metrics=["f2", "f5"],
        start=start,
        end=end,
        out_dir=str(out_dir),
        sleep=2.5,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 3. DefiLlama — F11 TVL
# ═══════════════════════════════════════════════════════════════════════════════

DEFILLAMA_SLUGS: dict[str, str] = {
    "uni":  "uniswap",
    "aave": "aave-v3",
    "mkr":  "makerdao",
    "crv":  "curve-finance",
    "ldo":  "lido",
    "dai":  "makerdao",   # DAI TVL = MakerDAO total locked
}


def fetch_defillama(assets: list[str], start: str, end: str, force: bool) -> None:
    """F11 TVL from DefiLlama (free, no key required)."""
    out_dir = ROOT / "data" / "raw" / "defillama"
    out_dir.mkdir(parents=True, exist_ok=True)

    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts   = pd.Timestamp(end,   tz="UTC")

    for asset in assets:
        slug = DEFILLAMA_SLUGS.get(asset)
        if not slug:
            continue

        out = out_dir / f"{asset}_tvl.parquet"
        if out.exists() and not force:
            log.info("  DefiLlama %s: already exists, skipping", asset)
            continue

        try:
            url = f"https://api.llama.fi/protocol/{slug}"
            req = urllib.request.Request(url, headers={"User-Agent": "mdca/1.0"})
            data = json.loads(urllib.request.urlopen(req, timeout=20).read())

            rows = data.get("tvl", [])
            if not rows:
                log.warning("  DefiLlama %s (%s): no TVL rows returned", asset, slug)
                continue

            df = pd.DataFrame(rows)
            df["date"] = pd.to_datetime(df["date"], unit="s", utc=True)
            df = df.rename(columns={"totalLiquidityUSD": "tvl", "date": "date"})
            if "tvl" not in df.columns and "totalLiquidityUSD" in df.columns:
                df = df.rename(columns={"totalLiquidityUSD": "tvl"})
            # column name varies — use whichever numeric column exists
            val_col = next((c for c in df.columns if c != "date"), None)
            df = df[["date", val_col]].rename(columns={val_col: "tvl_usd"})
            df = df[(df["date"] >= start_ts) & (df["date"] <= end_ts)].reset_index(drop=True)

            df.to_parquet(out)
            log.info("  DefiLlama %s (%s): %d rows → %s", asset, slug, len(df), out.name)
            time.sleep(0.5)

        except Exception as exc:
            log.error("  DefiLlama %s failed: %s", asset, exc)


# ═══════════════════════════════════════════════════════════════════════════════
# 4. GitHub API — F12 daily commit counts
# ═══════════════════════════════════════════════════════════════════════════════

# Primary protocol repos; chosen for consistent, high-signal commit history
GITHUB_REPOS: dict[str, str] = {
    "btc":  "bitcoin/bitcoin",
    "eth":  "ethereum/go-ethereum",
    "sol":  "solana-labs/solana",
    "ada":  "IntersectMBO/cardano-node",
    "avax": "ava-labs/avalanchego",
    "dot":  "paritytech/polkadot-sdk",
    "atom": "cosmos/cosmos-sdk",
    "uni":  "Uniswap/v3-core",
    "aave": "aave/aave-v3-core",
    "mkr":  "makerdao/dss",
    "crv":  "curvefi/curve-contract",
    "ldo":  "lidofinance/core",
    "link": "smartcontractkit/chainlink",
    "grt":  "graphprotocol/graph-node",
    "fil":  "filecoin-project/lotus",
    "bnb":  "bnb-chain/bsc",
    "dai":  "makerdao/dss",   # DAI = MakerDAO (same repo as MKR)
}

GITHUB_API = "https://api.github.com"


def _gh_request(path: str, token: str, params: dict | None = None) -> dict | list:
    url = f"{GITHUB_API}{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"token {token}",
            "Accept": "application/vnd.github.v3+json",
            "User-Agent": "mdca-onchain/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        remaining = int(r.headers.get("X-RateLimit-Remaining", 5000))
        reset_ts  = int(r.headers.get("X-RateLimit-Reset", 0))
        if remaining < 50:
            wait = max(0, reset_ts - time.time()) + 5
            log.warning("GitHub rate limit low (%d left) — sleeping %.0fs", remaining, wait)
            time.sleep(wait)
        return json.loads(r.read())


def _fetch_github_asset(
    asset: str,
    repo: str,
    start: str,
    end: str,
    token: str,
) -> pd.DataFrame:
    """Return a DataFrame with columns [date, commits] aggregated daily."""
    owner, repo_name = repo.split("/")
    start_dt = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
    end_dt   = datetime.fromisoformat(end).replace(tzinfo=timezone.utc) + timedelta(days=1)

    daily: dict[str, int] = {}

    # Iterate month by month to keep requests manageable
    cur = date(start_dt.year, start_dt.month, 1)
    end_date = date(end_dt.year, end_dt.month, 1)

    while cur <= end_date:
        month_start = datetime(cur.year, cur.month, 1, tzinfo=timezone.utc)
        if cur.month == 12:
            month_end = datetime(cur.year + 1, 1, 1, tzinfo=timezone.utc)
        else:
            month_end = datetime(cur.year, cur.month + 1, 1, tzinfo=timezone.utc)

        page = 1
        while True:
            try:
                commits = _gh_request(
                    f"/repos/{owner}/{repo_name}/commits",
                    token,
                    params={
                        "since": month_start.isoformat(),
                        "until": month_end.isoformat(),
                        "per_page": 100,
                        "page": page,
                    },
                )
            except Exception as exc:
                log.warning("  GH %s %d-%02d p%d failed: %s", asset, cur.year, cur.month, page, exc)
                break

            if not commits:
                break

            for c in commits:
                dt_str = (c.get("commit", {})
                           .get("author", {})
                           .get("date", ""))
                if dt_str:
                    day = dt_str[:10]  # YYYY-MM-DD
                    daily[day] = daily.get(day, 0) + 1

            if len(commits) < 100:
                break
            page += 1
            time.sleep(0.1)

        # Move to next month
        if cur.month == 12:
            cur = date(cur.year + 1, 1, 1)
        else:
            cur = date(cur.year, cur.month + 1, 1)

    if not daily:
        return pd.DataFrame(columns=["date", "commits"])

    df = pd.DataFrame(list(daily.items()), columns=["date", "commits"])
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.sort_values("date").reset_index(drop=True)
    return df


def fetch_github(assets: list[str], start: str, end: str, force: bool) -> None:
    """F12 daily commit counts via GitHub REST API (requires GITHUB_TOKEN)."""
    token = os.environ.get("GITHUB_TOKEN", "")
    if not token:
        log.error("GITHUB_TOKEN not set in .env — skipping GitHub F12")
        return

    out_dir = ROOT / "data" / "raw" / "github"
    out_dir.mkdir(parents=True, exist_ok=True)

    for asset in assets:
        repo = GITHUB_REPOS.get(asset)
        if not repo:
            continue

        out = out_dir / f"{asset}_commits.parquet"
        if out.exists() and not force:
            log.info("  GitHub %s: already exists, skipping", asset)
            continue

        log.info("  GitHub %s (%s) ...", asset, repo)
        try:
            df = _fetch_github_asset(asset, repo, start, end, token)
            if df.empty:
                log.warning("  GitHub %s: no commits returned", asset)
                continue
            df.to_parquet(out)
            log.info("  GitHub %s: %d day-rows (%.0f total commits) → %s",
                     asset, len(df), df["commits"].sum(), out.name)
        except Exception as exc:
            log.error("  GitHub %s failed: %s", asset, exc)


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Dune Analytics — F3/F4 ERC-20 exchange flows
# ═══════════════════════════════════════════════════════════════════════════════

DUNE_API = "https://api.dune.com/api/v1"
DUNE_SQL_PATH = ROOT / "scripts" / "dune_exchange_flows.sql"


def _dune_request(method: str, path: str, api_key: str, body: dict | None = None) -> dict:
    url = f"{DUNE_API}{path}"
    data = json.dumps(body).encode() if body else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={
            "X-DUNE-API-KEY": api_key,
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def _update_sql_dates(sql: str, end: str) -> str:
    """Replace hardcoded 2025-01-01 end date with the requested end date."""
    next_day = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return sql.replace("'2025-01-01'", f"'{next_day}'")


def fetch_dune(start: str, end: str, force: bool) -> None:
    """F3/F4 ERC-20 exchange flows via Dune Analytics API or manual CSV export.

    Free path (no paid plan needed):
      1. Go to dune.com/queries/new
      2. Paste scripts/dune_exchange_flows.sql (update end date if needed)
      3. Run → Download results → save as data/raw/dune/erc20_exchange_flows.csv
      4. Re-run: python scripts/run_01_fetch_onchain.py --source dune
         The CSV will be converted to parquet automatically.
    """
    out = ROOT / "data" / "raw" / "dune" / "erc20_exchange_flows.parquet"
    if out.exists() and not force:
        log.info("Dune: output already exists, skipping (use --force to re-run)")
        return

    out.parent.mkdir(parents=True, exist_ok=True)

    # Free path: check for manually exported CSV first
    csv_path = out.parent / "erc20_exchange_flows.csv"
    if csv_path.exists():
        log.info("Dune: found manual CSV export at %s — converting to parquet", csv_path)
        df = pd.read_csv(csv_path)
        # Normalise column names to lowercase
        df.columns = [c.lower() for c in df.columns]
        df.to_parquet(out)
        log.info("Dune: %d rows → %s", len(df), out)
        return

    api_key = os.environ.get("DUNE_API_KEY", "")
    if not api_key:
        log.warning(
            "Dune: DUNE_API_KEY not set and no manual CSV found.\n"
            "  Free option: go to dune.com, run scripts/dune_exchange_flows.sql,\n"
            "  export as CSV → data/raw/dune/erc20_exchange_flows.csv, then re-run."
        )
        return

    sql = DUNE_SQL_PATH.read_text()
    sql = _update_sql_dates(sql, end)

    log.info("Dune: creating query ...")
    try:
        create_resp = _dune_request("POST", "/query", api_key, body={
            "name": "mdca_erc20_exchange_flows",
            "query_sql": sql,
            "is_private": True,
        })
    except Exception as exc:
        _dune_fallback(exc)
        return

    query_id = create_resp.get("query_id")
    if not query_id:
        log.error("Dune: unexpected create response: %s", create_resp)
        _dune_fallback("no query_id in response")
        return

    log.info("Dune: query_id=%s — executing (may take 5–15 min) ...", query_id)
    try:
        exec_resp = _dune_request("POST", f"/query/{query_id}/execute", api_key)
    except Exception as exc:
        _dune_fallback(exc)
        return

    execution_id = exec_resp.get("execution_id")
    if not execution_id:
        log.error("Dune: no execution_id: %s", exec_resp)
        _dune_fallback("no execution_id")
        return

    # Poll for completion (max 20 minutes)
    for attempt in range(120):
        time.sleep(10)
        try:
            status_resp = _dune_request("GET", f"/execution/{execution_id}/status", api_key)
        except Exception as exc:
            log.warning("Dune poll error: %s", exc)
            continue

        state = status_resp.get("state", "")
        log.info("  Dune [%d/120] state=%s", attempt + 1, state)

        if state == "QUERY_STATE_COMPLETED":
            break
        if state in ("QUERY_STATE_FAILED", "QUERY_STATE_CANCELLED"):
            log.error("Dune query failed: %s", status_resp)
            _dune_fallback(f"query state={state}")
            return
    else:
        _dune_fallback("timeout after 20 min")
        return

    # Download results
    log.info("Dune: downloading results ...")
    try:
        results = _dune_request("GET", f"/execution/{execution_id}/results", api_key)
        rows = results.get("result", {}).get("rows", [])
    except Exception as exc:
        _dune_fallback(exc)
        return

    if not rows:
        log.warning("Dune: query returned 0 rows")
        return

    df = pd.DataFrame(rows)
    df.to_parquet(out)
    log.info("Dune: %d rows → %s", len(df), out)


def _dune_fallback(reason: object) -> None:
    log.warning(
        "Dune API call failed (%s).\n"
        "  Manual alternative:\n"
        "    1. Go to dune.com → New Query\n"
        "    2. Paste scripts/dune_exchange_flows.sql (update dates as needed)\n"
        "    3. Run → Export CSV → save as data/raw/dune/erc20_exchange_flows.csv\n"
        "  Then re-run this script with --source dune to convert CSV → parquet.",
        reason,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--universe", default="prod")
    parser.add_argument("--start",   default="2020-01-01")
    parser.add_argument("--end",     default=date.today().isoformat())
    parser.add_argument(
        "--source",
        default="all",
        choices=["all", "coinmetrics", "bic", "defillama", "github", "dune"],
        help="Which source to fetch (default: all)",
    )
    parser.add_argument("--force",   action="store_true", help="Re-fetch even if output exists")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    assets = _load_assets(args.universe)
    log.info("On-chain fetch: %s universe (%d assets) | %s → %s",
             args.universe, len(assets), args.start, args.end)

    if args.dry_run:
        log.info("DRY RUN — no requests will be made")
        log.info("  coinmetrics : F1,F3,F4,F6,SplyCur for %d assets",
                 len([a for a in assets if a in __import__('scripts.coinmetrics_client',
                     fromlist=['COVERED_ASSETS']).COVERED_ASSETS]))
        log.info("  bic         : F2,F5 for 14 L1/payment assets")
        log.info("  defillama   : F11 TVL for %d DeFi assets",
                 len([a for a in assets if a in DEFILLAMA_SLUGS]))
        log.info("  github      : F12 commits for %d assets",
                 len([a for a in assets if a in GITHUB_REPOS]))
        log.info("  dune        : F3/F4 ERC-20 flows (long-running query)")
        return

    run = args.source

    if run in ("all", "coinmetrics"):
        log.info("── CoinMetrics ──────────────────────────────────────────")
        fetch_coinmetrics(assets, args.start, args.end, args.force)

    if run in ("all", "bic"):
        log.info("── BitInfoCharts ────────────────────────────────────────")
        fetch_bitinfocharts(assets, args.start, args.end, args.force)

    if run in ("all", "defillama"):
        log.info("── DefiLlama ────────────────────────────────────────────")
        fetch_defillama(assets, args.start, args.end, args.force)

    if run in ("all", "github"):
        log.info("── GitHub ───────────────────────────────────────────────")
        fetch_github(assets, args.start, args.end, args.force)

    if run in ("all", "dune"):
        log.info("── Dune Analytics ───────────────────────────────────────")
        fetch_dune(args.start, args.end, args.force)

    log.info("On-chain fetch complete.")


if __name__ == "__main__":
    main()
