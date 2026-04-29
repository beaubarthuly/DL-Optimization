#!/usr/bin/env python3
"""reddit_gap_fill.py — Full Reddit sentiment backfill via Arctic Shift API.

Arctic Shift (https://arctic-shift.photon-reddit.com) is a free public API
covering 2013 – today with no authentication required, ~142 req/sec limit.

This script:
  1. Fetches per-subreddit comments month-by-month with timestamp cursors.
  2. Writes per-month checkpoint parquets — safe to Ctrl-C and restart.
  3. Merges month checkpoints into per-asset gap parquets.
  4. Writes final processed/ and coverage/ outputs.
  5. Generates verification/reddit_coverage_report.md.

Usage
-----
  # Full 2020-2026 backfill (Arctic Shift only, no torrent):
  python scripts/reddit_gap_fill.py --start 2020-01-01

  # Gap fill only (torrent covers 2020-2024, fill Jan 2025 onwards):
  python scripts/reddit_gap_fill.py

  # Single subreddit test:
  python scripts/reddit_gap_fill.py --subreddit dogecoin --start 2025-01-01 --end 2025-02-01

  # Dry run:
  python scripts/reddit_gap_fill.py --dry-run --start 2020-01-01

  # Skip fetch, merge existing checkpoints + write outputs:
  python scripts/reddit_gap_fill.py --merge-only

Checkpoint/resume
-----------------
  Per-month parquets at gap/months/{sub}/{year}_{month:02d}.parquet.
  If a month file exists, that month is skipped on restart.
  If gap/months/{sub}/_done.marker exists, the whole subreddit is skipped.

Outputs
-------
  data/raw/reddit/gap/months/{sub}/{year}_{month:02d}.parquet  — month checkpoints
  data/raw/reddit/gap/{asset}_gap_comments.parquet             — per-asset merged
  data/raw/reddit/processed/{asset}_comments.parquet           — final deduped output
  data/raw/reddit/coverage/{asset}_coverage.parquet            — daily stats
  verification/gap_fill_log.txt                                — audit log
  verification/reddit_coverage_report.md                       — coverage report

Schema (processed parquets)
----------------------------
  id (str), subreddit (str), asset (str), date (str YYYY-MM-DD),
  created_utc (int64), author (str), comment_text (str)

Requirements
------------
  pip install pyarrow polars
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.reddit_coverage_check import AssetMatcher, SUBREDDIT_TO_ASSET, MULTI_ASSET_SUBREDDITS

log = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────

ARCTIC_SHIFT_BASE = "https://arctic-shift.photon-reddit.com/api/comments/search"
USER_AGENT        = "crypto-sentiment-research/1.0 (academic; contact via GitHub)"
PAGE_SIZE         = 100       # Arctic Shift max
RATE_LIMIT_RPS    = 10.0      # per-thread; 6 threads × 10 = 60 RPS total (cap ~142)
PARALLEL_MONTHS   = 6         # months fetched concurrently per subreddit
MIN_BODY_CHARS    = 10
MIN_FREE_GB       = 10        # abort if less free disk

GAP_DIR       = ROOT / "data" / "raw" / "reddit" / "gap"
MONTHS_DIR    = GAP_DIR / "months"
PROCESSED_DIR = ROOT / "data" / "raw" / "reddit" / "processed"
COVERAGE_DIR  = ROOT / "data" / "raw" / "reddit" / "coverage"
LOG_PATH      = ROOT / "verification" / "gap_fill_log.txt"
REPORT_PATH   = ROOT / "verification" / "reddit_coverage_report.md"
KEYWORD_MAP   = ROOT / "data" / "raw" / "reddit" / "keyword_mapping.json"

# Phase 2.1 order: important assets first, r/CryptoCurrency last
TARGET_SUBREDDITS = [
    "dogecoin",       # DOGE
    "Bitcoin",        # BTC
    "ethereum",       # ETH
    "solana",         # SOL
    "cardano",        # ADA
    "Avax",           # AVAX
    "SHIBArmy",       # SHIB
    "pepecoin",       # PEPE
    "Uniswap",        # UNI
    "Aave",           # AAVE
    "MakerDAO",       # MKR + DAI
    "CurveFinance",   # CRV
    "LidoFinance",    # LDO
    "Chainlink",      # LINK
    "thegraph",       # GRT
    "filecoin",       # FIL
    "Ripple",         # XRP
    "litecoin",       # LTC
    "Stellar",        # XLM
    "Polkadot",       # DOT
    "cosmosnetwork",  # ATOM
    "binance",        # BNB
    "CryptoCurrency", # PAXG, XAUT, DAI, + low-volume assets — last
]

# Subreddits that map to multiple assets without keyword matching
SUBREDDIT_EXTRA_ASSETS: dict[str, list[str]] = {
    "makerdao": ["DAI"],
}

PROCESSED_SCHEMA = pa.schema([
    pa.field("id",           pa.string()),
    pa.field("subreddit",    pa.string()),
    pa.field("asset",        pa.string()),
    pa.field("date",         pa.string()),
    pa.field("created_utc",  pa.int64()),
    pa.field("author",       pa.string()),
    pa.field("comment_text", pa.string()),
])

# ── Progress reporter ──────────────────────────────────────────────────────────

class _ProgressReporter:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.current_sub = ""
        self.sub_comments = 0
        self.sub_start = time.monotonic()
        self.total_start = time.monotonic()

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False

    def set_subreddit(self, sub: str) -> None:
        with self._lock:
            self.current_sub = sub
            self.sub_comments = 0
            self.sub_start = time.monotonic()

    def add(self, n: int) -> None:
        with self._lock:
            self.sub_comments += n

    def _loop(self) -> None:
        time.sleep(300)  # first print at 5 minutes
        while self._running:
            self._print()
            time.sleep(300)

    def _print(self) -> None:
        with self._lock:
            sub = self.current_sub
            n = self.sub_comments
            sub_elapsed = time.monotonic() - self.sub_start
            total_elapsed = time.monotonic() - self.total_start
        free_gb = shutil.disk_usage(ROOT).free / (1024 ** 3)
        rate = n / max(sub_elapsed, 1)
        # Rough estimate: assume 50k comments/month average, 2 req/s
        print(
            f"\n[PROGRESS {datetime.now().strftime('%H:%M:%S')}]\n"
            f"  Current subreddit : r/{sub}\n"
            f"  Comments (this sub): {n:,}\n"
            f"  Rate              : {rate:.1f} comments/sec\n"
            f"  Total elapsed     : {total_elapsed / 3600:.1f}h\n"
            f"  Free disk         : {free_gb:.1f} GB\n",
            flush=True,
        )


_progress = _ProgressReporter()

# ── Arctic Shift API ───────────────────────────────────────────────────────────

def _fetch_page(subreddit: str, after_ts: int, before_ts: int) -> list[dict]:
    """Single Arctic Shift API request; returns records list or [] on any error."""
    import urllib.request
    params = (
        f"subreddit={subreddit}"
        f"&after={after_ts}"
        f"&before={before_ts}"
        f"&limit={PAGE_SIZE}"
    )
    url = f"{ARCTIC_SHIFT_BASE}?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            d = json.loads(r.read())
    except Exception as exc:
        log.warning("Arctic Shift fetch error: %s  url=%s", exc, url)
        return []
    if d.get("error"):
        log.warning("Arctic Shift API error: %s", d["error"])
        return []
    return d.get("data") or []


def _fetch_month_raw(
    subreddit: str,
    year: int,
    month: int,
    rate_state: list,  # [float] — mutable last-request timestamp
) -> list[dict]:
    """Fetch all comments for one calendar month using timestamp-cursor pagination.

    Cursor is decremented by 1 each page: no offset, no missed records on busy subs.
    Rate limit is enforced once per request (not per subreddit or per batch).
    """
    start_d = date(year, month, 1)
    end_d = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)

    after_ts  = int(datetime(start_d.year, start_d.month, 1, tzinfo=timezone.utc).timestamp())
    before_ts = int(datetime(end_d.year,   end_d.month,   1, tzinfo=timezone.utc).timestamp()) - 1

    all_records: list[dict] = []
    cursor = before_ts

    while True:
        # ── Rate limit: enforced per request ──────────────────────────────
        elapsed = time.monotonic() - rate_state[0]
        wait = (1.0 / RATE_LIMIT_RPS) - elapsed
        if wait > 0:
            time.sleep(wait)
        rate_state[0] = time.monotonic()

        page = _fetch_page(subreddit, after_ts, cursor)
        if not page:
            break
        all_records.extend(page)
        _progress.add(len(page))

        oldest_ts = min(r["created_utc"] for r in page)
        if oldest_ts <= after_ts:
            break
        cursor = oldest_ts - 1  # timestamp cursor: don't re-fetch the boundary record

    return all_records


# ── Record validation & conversion ────────────────────────────────────────────

def _is_valid(body: str) -> bool:
    return (
        bool(body)
        and body.strip() not in ("", "[deleted]", "[removed]")
        and len(body) >= MIN_BODY_CHARS
    )


def _record_to_rows(
    record: dict,
    subreddit: str,
    matcher: Optional[AssetMatcher],
    date_start: date,
    date_end: date,
) -> list[dict]:
    """Convert one Arctic Shift comment to zero or more output rows (one per matched asset)."""
    body = record.get("body", "")
    if not _is_valid(body):
        return []

    ts = record.get("created_utc")
    if ts is None:
        return []
    try:
        dt = datetime.fromtimestamp(int(ts), tz=timezone.utc).date()
    except (ValueError, OSError):
        return []
    if not (date_start <= dt <= date_end):
        return []

    author = record.get("author") or "[unknown]"
    rid    = record.get("id") or ""
    sub_lc = subreddit.lower()

    if sub_lc in MULTI_ASSET_SUBREDDITS and matcher is not None:
        # r/CryptoCurrency: all comments fetched; keyword matching applied locally
        assets = matcher.match(body)
    else:
        primary = SUBREDDIT_TO_ASSET.get(sub_lc)
        assets = [primary] if primary else []
        for extra in SUBREDDIT_EXTRA_ASSETS.get(sub_lc, []):
            if extra not in assets:
                assets.append(extra)

    base = {
        "subreddit":    subreddit,
        "date":         dt.isoformat(),
        "created_utc":  int(ts),
        "author":       author,
        "comment_text": body,
    }
    return [{"id": rid, "asset": a, **base} for a in assets]


# ── Month checkpoint I/O ───────────────────────────────────────────────────────

def _month_path(subreddit: str, year: int, month: int) -> Path:
    return MONTHS_DIR / subreddit.lower() / f"{year}_{month:02d}.parquet"


def _write_month(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        # Write empty file as checkpoint marker so this month is skipped on resume
        pq.write_table(pa.table({f: pa.array([], type=PROCESSED_SCHEMA.field(f).type)
                                 for f in PROCESSED_SCHEMA.names}, schema=PROCESSED_SCHEMA), path)
        return
    table = pa.table(
        {
            "id":           [r["id"]           for r in rows],
            "subreddit":    [r["subreddit"]    for r in rows],
            "asset":        [r["asset"]        for r in rows],
            "date":         [r["date"]         for r in rows],
            "created_utc":  [r["created_utc"]  for r in rows],
            "author":       [r["author"]       for r in rows],
            "comment_text": [r["comment_text"] for r in rows],
        },
        schema=PROCESSED_SCHEMA,
    )
    pq.write_table(table, path)


# ── Per-subreddit fetch ────────────────────────────────────────────────────────

_log_lock = threading.Lock()  # serialise writes to the shared audit log file


def _fetch_and_write_month(
    subreddit: str,
    year: int,
    month: int,
    matcher: Optional[AssetMatcher],
    start: date,
    end: date,
    log_fh,
) -> tuple[int, int]:
    """Fetch one calendar month and write its checkpoint parquet.

    Each call creates its own rate_state so parallel threads don't share a token bucket.
    Returns (raw_count, row_count).
    """
    mpath = _month_path(subreddit, year, month)
    if mpath.exists():
        return 0, pq.read_metadata(mpath).num_rows

    month_start = max(date(year, month, 1), start)
    month_end = (
        min(date(year, month + 1, 1) - timedelta(days=1), end)
        if month < 12
        else min(date(year + 1, 1, 1) - timedelta(days=1), end)
    )

    rate_state = [0.0]  # independent token bucket per thread
    try:
        raw = _fetch_month_raw(subreddit, year, month, rate_state)
    except Exception as exc:
        log.error("  r/%s %d-%02d fetch failed: %s", subreddit, year, month, exc)
        if log_fh:
            with _log_lock:
                log_fh.write(f"FETCH_ERROR r/{subreddit} {year}-{month:02d}: {exc}\n")
                log_fh.flush()
        return 0, 0

    rows: list[dict] = []
    for record in raw:
        rows.extend(_record_to_rows(record, subreddit, matcher, month_start, month_end))

    _write_month(rows, mpath)
    log.info("  r/%s %d-%02d: %d raw → %d rows", subreddit, year, month, len(raw), len(rows))

    if log_fh:
        with _log_lock:
            log_fh.write(
                f"{datetime.now().isoformat()}  r/{subreddit}  {year}-{month:02d}"
                f"  raw={len(raw)}  rows={len(rows)}\n"
            )
            log_fh.flush()

    return len(raw), len(rows)


def fetch_subreddit(
    subreddit: str,
    start: date,
    end: date,
    matcher: Optional[AssetMatcher],
    dry_run: bool,
    log_fh,
) -> int:
    """Fetch all months for one subreddit in parallel, writing per-month checkpoints.

    Uses PARALLEL_MONTHS worker threads, each with an independent rate-limit token bucket.
    Returns total matched rows written.
    """
    sub_lc    = subreddit.lower()
    done_mark = MONTHS_DIR / sub_lc / "_done.marker"

    if done_mark.exists():
        log.info("r/%s — already complete (checkpoint), skipping", subreddit)
        return 0

    months = []
    cur = date(start.year, start.month, 1)
    while cur <= end:
        months.append((cur.year, cur.month))
        cur = date(cur.year + 1, 1, 1) if cur.month == 12 else date(cur.year, cur.month + 1, 1)

    if dry_run:
        for year, month in months:
            if not _month_path(subreddit, year, month).exists():
                log.info("  [DRY RUN] would fetch r/%s %d-%02d", subreddit, year, month)
        return 0

    total = 0

    with ThreadPoolExecutor(max_workers=PARALLEL_MONTHS) as executor:
        futures = {
            executor.submit(_fetch_and_write_month, subreddit, y, m, matcher, start, end, log_fh): (y, m)
            for y, m in months
        }
        for fut in as_completed(futures):
            year, month = futures[fut]
            try:
                _, row_count = fut.result()
                total += row_count
            except Exception as exc:
                log.error("  r/%s %d-%02d unhandled exception: %s", subreddit, year, month, exc)

    if not dry_run:
        done_mark.parent.mkdir(parents=True, exist_ok=True)
        done_mark.touch()

    return total


# ── Merge month checkpoints → per-asset gap parquets ──────────────────────────

def merge_months_to_gap(subreddit: str) -> dict[str, int]:
    """Read all month checkpoint parquets for a subreddit and merge into per-asset gap files."""
    sub_dir = MONTHS_DIR / subreddit.lower()
    if not sub_dir.exists():
        return {}

    month_files = sorted(f for f in sub_dir.glob("*.parquet") if f.name != "_done.marker")
    if not month_files:
        return {}

    tables = []
    for mf in month_files:
        try:
            t = pq.read_table(mf)
            if len(t) > 0:
                tables.append(t)
        except Exception as exc:
            log.warning("Could not read month checkpoint %s: %s", mf, exc)

    if not tables:
        return {}

    merged = pa.concat_tables(tables)

    # Group by asset
    asset_col = merged.column("asset").to_pylist()
    asset_indices: dict[str, list[int]] = {}
    for i, a in enumerate(asset_col):
        asset_indices.setdefault(a, []).append(i)

    GAP_DIR.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    for asset, indices in asset_indices.items():
        asset_table = merged.take(indices)
        out_path = GAP_DIR / f"{asset}_gap_comments.parquet"

        if out_path.exists():
            existing = pq.read_table(out_path)
            combined = pa.concat_tables([existing, asset_table])
            # Dedup on id (within this asset's rows)
            ids = combined.column("id").to_pylist()
            seen: set[str] = set()
            keep = [i for i, rid in enumerate(ids) if rid not in seen and not seen.add(rid)]  # type: ignore[func-returns-value]
            combined = combined.take(keep)
            pq.write_table(combined, out_path)
            counts[asset] = len(combined)
        else:
            pq.write_table(asset_table, out_path)
            counts[asset] = len(asset_table)

        log.info("  Gap parquet updated: %s — %d rows", out_path.name, counts[asset])

    return counts


# ── Write final processed/ output ─────────────────────────────────────────────

def write_processed(start: date, end: date) -> dict[str, int]:
    """Dedup + sort each gap parquet and write to processed/<ASSET>_comments.parquet."""
    import pyarrow.compute as pc

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    totals: dict[str, int] = {}

    for gap_file in sorted(GAP_DIR.glob("*_gap_comments.parquet")):
        asset = gap_file.stem.replace("_gap_comments", "")
        out_path = PROCESSED_DIR / f"{asset}_comments.parquet"

        table = pq.read_table(gap_file)

        # Dedup on id
        ids = table.column("id").to_pylist()
        seen: set[str] = set()
        keep = [i for i, rid in enumerate(ids) if rid not in seen and not seen.add(rid)]  # type: ignore[func-returns-value]
        table = table.take(keep)

        # Sort by created_utc ascending
        sort_idx = pc.sort_indices(table, sort_keys=[("created_utc", "ascending")])
        table = table.take(sort_idx)

        pq.write_table(table, out_path)
        totals[asset] = len(table)
        log.info("Processed: %s — %d rows → %s", asset, len(table), out_path)

    return totals


# ── Write coverage/ parquets ──────────────────────────────────────────────────

def write_coverage(start: date, end: date) -> dict[str, dict]:
    """Build daily coverage stats for each asset and write to coverage/<ASSET>_coverage.parquet."""
    try:
        import polars as pl
    except ImportError:
        log.error("polars not installed — skipping coverage parquets. Run: pip install polars")
        return {}

    COVERAGE_DIR.mkdir(parents=True, exist_ok=True)

    # Build all-dates spine
    all_dates = []
    d = start
    while d <= end:
        all_dates.append(d.isoformat())
        d += timedelta(days=1)
    spine = pl.DataFrame({"date": all_dates})

    results: dict[str, dict] = {}

    for pq_file in sorted(PROCESSED_DIR.glob("*_comments.parquet")):
        asset = pq_file.stem.replace("_comments", "")
        try:
            df = pl.read_parquet(pq_file)
        except Exception as exc:
            log.warning("Coverage: could not read %s: %s", pq_file, exc)
            continue

        col = "comment_text" if "comment_text" in df.columns else "body"

        df = df.with_columns(pl.col(col).str.len_chars().alias("_len"))

        daily = (
            df.group_by("date")
            .agg([
                pl.len().alias("n_comments"),
                pl.col("author").n_unique().alias("n_unique_authors"),
                pl.col("_len").median().alias("median_comment_length"),
                (pl.col("id").is_duplicated().sum().cast(pl.Float64) / pl.len()).alias("fraction_duplicate"),
            ])
        )

        daily = (
            spine.join(daily, on="date", how="left")
            .with_columns([
                pl.lit(asset).alias("asset"),
                pl.col("n_comments").fill_null(0).cast(pl.Int64),
                pl.col("n_unique_authors").fill_null(0).cast(pl.Int64),
                pl.col("median_comment_length").fill_null(0.0),
                pl.col("fraction_duplicate").fill_null(0.0),
            ])
            .select(["asset", "date", "n_comments", "n_unique_authors",
                     "median_comment_length", "fraction_duplicate"])
        )

        out_path = COVERAGE_DIR / f"{asset}_coverage.parquet"
        daily.write_parquet(out_path)
        log.info("Coverage: %s — %d day rows → %s", asset, len(daily), out_path)

        # Stats for viability report
        y2025 = daily.filter(pl.col("date").str.starts_with("2025"))
        med_2025 = float(y2025["n_comments"].median() or 0)
        pct_zero = float((daily["n_comments"] == 0).mean() or 0)
        frac_dup = float(daily["fraction_duplicate"].mean() or 0)
        results[asset] = {
            "median_2025":       med_2025,
            "pct_zero":          pct_zero,
            "frac_dup":          frac_dup,
            "total":             int(daily["n_comments"].sum()),
            "first_date":        daily.filter(pl.col("n_comments") > 0)["date"].min() or "—",
            "last_date":         daily.filter(pl.col("n_comments") > 0)["date"].max() or "—",
            "by_year":           {
                str(yr): int(daily.filter(pl.col("date").str.starts_with(str(yr)))["n_comments"].sum())
                for yr in range(2020, date.today().year + 1)
            },
        }

    return results


# ── Sanity checks ──────────────────────────────────────────────────────────────

def _sanity_check(subreddit: str, counts: dict[str, int], today: date) -> list[str]:
    warnings = []
    if not counts:
        warnings.append(f"⚠️  r/{subreddit}: 0 comments matched any asset — possible API failure")
        return warnings

    total = sum(counts.values())
    if total == 0:
        warnings.append(f"⚠️  r/{subreddit}: fetched rows but 0 after keyword filtering")

    # Check coverage parquet for recency (if it exists already)
    sub_lc = subreddit.lower()
    asset  = SUBREDDIT_TO_ASSET.get(sub_lc)
    if asset:
        gap_path = GAP_DIR / f"{asset}_gap_comments.parquet"
        if gap_path.exists():
            try:
                t = pq.read_table(gap_path, columns=["date"])
                dates = t.column("date").to_pylist()
                if dates:
                    latest = max(dates)
                    latest_d = date.fromisoformat(latest)
                    if (today - latest_d).days > 7:
                        warnings.append(
                            f"⚠️  r/{subreddit} ({asset}): latest date {latest} is "
                            f"{(today - latest_d).days} days ago — Arctic Shift may have stopped covering this sub"
                        )
                    if len(dates) > 0:
                        earliest = min(dates)
                        earliest_d = date.fromisoformat(earliest)
                        known_min = {"pepecoin": date(2023, 4, 1), "SHIBArmy": date(2020, 7, 1)}
                        floor = known_min.get(subreddit)
                        if floor and earliest_d < floor:
                            warnings.append(
                                f"⚠️  r/{subreddit}: earliest date {earliest} is before "
                                f"expected floor {floor} — check for test data contamination"
                            )
            except Exception:
                pass

    return warnings


# ── Coverage report (Phase 3) ─────────────────────────────────────────────────

def _viability(stats: dict) -> str:
    med  = stats["median_2025"]
    pz   = stats["pct_zero"]
    fdup = stats["frac_dup"]
    if fdup >= 0.40 or med < 20 or pz > 0.25:
        return "MASK_RECOMMENDED"
    if med < 50 or pz > 0.10:
        return "BORDERLINE"
    return "VIABLE"


def write_coverage_report(coverage_stats: dict[str, dict], start: date, end: date) -> None:
    today = date.today()
    total_disk = sum(
        (PROCESSED_DIR / f"{a}_comments.parquet").stat().st_size
        for a in coverage_stats
        if (PROCESSED_DIR / f"{a}_comments.parquet").exists()
    )
    disk_gb = total_disk / (1024 ** 3)

    viable = [a for a, s in coverage_stats.items() if _viability(s) == "VIABLE"]
    border = [a for a, s in coverage_stats.items() if _viability(s) == "BORDERLINE"]
    mask   = [a for a, s in coverage_stats.items() if _viability(s) == "MASK_RECOMMENDED"]

    total_for_embed = sum(
        coverage_stats[a]["total"] for a in viable + border if a in coverage_stats
    )
    mps_hours = (total_for_embed / 150) / 3600

    years = list(range(2020, today.year + 1))

    lines = [
        "# Reddit Coverage Report",
        "",
        f"**Generated**: {today.isoformat()}  ",
        f"**Date range**: {start.isoformat()} → {end.isoformat()}  ",
        f"**Source**: Arctic Shift API (arctic-shift.photon-reddit.com)  ",
        "",
        "---",
        "",
        "## 3.1 Per-asset summary",
        "",
        "| asset | first_date | last_date | total_comments | median_daily_2025 | pct_days_zero | bot_flag | viability |",
        "|-------|-----------|----------|----------------|-------------------|---------------|----------|-----------|",
    ]

    for asset in sorted(coverage_stats):
        s = coverage_stats[asset]
        v = _viability(s)
        bot = "⚠️" if s["frac_dup"] >= 0.20 else "—"
        lines.append(
            f"| {asset} | {s['first_date']} | {s['last_date']} | {s['total']:,} "
            f"| {s['median_2025']:.0f} | {s['pct_zero']:.1%} | {bot} | {v} |"
        )

    lines += ["", "---", "", "## 3.2 Cross-year coverage", ""]
    header = "| asset | " + " | ".join(str(y) for y in years) + " | total |"
    sep    = "|-------|" + "|".join(["------"] * len(years)) + "|-------|"
    lines += [header, sep]
    for asset in sorted(coverage_stats):
        s = coverage_stats[asset]
        yr_cols = " | ".join(f"{s['by_year'].get(str(y), 0):,}" for y in years)
        lines.append(f"| {asset} | {yr_cols} | {s['total']:,} |")

    lines += [
        "",
        "---",
        "",
        "## 3.3 Embedding estimate",
        "",
        f"Total comments (VIABLE + BORDERLINE): {total_for_embed:,}  ",
        f"MacBook Air MPS throughput: ~150 comments/sec  ",
        f"**Estimated embedding time: {mps_hours:.1f}h**  ",
        "",
        "---",
        "",
        "## 3.4 Final ready check",
        "",
        f"- **Date range**: {start} → {today}",
        f"- **VIABLE**: {len(viable)} assets — {', '.join(sorted(viable))}",
        f"- **BORDERLINE**: {len(border)} assets — {', '.join(sorted(border))}",
        f"- **MASK_RECOMMENDED**: {len(mask)} assets — {', '.join(sorted(mask))}",
        f"- **Disk used (processed/)**: {disk_gb:.2f} GB",
        f"- **Ready for embedding**: {'yes' if (viable or border) else 'no'}",
        "",
    ]

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines))
    log.info("Coverage report written: %s", REPORT_PATH)

    # Print final summary to stdout
    print("\n" + "=" * 72)
    print(f"{'ASSET':<8}  {'TOTAL':>10}  {'MED/DAY':>8}  {'VIABILITY':<18}  {'DATES'}")
    print("-" * 72)
    for asset in sorted(coverage_stats):
        s = coverage_stats[asset]
        v = _viability(s)
        print(
            f"{asset:<8}  {s['total']:>10,}  {s['median_2025']:>8.0f}"
            f"  {v:<18}  {s['first_date']} → {s['last_date']}"
        )
    print("=" * 72)
    print(f"\nVIABLE={len(viable)}  BORDERLINE={len(border)}  MASK={len(mask)}")
    print(f"Total comments for embedding: {total_for_embed:,}")
    print(f"Estimated MPS embedding time : {mps_hours:.1f}h")
    print(f"Disk used (processed/)       : {disk_gb:.2f} GB")
    print()


# ── CLI ────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--start", default="2025-01-01",
                   help="Start date YYYY-MM-DD (default: 2025-01-01)")
    p.add_argument("--end", default=date.today().isoformat(),
                   help=f"End date YYYY-MM-DD (default: today {date.today()})")
    p.add_argument("--subreddit", help="Process only this subreddit")
    p.add_argument("--merge-only", action="store_true",
                   help="Skip fetch — merge existing checkpoints and write outputs")
    p.add_argument("--dry-run", action="store_true",
                   help="Show what would be fetched without making API calls")
    p.add_argument("--log", default=str(LOG_PATH))
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    start = date.fromisoformat(args.start)
    end   = date.fromisoformat(args.end)
    today = date.today()

    # ── Pre-flight disk check ──────────────────────────────────────────────
    free_gb = shutil.disk_usage(ROOT).free / (1024 ** 3)
    if free_gb < MIN_FREE_GB:
        log.error("Only %.1f GB free — need at least %d GB. Aborting.", free_gb, MIN_FREE_GB)
        sys.exit(1)
    log.info("Free disk: %.1f GB  (minimum %d GB required)", free_gb, MIN_FREE_GB)

    subreddits = [args.subreddit] if args.subreddit else TARGET_SUBREDDITS
    log.info("Gap fill: %s → %s  |  %d subreddits", start, end, len(subreddits))

    for d in (GAP_DIR, MONTHS_DIR, PROCESSED_DIR, COVERAGE_DIR):
        d.mkdir(parents=True, exist_ok=True)

    matcher = AssetMatcher(KEYWORD_MAP)

    if not args.merge_only:
        log_path = Path(args.log)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        _progress.start()

        with open(log_path, "a") as log_fh:
            log_fh.write(
                f"\n{'=' * 60}\n"
                f"Run: {datetime.now().isoformat()}\n"
                f"Range: {start} → {end}\n"
                f"Subreddits: {subreddits}\n"
                f"{'=' * 60}\n"
            )

            for sub in subreddits:
                log.info("Processing r/%s ...", sub)
                _progress.set_subreddit(sub)
                sub_start_t = time.monotonic()

                try:
                    total_rows = fetch_subreddit(
                        sub, start, end, matcher, args.dry_run, log_fh
                    )
                    counts = merge_months_to_gap(sub)

                    if not args.dry_run:
                        sub_mins = (time.monotonic() - sub_start_t) / 60
                        total = sum(counts.values())
                        log_fh.write(
                            f"DONE r/{sub}: total={total}"
                            f" assets={sorted(counts.keys())}"
                            f" time={sub_mins:.1f}min\n"
                        )
                        log_fh.flush()
                        log.info("r/%s done: %d rows, %.1f min", sub, total, sub_mins)

                        warnings = _sanity_check(sub, counts, today)
                        for w in warnings:
                            log.warning(w)
                            log_fh.write(f"WARNING: {w}\n")

                except Exception as exc:
                    log.error("FAILED r/%s: %s", sub, exc)
                    log_fh.write(f"FAILED r/{sub}: {exc}\n")
                    log_fh.flush()

        _progress.stop()

    if args.dry_run:
        log.info("Dry run complete — no files written")
        return

    # ── Write final outputs ────────────────────────────────────────────────
    log.info("Writing processed/ parquets ...")
    write_processed(start, end)

    log.info("Writing coverage/ parquets ...")
    coverage_stats = write_coverage(start, end)

    if coverage_stats:
        log.info("Writing coverage report ...")
        write_coverage_report(coverage_stats, start, end)
    else:
        log.warning("No coverage stats to report — processed/ may be empty")


if __name__ == "__main__":
    main()
