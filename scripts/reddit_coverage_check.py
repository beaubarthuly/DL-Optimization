#!/usr/bin/env python3
"""reddit_coverage_check.py — Verify Reddit sentiment corpus viability.

Reads Pushshift .zst NDJSON files, computes per-(asset, day) comment statistics,
flags bot contamination and subreddit decay, and writes the deliverables needed
before running CryptoBERT embedding.

Usage
-----
# Test parser on one file (r/dogecoin recommended first):
python scripts/reddit_coverage_check.py --test-parser data/raw/reddit/pushshift/dogecoin.zst

# Full run (after all subreddits downloaded):
python scripts/reddit_coverage_check.py --input-dir data/raw/reddit/pushshift/

# Full run with explicit output location:
python scripts/reddit_coverage_check.py --input-dir data/raw/reddit/pushshift/ \\
    --output-dir data/raw/reddit/ --report verification/reddit_coverage_report.md

Requirements
------------
  pip install zstandard polars pyarrow
  (zstandard and polars are in requirements.txt)

Input files
-----------
Expects .zst files in --input-dir, each containing NDJSON (one JSON record per line).
Filename can be the subreddit name (e.g. dogecoin.zst, Bitcoin.zst) or arbitrary;
if the subreddit cannot be inferred from the filename the `subreddit` field in each
record is used instead.

The Academic Torrents Pushshift dump (see READY_TO_COLLECT.md) may be organised as:
  - One file per subreddit:   dogecoin.zst, Bitcoin.zst, ...
  - Monthly full dumps:       RC_2020-01.zst, ... (filter by subreddit field)
Both layouts are handled.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sys
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from statistics import median
from typing import Iterator

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

log = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────

DATE_START = date(2020, 1, 1)
DATE_END   = date(2025, 12, 31)

# Subreddits whose file or `subreddit` field maps directly to one asset.
# Lower-cased for lookup.
SUBREDDIT_TO_ASSET: dict[str, str] = {
    "bitcoin":        "BTC",
    "ethereum":       "ETH",
    "solana":         "SOL",
    "cardano":        "ADA",
    "avax":           "AVAX",
    "polkadot":       "DOT",
    "cosmosnetwork":  "ATOM",
    "dogecoin":       "DOGE",
    "shibarmy":       "SHIB",
    "pepecoin":       "PEPE",
    "uniswap":        "UNI",
    "aave":           "AAVE",
    "makerdao":       "MKR",
    "curvefinance":   "CRV",
    "lidofinance":    "LDO",
    "chainlink":      "LINK",
    "thegraph":       "GRT",
    "filecoin":       "FIL",
    "ripple":         "XRP",
    "litecoin":       "LTC",
    "stellar":        "XLM",
    "binance":        "BNB",
}

MULTI_ASSET_SUBREDDITS = {"cryptocurrency"}

KEYWORD_MAP_PATH = ROOT / "data" / "raw" / "reddit" / "keyword_mapping.json"

# ── Keyword matching infrastructure ─────────────────────────────────────────

class AssetMatcher:
    """Compiled regex matcher for r/CryptoCurrency comment-to-asset assignment."""

    def __init__(self, mapping_path: Path = KEYWORD_MAP_PATH) -> None:
        with open(mapping_path) as f:
            raw = json.load(f)

        self._context_window = raw["_context_window_chars"]
        context_words = raw["_context_words"]
        self._context_re = re.compile(
            r"\b(" + "|".join(re.escape(w) for w in context_words) + r")\b",
            re.IGNORECASE,
        )

        # Build per-asset rule sets
        self._rules: list[tuple[str, list, list, list, list]] = []
        assets_section = raw.get("assets", raw)  # support flat layout
        for asset, rules in assets_section.items():
            if asset.startswith("_"):
                continue
            ms   = [re.compile(r"\b" + re.escape(p) + r"\b")         for p in rules.get("match_sensitive", [])]
            mi   = [re.compile(r"\b" + re.escape(p) + r"\b", re.I)   for p in rules.get("match_insensitive", [])]
            mcs  = [re.compile(r"\b" + re.escape(p) + r"\b")         for p in rules.get("match_context_sensitive", [])]
            mci  = [re.compile(r"\b" + re.escape(p) + r"\b", re.I)   for p in rules.get("match_context_insensitive", [])]
            self._rules.append((asset, ms, mi, mcs, mci))

    def match(self, body: str) -> list[str]:
        """Return list of asset tickers matched in body. May contain duplicates if
        the same asset is matched by multiple patterns — callers should deduplicate."""
        matched: list[str] = []
        body_lower = body.lower()

        for asset, ms, mi, mcs, mci in self._rules:
            # Unambiguous patterns — no context check needed
            for pat in ms:
                if pat.search(body):
                    matched.append(asset)
                    break
            else:
                for pat in mi:
                    if pat.search(body_lower):
                        matched.append(asset)
                        break
                else:
                    # Context-required patterns
                    hit = False
                    for pat in mcs:
                        m = pat.search(body)
                        if m and self._has_context(body_lower, m.start(), m.end()):
                            hit = True
                            break
                    if not hit:
                        for pat in mci:
                            m = pat.search(body_lower)
                            if m and self._has_context(body_lower, m.start(), m.end()):
                                hit = True
                                break
                    if hit:
                        matched.append(asset)

        return list(dict.fromkeys(matched))  # deduplicate, preserve order

    def _has_context(self, body_lower: str, span_start: int, span_end: int) -> bool:
        win_s = max(0, span_start - self._context_window)
        win_e = min(len(body_lower), span_end + self._context_window)
        return bool(self._context_re.search(body_lower[win_s:win_e]))


# ── Pushshift file parser ────────────────────────────────────────────────────

def _detect_subreddit_from_filename(path: Path) -> str | None:
    """Infer subreddit from filename stem. Returns lowercased subreddit or None."""
    stem = path.stem.lower()
    # Strip common suffixes: _comments, _2020, _2020-01, etc.
    stem = re.sub(r"_comments$", "", stem)
    stem = re.sub(r"_\d{4}(-\d{2})?$", "", stem)
    # Check direct map
    if stem in SUBREDDIT_TO_ASSET or stem in MULTI_ASSET_SUBREDDITS:
        return stem
    return None


def parse_zst_file(path: Path) -> Iterator[dict]:
    """Stream decompressed NDJSON records from a .zst Pushshift file.

    Requires: pip install zstandard
    Each yielded dict is a raw comment record. Caller handles filtering.
    """
    try:
        import zstandard as zstd
    except ImportError:
        log.error("zstandard not installed. Run: pip install zstandard")
        sys.exit(1)

    dctx = zstd.ZstdDecompressor(max_window_size=2**31)
    with open(path, "rb") as fh:
        with dctx.stream_reader(fh) as reader:
            buf = b""
            while True:
                chunk = reader.read(2**20)  # 1 MB chunks
                if not chunk:
                    break
                buf += chunk
                lines = buf.split(b"\n")
                buf = lines[-1]  # last incomplete line stays in buffer
                for line in lines[:-1]:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        pass  # malformed line
            # flush remaining buffer
            if buf.strip():
                try:
                    yield json.loads(buf.strip())
                except json.JSONDecodeError:
                    pass


def _utc_to_date(ts: int | float) -> date | None:
    try:
        return datetime.fromtimestamp(int(ts), tz=timezone.utc).date()
    except (ValueError, TypeError, OSError):
        return None


# ── Per-day accumulator ──────────────────────────────────────────────────────

class DayAccumulator:
    """Memory-efficient per-(asset, date) statistics accumulator."""

    def __init__(self) -> None:
        # (asset, date) → {"total": int, "bodies": set[str], "authors": set[str], "lengths": list[int]}
        self._data: dict[tuple[str, date], dict] = defaultdict(
            lambda: {"total": 0, "dedup_bodies": set(), "authors": set(), "lengths": []}
        )

    def add(self, asset: str, dt: date, body: str, author: str) -> None:
        rec = self._data[(asset, dt)]
        rec["total"] += 1
        rec["dedup_bodies"].add(body)
        rec["authors"].add(author)
        rec["lengths"].append(len(body))

    def to_rows(self) -> list[dict]:
        rows = []
        for (asset, dt), rec in self._data.items():
            rows.append({
                "asset":                  asset,
                "date":                   dt.isoformat(),
                "n_comments_total":       rec["total"],
                "n_comments_after_dedup": len(rec["dedup_bodies"]),
                "n_unique_authors":       len(rec["authors"]),
                "median_comment_length":  int(median(rec["lengths"])) if rec["lengths"] else 0,
            })
        return rows


# ── Raw comment writer (streaming parquet per asset) ────────────────────────

# Canonical schema shared with reddit_gap_fill.py
RAW_COMMENT_SCHEMA = None  # lazily initialized when pyarrow is available

def _get_raw_schema():
    global RAW_COMMENT_SCHEMA
    if RAW_COMMENT_SCHEMA is None:
        import pyarrow as pa
        RAW_COMMENT_SCHEMA = pa.schema([
            pa.field("id",          pa.string()),
            pa.field("subreddit",   pa.string()),
            pa.field("asset",       pa.string()),
            pa.field("date",        pa.string()),
            pa.field("created_utc", pa.int64()),
            pa.field("author",      pa.string()),
            pa.field("body",        pa.string()),
        ])
    return RAW_COMMENT_SCHEMA


class RawCommentSink:
    """Batch-write raw comments to per-asset parquet files (streaming, low memory)."""

    BATCH_SIZE = 50_000

    def __init__(self, output_dir: Path) -> None:
        self._dir = output_dir
        self._dir.mkdir(parents=True, exist_ok=True)
        self._buffers: dict[str, list[dict]] = defaultdict(list)
        self._writers: dict[str, object] = {}

    def add(self, asset: str, record_id: str, subreddit: str, dt: date,
            created_utc: int, author: str, body: str) -> None:
        self._buffers[asset].append({
            "id": record_id, "subreddit": subreddit, "asset": asset,
            "date": dt.isoformat(), "created_utc": created_utc,
            "author": author, "body": body,
        })
        if len(self._buffers[asset]) >= self.BATCH_SIZE:
            self._flush(asset)

    def _flush(self, asset: str) -> None:
        import pyarrow as pa, pyarrow.parquet as pq
        buf = self._buffers[asset]
        if not buf:
            return
        schema = _get_raw_schema()
        table = pa.table({
            "id":          [r["id"]          for r in buf],
            "subreddit":   [r["subreddit"]   for r in buf],
            "asset":       [r["asset"]       for r in buf],
            "date":        [r["date"]        for r in buf],
            "created_utc": [r["created_utc"] for r in buf],
            "author":      [r["author"]      for r in buf],
            "body":        [r["body"]        for r in buf],
        }, schema=schema)
        if asset not in self._writers:
            out = self._dir / f"{asset}_archive_comments.parquet"
            self._writers[asset] = pq.ParquetWriter(str(out), schema)
        self._writers[asset].write_table(table)
        self._buffers[asset].clear()

    def close(self) -> None:
        for asset in list(self._buffers):
            self._flush(asset)
        for w in self._writers.values():
            w.close()
        self._writers.clear()


# ── Reservoir sampler for false-positive inspection ─────────────────────────

class ReservoirSampler:
    """Algorithm R reservoir sampler — maintains exactly N samples per asset."""

    def __init__(self, n: int = 100) -> None:
        self.n = n
        self._reservoir: dict[str, list[dict]] = defaultdict(list)
        self._counts: dict[str, int] = defaultdict(int)

    def add(self, asset: str, record: dict) -> None:
        k = self._counts[asset]
        self._counts[asset] += 1
        reservoir = self._reservoir[asset]
        if k < self.n:
            reservoir.append(record)
        else:
            j = random.randint(0, k)
            if j < self.n:
                reservoir[j] = record

    def samples(self, asset: str) -> list[dict]:
        return self._reservoir[asset]


# ── Main processing logic ────────────────────────────────────────────────────

def process_files(
    input_dir: Path,
    matcher: AssetMatcher,
    subreddit_filter: str | None = None,
    raw_sink: "RawCommentSink | None" = None,
) -> tuple[DayAccumulator, ReservoirSampler, dict[str, dict]]:
    """Process all .zst files in input_dir.

    Returns:
        acc:        daily comment statistics
        sampler:    reservoir of 100 comments per asset for FPR inspection
        bot_stats:  per-asset raw data for bot contamination checks
    """
    acc = DayAccumulator()
    sampler = ReservoirSampler(n=100)
    # bot_stats: asset → {"total": int, "exact_dupes": int, "author_freq": dict}
    bot_stats: dict[str, dict] = defaultdict(
        lambda: {"total": 0, "exact_dupes": 0, "author_freq": defaultdict(int)}
    )

    # Torrent files may be nested under subreddits24/ subdirs; search recursively
    files = sorted(input_dir.rglob("*.zst"))
    if not files:
        log.warning("No .zst files found under %s", input_dir)
        return acc, sampler, bot_stats

    for fpath in files:
        # For nested paths like subreddits24/dogecoin/dogecoin_comments.zst,
        # prefer the parent directory name as the subreddit hint
        detected_sub = _detect_subreddit_from_filename(fpath)
        if detected_sub is None:
            detected_sub = _detect_subreddit_from_filename(fpath.parent)
        log.info("Processing %s (subreddit: %s)", fpath.name, detected_sub or "unknown")
        _process_single_file(fpath, detected_sub, matcher, acc, sampler, bot_stats,
                              subreddit_filter, raw_sink)

    return acc, sampler, bot_stats


def _process_single_file(
    fpath: Path,
    detected_sub: str | None,
    matcher: AssetMatcher,
    acc: DayAccumulator,
    sampler: ReservoirSampler,
    bot_stats: dict,
    subreddit_filter: str | None,
    raw_sink: "RawCommentSink | None" = None,
) -> None:
    processed = 0
    skipped_date = 0
    skipped_deleted = 0

    for record in parse_zst_file(fpath):
        # Determine subreddit for this record
        sub = (record.get("subreddit") or "").lower()
        if detected_sub:
            sub = detected_sub

        if subreddit_filter and sub != subreddit_filter.lower():
            continue

        body = record.get("body", "")
        if not body or body in ("[deleted]", "[removed]"):
            skipped_deleted += 1
            continue

        author = record.get("author", "[unknown]")
        ts = record.get("created_utc")
        dt = _utc_to_date(ts)
        if dt is None or dt < DATE_START or dt > DATE_END:
            skipped_date += 1
            continue

        processed += 1

        # Determine which assets this comment belongs to
        if sub in MULTI_ASSET_SUBREDDITS:
            assets = matcher.match(body)
        else:
            asset = SUBREDDIT_TO_ASSET.get(sub)
            assets = [asset] if asset else []

        for asset in assets:
            acc.add(asset, dt, body, author)
            bot_stats[asset]["total"] += 1
            bot_stats[asset]["author_freq"][author] += 1
            if raw_sink is not None:
                raw_sink.add(
                    asset=asset,
                    record_id=record.get("id", ""),
                    subreddit=sub,
                    dt=dt,
                    created_utc=int(ts),
                    author=author,
                    body=body,
                )

            # Track exact-dupe rate (reuse dedup set implicitly via DayAccumulator)
            # We approximate: count records where body already seen today.
            # (Exact dupe detection is handled inside DayAccumulator dedup_bodies)

            # Reservoir sample for FPR inspection (r/CryptoCurrency only)
            if sub in MULTI_ASSET_SUBREDDITS:
                sampler.add(asset, {
                    "asset": asset,
                    "subreddit": sub,
                    "date": dt.isoformat(),
                    "author": author,
                    "body": body[:500],  # truncate for readability
                    "matched_via": "keyword",
                })

    log.info(
        "  %s: processed=%d, skipped_date=%d, skipped_deleted=%d",
        fpath.name, processed, skipped_date, skipped_deleted,
    )


# ── Analysis functions ───────────────────────────────────────────────────────

def compute_bot_contamination(acc_rows: list[dict], bot_stats: dict) -> dict[str, dict]:
    """Compute bot/spam metrics per asset."""
    import polars as pl

    df = pl.DataFrame(acc_rows)
    results = {}

    for asset, stats in bot_stats.items():
        total = stats["total"]
        if total == 0:
            continue

        # Exact-dupe rate: (total - after_dedup) / total
        asset_rows = df.filter(pl.col("asset") == asset)
        total_comments = asset_rows["n_comments_total"].sum()
        dedup_comments = asset_rows["n_comments_after_dedup"].sum()
        dupe_rate = 1.0 - (dedup_comments / total_comments) if total_comments > 0 else 0.0

        # Author concentration: fraction of comments from top 5% of authors
        freq = stats["author_freq"]
        sorted_freq = sorted(freq.values(), reverse=True)
        top_5pct_idx = max(1, len(sorted_freq) // 20)
        top_5pct_volume = sum(sorted_freq[:top_5pct_idx])
        author_concentration = top_5pct_volume / total if total > 0 else 0.0

        results[asset] = {
            "total_comments": total,
            "exact_dupe_rate": round(dupe_rate, 3),
            "bot_flag": dupe_rate > 0.40,
            "author_concentration_top5pct": round(author_concentration, 3),
            "author_concentration_flag": author_concentration > 0.50,
        }

    return results


def compute_subreddit_dropoff(acc_rows: list[dict]) -> dict[str, dict]:
    """Flag subreddits where 2024 volume < 25% of 2021 volume."""
    import polars as pl

    df = pl.DataFrame(acc_rows).with_columns(
        pl.col("date").str.slice(0, 4).alias("year")
    )

    results = {}
    for asset in df["asset"].unique().to_list():
        adf = df.filter(pl.col("asset") == asset)
        vol_2021 = adf.filter(pl.col("year") == "2021")["n_comments_total"].sum()
        vol_2024 = adf.filter(pl.col("year") == "2024")["n_comments_total"].sum()
        ratio = (vol_2024 / vol_2021) if vol_2021 > 0 else None
        results[asset] = {
            "vol_2021": int(vol_2021),
            "vol_2024": int(vol_2024),
            "ratio_2024_vs_2021": round(ratio, 3) if ratio is not None else None,
            "dropoff_flag": (ratio is not None and ratio < 0.25),
        }

    return results


def compute_2024_summary(acc_rows: list[dict]) -> list[dict]:
    """Median daily comments and zero-day fraction for each asset in 2024."""
    import polars as pl

    df = pl.DataFrame(acc_rows).filter(pl.col("date").str.starts_with("2024"))

    rows = []
    all_assets = {r["asset"] for r in acc_rows}
    for asset in sorted(all_assets):
        adf = df.filter(pl.col("asset") == asset)
        if adf.is_empty():
            rows.append({
                "asset": asset,
                "median_daily_comments_2024": 0,
                "fraction_days_zero_2024": 1.0,
                "viable": False,
                "flag": "NO_DATA",
            })
            continue

        # Build a complete 2024 date spine and left-join
        dates_2024 = pl.date_range(
            start=date(2024, 1, 1),
            end=date(2024, 12, 31),
            interval="1d",
            eager=True,
        ).alias("date_dt")
        spine = pl.DataFrame({"date_dt": dates_2024}).with_columns(
            pl.col("date_dt").cast(pl.Utf8).alias("date")
        )
        daily = (
            adf.group_by("date")
            .agg(pl.col("n_comments_total").sum())
            .join(spine.select("date"), on="date", how="right")
            .fill_null(0)
        )
        counts = daily["n_comments_total"].to_list()
        med = median(counts)
        zero_frac = counts.count(0) / len(counts)

        flag = ""
        if med < 50:
            flag += "LOW_VOLUME "
        if zero_frac > 0.10:
            flag += "HIGH_ZERO_RATE"
        flag = flag.strip()

        rows.append({
            "asset": asset,
            "median_daily_comments_2024": int(med),
            "fraction_days_zero_2024": round(zero_frac, 3),
            "viable": (med >= 50 and zero_frac <= 0.10),
            "flag": flag or "OK",
        })

    return rows


def estimate_total_comments(acc_rows: list[dict]) -> int:
    """Total post-dedup comments across all assets for the embedding job."""
    import polars as pl
    df = pl.DataFrame(acc_rows)
    return int(df["n_comments_after_dedup"].sum())


# ── Output writers ───────────────────────────────────────────────────────────

def write_coverage_parquet(rows: list[dict], out_dir: Path) -> Path:
    import polars as pl
    df = pl.DataFrame(rows).with_columns(
        pl.col("date").str.to_date("%Y-%m-%d")
    ).sort(["asset", "date"])

    out = out_dir / "coverage_daily.parquet"
    df.write_parquet(out)
    log.info("Wrote %s (%d rows)", out, len(df))
    return out


def write_false_positive_samples(sampler: ReservoirSampler, out_dir: Path) -> Path:
    import polars as pl
    rows = []
    for asset in sorted(sampler._reservoir):
        rows.extend(sampler.samples(asset))
    df = pl.DataFrame(rows).sort(["asset", "date"])
    out = out_dir / "false_positive_samples.csv"
    df.write_csv(out)
    log.info("Wrote %s (%d rows across %d assets)", out, len(df), df["asset"].n_unique())
    return out


def write_coverage_report(
    acc_rows: list[dict],
    bot_contamination: dict,
    dropoff: dict,
    summary_2024: list[dict],
    total_comments: int,
    report_path: Path,
    data_cutoff_note: str = "Dec 2024 (Pushshift official cutoff; verify Arctic Shift for 2025 extension)",
) -> None:
    import polars as pl

    viable = [r for r in summary_2024 if r["viable"]]
    partial = [r for r in summary_2024 if not r["viable"] and r["median_daily_comments_2024"] > 0]
    masked  = [r for r in summary_2024 if r["median_daily_comments_2024"] == 0]

    bot_flags = [a for a, s in bot_contamination.items() if s.get("bot_flag")]
    dropoff_flags = [a for a, s in dropoff.items() if s.get("dropoff_flag")]

    gpu_hours = (total_comments / 5_000) / 3600  # 5K comments/sec on A100

    # Build per-asset table
    df_summary = pl.DataFrame(summary_2024).sort("asset")

    lines = [
        "# Reddit Sentiment Coverage Report",
        "",
        f"**Generated**: {datetime.now().date().isoformat()}",
        f"**Corpus cutoff**: {data_cutoff_note}",
        f"**Assets analysed**: {len(summary_2024)}/25",
        "",
        "---",
        "",
        "## 1. Data cutoff",
        "",
        f"- Official Pushshift dump ends: **December 2024**",
        "- Arctic Shift / additional mirrors: check https://academictorrents.com for 2025 updates",
        "- Training window is therefore bounded: **Jan 2020 – Dec 2024** (5 years)",
        "- This is not a blocker: the 2024 BTC ETF approval and halving are within the window",
        "",
        "---",
        "",
        "## 2. Per-asset 2024 summary",
        "",
        "Viable = median_daily_comments ≥ 50 AND fraction_zero_days ≤ 0.10",
        "",
        "| Asset | Median daily comments 2024 | % days zero | Viable | Flag |",
        "|-------|---------------------------|-------------|--------|------|",
    ]
    for r in summary_2024:
        lines.append(
            f"| {r['asset']} | {r['median_daily_comments_2024']} "
            f"| {r['fraction_days_zero_2024']:.1%} "
            f"| {'✅' if r['viable'] else '❌'} "
            f"| {r['flag']} |"
        )

    lines += [
        "",
        f"**Viable**: {len(viable)}/25",
        f"**Partially viable** (some signal): {len(partial)}/25",
        f"**Mask recommended** (zero data): {len(masked)}/25",
        "",
        "---",
        "",
        "## 3. Subreddit dropoff (2024 vs 2021 volume)",
        "",
        "Flag = 2024 volume < 25% of 2021 volume",
        "",
        "| Asset | 2021 comments | 2024 comments | Ratio | Flag |",
        "|-------|--------------|---------------|-------|------|",
    ]
    for asset in sorted(dropoff):
        s = dropoff[asset]
        ratio_str = f"{s['ratio_2024_vs_2021']:.2f}" if s["ratio_2024_vs_2021"] is not None else "N/A"
        lines.append(
            f"| {asset} | {s['vol_2021']:,} | {s['vol_2024']:,} "
            f"| {ratio_str} | {'⚠️ DYING' if s['dropoff_flag'] else 'OK'} |"
        )
    if dropoff_flags:
        lines += ["", f"**Flagged (dying subreddits)**: {', '.join(sorted(dropoff_flags))}"]

    lines += [
        "",
        "---",
        "",
        "## 4. Bot and spam contamination",
        "",
        "| Asset | Total comments | Exact dupe rate | Bot flag | Author conc. (top 5%) | Conc. flag |",
        "|-------|---------------|-----------------|----------|----------------------|------------|",
    ]
    for asset in sorted(bot_contamination):
        s = bot_contamination[asset]
        lines.append(
            f"| {asset} | {s['total_comments']:,} "
            f"| {s['exact_dupe_rate']:.1%} "
            f"| {'⚠️ YES' if s['bot_flag'] else 'OK'} "
            f"| {s['author_concentration_top5pct']:.1%} "
            f"| {'⚠️ HIGH' if s['author_concentration_flag'] else 'OK'} |"
        )
    if bot_flags:
        lines += ["", f"**Bot-contaminated (>40% dupes)**: {', '.join(sorted(bot_flags))}"]

    lines += [
        "",
        "---",
        "",
        "## 5. Gold token coverage (PAXG, XAUT)",
        "",
    ]
    for asset in ["PAXG", "XAUT"]:
        r = next((x for x in summary_2024 if x["asset"] == asset), None)
        if r:
            lines.append(
                f"- **{asset}**: {r['median_daily_comments_2024']} median daily comments "
                f"({r['fraction_days_zero_2024']:.1%} zero days). "
                f"{'Recommend masking sentiment modality.' if not r['viable'] else 'Viable.'}"
            )

    lines += [
        "",
        "---",
        "",
        "## 6. Keyword false-positive samples",
        "",
        "See `data/raw/reddit/false_positive_samples.csv` for 100 sampled r/CryptoCurrency",
        "matches per asset. Inspect manually and tighten rules in `keyword_mapping.json`",
        "for any asset with FPR > 30%.",
        "",
        "---",
        "",
        "## 7. Embedding job estimate",
        "",
        f"- Total comments post-dedup: **{total_comments:,}**",
        f"- CryptoBERT throughput (A100): ~5,000 comments/sec",
        f"- Estimated GPU-hours: **{gpu_hours:.1f} h** (wall time; model fits in single A100)",
        "",
        "---",
        "",
        "## 8. Recommendations per asset",
        "",
        "| Asset | Recommendation |",
        "|-------|---------------|",
    ]
    for r in summary_2024:
        if r["viable"]:
            rec = "viable — embed"
        elif r["median_daily_comments_2024"] >= 10:
            rec = "partially viable — embed but mask low-volume windows"
        else:
            rec = "MASK sentiment modality (insufficient signal)"
        lines.append(f"| {r['asset']} | {rec} |")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n")
    log.info("Wrote %s", report_path)


# ── CLI ──────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-dir", default=str(ROOT / "data/raw/reddit/pushshift"),
                   help="Directory containing .zst Pushshift files")
    p.add_argument("--output-dir", default=str(ROOT / "data/raw/reddit"),
                   help="Directory for output parquet / CSV")
    p.add_argument("--report", default=str(ROOT / "verification/reddit_coverage_report.md"),
                   help="Path for the markdown coverage report")
    p.add_argument("--keyword-map", default=str(KEYWORD_MAP_PATH))
    p.add_argument("--test-parser", metavar="FILE.zst",
                   help="Test mode: parse one .zst file and print first 10 records")
    p.add_argument("--subreddit", help="Process only this subreddit (for partial runs)")
    p.add_argument("--write-raw-comments", action="store_true",
                   help="Also write per-asset raw comment parquets to <output-dir>/archive/ "
                        "(same schema as gap fill; needed for merge step)")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args()


def _test_parser(path: Path) -> None:
    """Print first 10 non-deleted records from a .zst file."""
    shown = 0
    for rec in parse_zst_file(path):
        body = rec.get("body", "")
        if body in ("[deleted]", "[removed]", ""):
            continue
        print(json.dumps({
            "subreddit":    rec.get("subreddit"),
            "author":       rec.get("author"),
            "created_utc":  rec.get("created_utc"),
            "date":         str(_utc_to_date(rec.get("created_utc"))),
            "body_preview": body[:200],
        }, indent=2))
        shown += 1
        if shown >= 10:
            break
    print(f"\n--- Showed {shown} records from {path.name} ---")


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    # ── Test-parser mode ──
    if args.test_parser:
        _test_parser(Path(args.test_parser))
        return

    input_dir  = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    report_path = Path(args.report)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_dir.exists() or not any(input_dir.rglob("*.zst")):
        log.error(
            "No .zst files found under %s.\n\n"
            "Download guide:\n"
            "  1. Go to https://academictorrents.com/details/1614740ac8c94505e4ecb9d88be8bed7b6afddd4\n"
            "  2. Add torrent to qBittorrent and select only the target subreddits:\n"
            "     Bitcoin, ethereum, solana, cardano, Avax, Polkadot, cosmosnetwork,\n"
            "     dogecoin, SHIBArmy, pepecoin, Uniswap, Aave, MakerDAO, CurveFinance,\n"
            "     LidoFinance, Chainlink, thegraph, filecoin, Stellar, Ripple, litecoin,\n"
            "     binance, CryptoCurrency\n"
            "  3. Download to %s/ (files may be nested under subreddits24/)\n"
            "  4. Test first: python scripts/reddit_coverage_check.py --test-parser %s/dogecoin.zst",
            input_dir, input_dir, input_dir,
        )
        sys.exit(1)

    matcher = AssetMatcher(Path(args.keyword_map))
    log.info("Loaded keyword matcher for %d assets", len(matcher._rules))

    raw_sink = None
    if args.write_raw_comments:
        archive_raw_dir = output_dir / "archive"
        log.info("Raw comment export enabled → %s", archive_raw_dir)
        raw_sink = RawCommentSink(archive_raw_dir)

    log.info("Processing files in %s ...", input_dir)
    try:
        acc, sampler, bot_stats = process_files(
            input_dir, matcher, subreddit_filter=args.subreddit, raw_sink=raw_sink
        )
    finally:
        if raw_sink:
            raw_sink.close()
            log.info("Raw comment parquets written to %s", archive_raw_dir)

    acc_rows = acc.to_rows()
    if not acc_rows:
        log.error("No records matched — check that .zst files contain comments in 2020-2025")
        sys.exit(1)

    log.info("Total (asset, date) cells: %d", len(acc_rows))

    # Write parquet
    write_coverage_parquet(acc_rows, output_dir)
    write_false_positive_samples(sampler, output_dir)

    # Analysis
    bot_contamination = compute_bot_contamination(acc_rows, bot_stats)
    dropoff           = compute_subreddit_dropoff(acc_rows)
    summary_2024      = compute_2024_summary(acc_rows)
    total_comments    = estimate_total_comments(acc_rows)

    write_coverage_report(
        acc_rows, bot_contamination, dropoff, summary_2024,
        total_comments, report_path,
    )

    # Terminal summary
    viable_count = sum(1 for r in summary_2024 if r["viable"])
    print("\n" + "=" * 60)
    print(f"VIABLE assets (≥50 comments/day, ≤10% zero days): {viable_count}/25")
    print(f"Total comments to embed: {total_comments:,}")
    gpu_hours = (total_comments / 5_000) / 3600
    print(f"Estimated GPU-hours (A100, 5K/sec): {gpu_hours:.1f} h")
    print(f"Report: {report_path}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
