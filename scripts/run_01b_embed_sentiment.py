#!/usr/bin/env python3 -u
"""CryptoBERT batch embedding for Reddit sentiment.

Reads:  data/raw/reddit/processed/{ASSET}_comments.parquet  (comment_text, date columns)
Writes: data/raw/sentiment/{ASSET}_sentiment.parquet
        - index:   UTC date (one row per day where ≥1 comment exists)
        - columns: dim_0 … dim_767  (mean-pooled CLS embeddings, float32)

Accumulates running (sum, count) per day so peak memory stays at
O(unique_dates × 768) regardless of comment volume.

Usage:
  python scripts/run_01b_embed_sentiment.py
  python scripts/run_01b_embed_sentiment.py --assets BTC ETH
  python scripts/run_01b_embed_sentiment.py --force        # re-embed even if output exists
  python scripts/run_01b_embed_sentiment.py --batch-size 32
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────

MODEL_ID    = "ElKulako/cryptobert"
BATCH_SIZE  = 256       # comments per forward pass (reduce if OOM on low VRAM)
MAX_LENGTH  = 128       # token cap per comment (CryptoBERT trained on ~280-char tweets)
EMB_DIM     = 768

PROCESSED_DIR = ROOT / "data" / "raw" / "reddit" / "processed"
SENTIMENT_DIR = ROOT / "data" / "raw" / "sentiment"

# All 25 assets in default collection order
ALL_ASSETS = [
    "DOGE", "BTC", "ETH", "LTC", "XRP", "ADA", "BNB", "SOL", "DOT", "LINK",
    "ATOM", "AVAX", "UNI", "AAVE", "MKR", "CRV", "DAI", "LDO", "GRT",
    "FIL", "SHIB", "PEPE", "XLM", "PAXG", "XAUT",
]


# ── Device selection ─────────────────────────────────────────────────────────

def _pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ── Model loading ─────────────────────────────────────────────────────────────

def _load_model(device: torch.device):
    from transformers import AutoTokenizer, AutoModel
    log.info("Loading %s onto %s (float16) ...", MODEL_ID, device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    dtype = torch.float16 if device.type in ("mps", "cuda") else torch.float32
    model = AutoModel.from_pretrained(MODEL_ID, torch_dtype=dtype)
    model.eval()
    model.to(device)
    log.info("Model loaded  hidden_size=%d  device=%s", EMB_DIM, device)
    return tokenizer, model


# ── Embedding helpers ─────────────────────────────────────────────────────────

def _embed_batch(
    texts: list[str],
    tokenizer,
    model,
    device: torch.device,
) -> np.ndarray:
    """Return (len(texts), 768) float32 CLS embeddings."""
    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        out = model(**enc)
    # CLS token = position 0 of last_hidden_state
    cls = out.last_hidden_state[:, 0, :].float()   # cast fp16→fp32 before numpy
    return cls.cpu().numpy()


# ── Per-asset embedding ───────────────────────────────────────────────────────

def embed_asset(
    asset: str,
    tokenizer,
    model,
    device: torch.device,
    force: bool,
    batch_size: int = BATCH_SIZE,
    read_chunk: int = 50_000,
) -> int:
    """Embed all comments for one asset; return number of days written.

    Streams the source parquet in chunks of `read_chunk` rows to keep peak
    RAM under ~200 MB regardless of asset size (avoids OOM on 8 GB machines
    when DOGE has 4 M comments).
    """
    import pyarrow.parquet as pq

    out_path = SENTIMENT_DIR / f"{asset.lower()}_sentiment.parquet"
    if out_path.exists() and not force:
        log.info("%s — already done, skipping (use --force to re-embed)", asset)
        return 0

    src = PROCESSED_DIR / f"{asset}_comments.parquet"
    if not src.exists():
        log.warning("%s — no processed parquet found, skipping", asset)
        return 0

    pf = pq.ParquetFile(src)
    total_comments = pf.metadata.num_rows
    if total_comments == 0:
        log.info("%s — 0 comments, writing empty parquet", asset)
        pd.DataFrame(columns=[f"dim_{i}" for i in range(EMB_DIM)]).to_parquet(out_path)
        return 0

    log.info("%s — embedding %d comments (streaming %d rows/chunk) ...",
             asset, total_comments, read_chunk)

    # Accumulators: date string → (sum_vec, count)  — small regardless of asset size
    sums: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(EMB_DIM, dtype=np.float64))
    counts: dict[str, int] = defaultdict(int)

    processed = 0
    t0 = time.time()
    log_every_comments = max(read_chunk, total_comments // 20)  # ~5% progress

    for batch_tbl in pf.iter_batches(batch_size=read_chunk, columns=["date", "comment_text"]):
        chunk_df = batch_tbl.to_pandas()
        texts = chunk_df["comment_text"].tolist()
        dates = chunk_df["date"].tolist()
        chunk_size = len(texts)

        # Embed in model-batch_size sub-batches within this chunk
        for start in range(0, chunk_size, batch_size):
            end = min(start + batch_size, chunk_size)
            embs = _embed_batch(texts[start:end], tokenizer, model, device)

            batch_dates_arr = np.array(dates[start:end])
            unique_dates, inv = np.unique(batch_dates_arr, return_inverse=True)
            for ui, d in enumerate(unique_dates):
                mask = inv == ui
                sums[d]   += embs[mask].sum(axis=0).astype(np.float64)
                counts[d] += int(mask.sum())

        processed += chunk_size
        # Free chunk memory explicitly
        del chunk_df, texts, dates

        if processed % log_every_comments < read_chunk or processed >= total_comments:
            elapsed = time.time() - t0
            rate = processed / elapsed if elapsed > 0 else 0
            pct  = 100 * processed / total_comments
            log.info(
                "  %s  %.0f%%  %d/%d  %.0f comments/sec",
                asset, pct, processed, total_comments, rate,
            )

    # Build DataFrame: one row per day
    day_keys = sorted(sums.keys())
    means = np.stack([sums[d] / counts[d] for d in day_keys], axis=0).astype(np.float32)

    col_names = [f"dim_{i}" for i in range(EMB_DIM)]
    idx = pd.DatetimeIndex(pd.to_datetime(day_keys, utc=True), name="date")
    result = pd.DataFrame(means, index=idx, columns=col_names)
    result.to_parquet(out_path, compression="snappy")

    elapsed = time.time() - t0
    log.info(
        "%s — wrote %d day-rows  (%.0f comments/sec  elapsed %.1f min)",
        asset, len(day_keys), total_comments / elapsed, elapsed / 60,
    )
    return len(day_keys)


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="CryptoBERT sentiment embedding")
    parser.add_argument(
        "--assets", nargs="+", default=None,
        help="Assets to embed (default: all 25). E.g. --assets BTC ETH DOGE",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Re-embed even if output parquet already exists",
    )
    parser.add_argument(
        "--batch-size", type=int, default=BATCH_SIZE,
        help=f"Comments per forward pass (default {BATCH_SIZE})",
    )
    args = parser.parse_args()

    SENTIMENT_DIR.mkdir(parents=True, exist_ok=True)

    batch_size = args.batch_size

    assets = args.assets if args.assets else ALL_ASSETS
    # Normalise to uppercase
    assets = [a.upper() for a in assets]

    device = _pick_device()
    log.info("Device: %s", device)

    tokenizer, model = _load_model(device)

    t_start = time.time()
    total_days = 0
    for i, asset in enumerate(assets, 1):
        log.info("[%d/%d] Processing %s", i, len(assets), asset)
        total_days += embed_asset(asset, tokenizer, model, device, args.force, batch_size)

    elapsed = (time.time() - t_start) / 60
    log.info(
        "Done. %d assets embedded — %d total day-rows written — %.1f min",
        len(assets), total_days, elapsed,
    )

    # Summary of what was written
    written = sorted(SENTIMENT_DIR.glob("*_sentiment.parquet"))
    log.info("Sentiment parquets in %s:", SENTIMENT_DIR)
    for p in written:
        df = pd.read_parquet(p)
        log.info("  %-30s %d rows  %.1f MB", p.name, len(df), p.stat().st_size / 1e6)


if __name__ == "__main__":
    main()
