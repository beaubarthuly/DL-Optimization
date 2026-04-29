"""events_loader.py — Load and encode the manually curated events CSV.

Source file: data/events/events.csv
89 unique events, 747 rows (fan-out to all affected assets), Mar 2020 – Dec 2025.

Feature encoding (dim_events = 32):
    [0:10]   per-type occurrence flag   — 1.0 if event_type_id k occurred today, else 0.0
    [10:20]  per-type max confidence    — max(confidence_score) for type k today, else 0.0
    [20]     event count (norm)         — min(n_events, 5) / 5
    [21]     max confidence today       — max confidence across all events, else 0.0
    [22:32]  reserved zeros

Event type IDs present in the corpus: {1, 2, 3, 4, 5, 7, 8, 10}.
Types 6, 9 are reserved/absent; their feature slots remain zero.

confidence_score is stored as a feature — not used as a filter.
The TFT VSN learns whether to weight low-confidence events differently.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import torch

log = logging.getLogger(__name__)

EVENTS_CSV = Path(__file__).parent.parent.parent / "data" / "events" / "events.csv"

VALID_EVENT_TYPE_IDS = {1, 2, 3, 4, 5, 7, 8, 10}
N_EVENT_TYPES = 10       # types 1-10; indices 0-9
DIM_EVENTS = 32
MAX_EVENT_COUNT = 5      # normalisation denominator for slot [20]


def load_events(csv_path: str | Path = EVENTS_CSV) -> pd.DataFrame:
    """Read and validate events.csv.

    Returns a DataFrame with columns:
        asset, date (datetime64[ns]), event_type_id (int), event_title (str),
        source (str), confidence_score (float)

    Raises ValueError on any validation failure.
    """
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)

    # --- column presence ---
    required = {"asset", "date", "event_type_id", "event_title", "source", "confidence_score"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"events.csv missing columns: {missing}")

    # --- date parsing ---
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")

    # --- type coercion ---
    df["event_type_id"] = df["event_type_id"].astype(int)
    df["confidence_score"] = df["confidence_score"].astype(float)

    # --- value checks ---
    bad_type_ids = set(df["event_type_id"].unique()) - VALID_EVENT_TYPE_IDS
    if bad_type_ids:
        raise ValueError(f"Unknown event_type_id values: {bad_type_ids}")

    out_of_range = df[(df["confidence_score"] < 0.0) | (df["confidence_score"] > 1.0)]
    if not out_of_range.empty:
        raise ValueError(
            f"{len(out_of_range)} rows have confidence_score outside [0, 1]"
        )

    log.info(
        "events.csv loaded: %d rows, %d assets, date range %s → %s",
        len(df),
        df["asset"].nunique(),
        df["date"].min().date(),
        df["date"].max().date(),
    )
    return df


def build_feature_tensor(
    df: pd.DataFrame,
    assets: list[str],
    date_index: pd.DatetimeIndex,
) -> torch.Tensor:
    """Encode events into a float32 tensor of shape (T, N, DIM_EVENTS).

    Args:
        df:         DataFrame from load_events()
        assets:     ordered list of N asset tickers
        date_index: DatetimeIndex of T daily timestamps (the full temporal grid)

    Returns:
        Tensor of shape (T, N, 32), dtype=torch.float32.
        Days/assets with no events are all-zero rows.
    """
    T = len(date_index)
    N = len(assets)
    out = torch.zeros(T, N, DIM_EVENTS, dtype=torch.float32)

    asset_to_idx = {a: i for i, a in enumerate(assets)}
    date_to_idx = {d: i for i, d in enumerate(date_index)}

    # Pre-index: group by (asset, date) for fast lookup
    for (asset, date), group in df.groupby(["asset", "date"]):
        n_idx = asset_to_idx.get(asset)
        if n_idx is None:
            log.warning("events.csv asset %r not in universe — skipping", asset)
            continue
        t_idx = date_to_idx.get(date)
        if t_idx is None:
            continue  # date outside the modelling window — normal near boundaries

        type_ids = group["event_type_id"].values
        confidences = group["confidence_score"].values
        n_events = len(group)

        # Slots [0:10] — occurrence flag; [10:20] — per-type max confidence
        for tid, conf in zip(type_ids, confidences):
            slot = tid - 1          # type_id 1→index 0, …, 10→index 9
            out[t_idx, n_idx, slot] = 1.0
            out[t_idx, n_idx, N_EVENT_TYPES + slot] = max(
                out[t_idx, n_idx, N_EVENT_TYPES + slot].item(), conf
            )

        # Slot [20] — normalised event count
        out[t_idx, n_idx, 20] = min(n_events, MAX_EVENT_COUNT) / MAX_EVENT_COUNT

        # Slot [21] — max confidence across all events today
        out[t_idx, n_idx, 21] = float(confidences.max())

    return out


def validate(csv_path: str | Path = EVENTS_CSV, assets: list[str] | None = None) -> dict:
    """Run all validation checks and return a results dict.

    Suitable for calling from scripts/run_00_env_check.py or unit tests.
    """
    df = load_events(csv_path)

    expected_assets = set(assets) if assets else None
    results: dict = {
        "row_count": len(df),
        "row_count_ok": len(df) == 747,
        "asset_count": df["asset"].nunique(),
        "assets_present": sorted(df["asset"].unique()),
        "all_assets_present": (
            expected_assets is None or expected_assets == set(df["asset"].unique())
        ),
        "date_parse_ok": True,  # load_events() raises on failure
        "event_type_ids": sorted(df["event_type_id"].unique()),
        "event_type_ids_ok": set(df["event_type_id"].unique()) <= VALID_EVENT_TYPE_IDS,
        "confidence_scores": sorted(df["confidence_score"].unique()),
        "confidence_scores_ok": (
            df["confidence_score"].between(0.0, 1.0, inclusive="both").all()
        ),
        "date_min": str(df["date"].min().date()),
        "date_max": str(df["date"].max().date()),
    }
    results["all_ok"] = all(
        [
            results["row_count_ok"],
            results["date_parse_ok"],
            results["event_type_ids_ok"],
            results["confidence_scores_ok"],
            results["all_assets_present"],
        ]
    )
    return results


if __name__ == "__main__":
    import json

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    r = validate()
    print(json.dumps(r, indent=2))
