#!/usr/bin/env python3
"""Preprocess raw data → normalized tensors in data/processed/.

Steps:
  1. Load raw parquets from data/raw/ per asset per modality
  2. Align on daily UTC timestamps (forward-fill, zero-pad missing)
  3. Fit normalizers on train split (2020-01-01 to 2024-12-31)
  4. Write tensors to data/processed/<modality>.pt  shape: (total_steps, N, dim)
  5. Write normalizer state to data/processed/normalizers.pkl (for inference)

Output shapes:
  ohlcv.pt:      (total_steps, N,   7)  log-return features
  sentiment.pt:  (total_steps, N, 768)  CryptoBERT embeddings (zeros if absent)
  onchain.pt:    (total_steps, N,  22)  11 features + 11 mask channels
  events.pt:     (total_steps, N,  32)  events encoding
  future.pt:     (total_steps, N,   6)  calendar covariates
  returns.pt:    (total_steps, N,   1)  next-day log return (target)

Usage:
  python scripts/run_02_preprocess.py --universe prod
  python scripts/run_02_preprocess.py --universe prod --start 2020-01-01 --end 2026-04-26
"""
from __future__ import annotations

import logging
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import argparse
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────

TRAIN_END = "2024-12-31"   # normalizer fit boundary

# On-chain feature ordering (must match feature_mask.py FEATURE_NAMES)
ONCHAIN_FEATURES = [
    "f1_active_addresses",
    "f2_tx_volume_usd",
    "f3_exchange_inflow",
    "f4_exchange_outflow",
    "f5_network_growth",
    "f6_mvrv_ratio",
    "f7_nvt_ratio",
    "f9_velocity",
    "f10_supply_on_ex",
    "f11_tvl",
    "f12_dev_activity",
]
N_ONCHAIN = len(ONCHAIN_FEATURES)  # 11


# ── Helpers ────────────────────────────────────────────────────────────────────

def _to_daily_series(
    df_or_series: pd.DataFrame | pd.Series,
    date_index: pd.DatetimeIndex,
    value_col: str | None = None,
) -> pd.Series:
    """Reindex a DataFrame or Series onto date_index, forward-filling gaps."""
    if isinstance(df_or_series, pd.DataFrame):
        if value_col is None:
            raise ValueError("value_col required for DataFrame input")
        s = df_or_series[value_col]
    else:
        s = df_or_series

    # Normalize index to UTC date-only (midnight UTC)
    if s.index.tz is None:
        s.index = s.index.tz_localize("UTC")
    s.index = s.index.normalize()

    s = s.reindex(date_index).ffill()
    return s


def _robust_scale(arr: np.ndarray, train_mask: np.ndarray) -> tuple[np.ndarray, dict]:
    """Scale each feature column using median/IQR from train rows."""
    train = arr[train_mask]
    q25 = np.nanpercentile(train, 25, axis=0)
    q75 = np.nanpercentile(train, 75, axis=0)
    med = np.nanmedian(train, axis=0)
    iqr = q75 - q25
    iqr[iqr < 1e-8] = 1.0  # no divide-by-zero for constant features
    out = (arr - med) / iqr
    out = np.clip(out, -10, 10)
    return out, {"median": med, "iqr": iqr}


def _zscore(arr: np.ndarray, train_mask: np.ndarray) -> tuple[np.ndarray, dict]:
    train = arr[train_mask]
    mu = np.nanmean(train, axis=0)
    sigma = np.nanstd(train, axis=0)
    sigma[sigma < 1e-8] = 1.0
    out = (arr - mu) / sigma
    out = np.clip(out, -5, 5)
    return out, {"mean": mu, "std": sigma}


# ── OHLCV ──────────────────────────────────────────────────────────────────────

def build_ohlcv(
    assets: list[str],
    date_index: pd.DatetimeIndex,
    train_mask: np.ndarray,
    raw_dir: Path,
) -> tuple[torch.Tensor, dict]:
    """Load OHLCV parquets → (T, N, 7) float32 tensor.

    Features (all log-based, naturally ~zero-centered):
      0: log_return       = log(close_t / close_{t-1})
      1: open_gap         = log(open_t  / close_{t-1})
      2: high_return      = log(high_t  / close_{t-1})
      3: low_return       = log(low_t   / close_{t-1})
      4: log_vol_zscore   = z-score of log(volume), fit on train
      5: vwap_gap         = log(vwap_t  / close_{t-1})
      6: intraday_range   = log(high_t  / low_t)

    First row is NaN for ratio features (no prev_close) → filled with 0.
    """
    T = len(date_index)
    N = len(assets)
    arr = np.zeros((T, N, 7), dtype=np.float32)
    log_vol_raw = np.full((T, N), np.nan, dtype=np.float32)
    close_store = {}  # used by on-chain for market cap

    for i, asset in enumerate(assets):
        path = raw_dir / asset.upper() / "ohlcv.parquet"
        if not path.exists():
            log.warning("OHLCV missing for %s — using zeros", asset)
            continue

        df = pd.read_parquet(path)
        df.index = df.index.normalize()
        df = df.reindex(date_index)

        close = df["close"].values.astype(np.float32)
        close_prev = np.roll(close, 1)
        close_prev[0] = np.nan

        with np.errstate(divide="ignore", invalid="ignore"):
            arr[:, i, 0] = np.log(close / close_prev)          # log return
            arr[:, i, 1] = np.log(df["open"].values / close_prev)    # open gap
            arr[:, i, 2] = np.log(df["high"].values / close_prev)    # high
            arr[:, i, 3] = np.log(df["low"].values / close_prev)     # low
            arr[:, i, 5] = np.log(df["vwap"].values / close_prev)    # vwap gap
            high = df["high"].values.astype(np.float32)
            low  = df["low"].values.astype(np.float32)
            low_safe = np.where(low < 1e-10, 1e-10, low)
            arr[:, i, 6] = np.log(high / low_safe)                    # range

        log_vol_raw[:, i] = np.log(df["volume"].values.astype(np.float32) + 1)
        close_store[asset] = close

        # Replace NaN/Inf from first row or zero prices with 0
        for f in range(7):
            arr[:, i, f] = np.nan_to_num(arr[:, i, f], nan=0.0, posinf=0.0, neginf=0.0)

    # Volume z-score fit on train split
    log_vol_scaled, vol_stats = _zscore(log_vol_raw, train_mask)
    arr[:, :, 4] = np.nan_to_num(log_vol_scaled, nan=0.0)

    stats = {"volume": vol_stats}
    return torch.from_numpy(arr), stats, close_store


# ── Returns ────────────────────────────────────────────────────────────────────

def build_returns(close_store: dict, assets: list[str], date_index: pd.DatetimeIndex) -> torch.Tensor:
    """Next-day log returns: returns[t] = log(close[t+1] / close[t]).

    Shape: (T, N, 1). Last row is 0 (no next-day data).
    """
    T = len(date_index)
    N = len(assets)
    arr = np.zeros((T, N, 1), dtype=np.float32)

    for i, asset in enumerate(assets):
        close = close_store.get(asset)
        if close is None:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            lr = np.log(close[1:] / close[:-1])
        lr = np.nan_to_num(lr, nan=0.0, posinf=0.0, neginf=0.0)
        arr[:-1, i, 0] = lr.astype(np.float32)

    return torch.from_numpy(arr)


# ── On-chain ───────────────────────────────────────────────────────────────────

def _load_cm(asset: str, raw_dir: Path, date_index: pd.DatetimeIndex) -> pd.DataFrame:
    """Load CoinMetrics parquet → DataFrame aligned to date_index.

    Converts nullable Float64 columns to float64 so numpy ops work cleanly.
    """
    path = raw_dir / "coinmetrics" / f"{asset.lower()}_onchain_cm.parquet"
    if not path.exists():
        return pd.DataFrame(index=date_index)
    df = pd.read_parquet(path)
    df.index = pd.DatetimeIndex(df.index).normalize()
    df = df.reindex(date_index)
    # Cast nullable Float64 → float64 (NaN for pd.NA)
    for col in df.columns:
        df[col] = df[col].astype("float64")
    return df


def _load_bic(asset: str, raw_dir: Path, date_index: pd.DatetimeIndex) -> pd.DataFrame:
    path = raw_dir / "bitinfocharts" / f"{asset.lower()}_bic.parquet"
    if not path.exists():
        return pd.DataFrame(index=date_index)
    df = pd.read_parquet(path)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.normalize()
    return df.reindex(date_index)


def _load_defillama(asset: str, raw_dir: Path, date_index: pd.DatetimeIndex) -> pd.Series:
    path = raw_dir / "defillama" / f"{asset.lower()}_tvl.parquet"
    if not path.exists():
        return pd.Series(np.nan, index=date_index)
    df = pd.read_parquet(path)
    df = df.set_index("date")
    df.index = df.index.normalize()
    s = df["tvl_usd"].reindex(date_index).astype(float)
    return s


def _load_github(asset: str, raw_dir: Path, date_index: pd.DatetimeIndex) -> pd.Series:
    path = raw_dir / "github" / f"{asset.lower()}_commits.parquet"
    if not path.exists():
        return pd.Series(np.nan, index=date_index)
    df = pd.read_parquet(path)
    df = df.set_index("date")
    df.index = df.index.normalize()
    s = df["commits"].reindex(date_index).astype(float)
    return s


_DUNE_CACHE: pd.DataFrame | None = None


def _load_dune(asset: str, raw_dir: Path, date_index: pd.DatetimeIndex) -> pd.DataFrame:
    """Load Dune ERC-20 exchange flows CSV → daily (flow_in_usd, flow_out_usd) for one asset.

    The CSV has hourly rows from Dune query 7378574. We resample to daily by summing.
    Returns a DataFrame with columns flow_in_usd, flow_out_usd aligned to date_index.
    """
    global _DUNE_CACHE
    csv_path = raw_dir / "onchain" / "erc20_exchange_flows.csv"
    if not csv_path.exists():
        return pd.DataFrame(index=date_index, columns=["flow_in_usd", "flow_out_usd"])

    if _DUNE_CACHE is None:
        raw = pd.read_csv(csv_path)
        raw["flow_in_usd"]  = pd.to_numeric(raw["flow_in_usd"].replace("<nil>", np.nan),  errors="coerce")
        raw["flow_out_usd"] = pd.to_numeric(raw["flow_out_usd"].replace("<nil>", np.nan), errors="coerce")
        raw["hour"] = pd.to_datetime(raw["hour"], utc=True)
        raw["date"] = raw["hour"].dt.normalize()
        _DUNE_CACHE = raw

    subset = _DUNE_CACHE[_DUNE_CACHE["asset"].str.upper() == asset.upper()]
    if subset.empty:
        return pd.DataFrame(index=date_index, columns=["flow_in_usd", "flow_out_usd"])

    daily = subset.groupby("date")[["flow_in_usd", "flow_out_usd"]].sum(min_count=1)
    daily.index = pd.DatetimeIndex(daily.index, tz="UTC")
    return daily.reindex(date_index)


def build_onchain(
    assets: list[str],
    date_index: pd.DatetimeIndex,
    close_store: dict,
    train_mask: np.ndarray,
    raw_dir: Path,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Build on-chain tensor (T, N, 11) + mask (N, 11) → concatenated (T, N, 22).

    Applies feature mask: zero-fills NaN, concatenates mask channels.
    Normalizes raw values with robust scaler (fit on train).
    """
    from src.data.feature_mask import build_mask

    T = len(date_index)
    N = len(assets)
    raw = np.full((T, N, N_ONCHAIN), np.nan, dtype=np.float32)

    feat_idx = {name: i for i, name in enumerate(ONCHAIN_FEATURES)}

    for i, asset in enumerate(assets):
        a = asset.lower()
        cm = _load_cm(a, raw_dir, date_index)
        bic = _load_bic(a, raw_dir, date_index)
        tvl = _load_defillama(a, raw_dir, date_index)
        gh = _load_github(a, raw_dir, date_index)

        # F1: active addresses
        if "f1_AdrActCnt" in cm.columns:
            raw[:, i, feat_idx["f1_active_addresses"]] = cm["f1_AdrActCnt"].values

        # F2: tx volume USD (BIC sentbyaddress)
        if "f2" in bic.columns:
            raw[:, i, feat_idx["f2_tx_volume_usd"]] = bic["f2"].values

        # F3: exchange inflow — CoinMetrics primary, Dune fallback for ERC-20 tokens
        if "f3_FlowInExUSD" in cm.columns and not cm["f3_FlowInExUSD"].isna().all():
            raw[:, i, feat_idx["f3_exchange_inflow"]] = cm["f3_FlowInExUSD"].values
        else:
            dune = _load_dune(a, raw_dir, date_index)
            if "flow_in_usd" in dune.columns:
                raw[:, i, feat_idx["f3_exchange_inflow"]] = dune["flow_in_usd"].values.astype(np.float32)

        # F4: exchange outflow — CoinMetrics primary, Dune fallback for ERC-20 tokens
        if "f4_FlowOutExUSD" in cm.columns and not cm["f4_FlowOutExUSD"].isna().all():
            raw[:, i, feat_idx["f4_exchange_outflow"]] = cm["f4_FlowOutExUSD"].values
        else:
            dune = _load_dune(a, raw_dir, date_index)
            if "flow_out_usd" in dune.columns:
                raw[:, i, feat_idx["f4_exchange_outflow"]] = dune["flow_out_usd"].values.astype(np.float32)

        # F5: network growth (BIC newaddresses)
        if "f5" in bic.columns:
            raw[:, i, feat_idx["f5_network_growth"]] = bic["f5"].values

        # F6: MVRV ratio
        if "f6_CapMVRVCur" in cm.columns:
            raw[:, i, feat_idx["f6_mvrv_ratio"]] = cm["f6_CapMVRVCur"].values

        # F7: NVT = log(MarketCap / TxVol) = log((close × SplyCur) / F2)
        # Only where F2 and supply are available
        f2_vals = raw[:, i, feat_idx["f2_tx_volume_usd"]]
        sply = cm["f9_SplyCur"].values if "f9_SplyCur" in cm.columns else None
        close = close_store.get(asset)
        if sply is not None and close is not None:
            market_cap = close * sply
            with np.errstate(divide="ignore", invalid="ignore"):
                nvt = np.log(market_cap / np.where(f2_vals > 0, f2_vals, np.nan))
            raw[:, i, feat_idx["f7_nvt_ratio"]] = np.nan_to_num(nvt, nan=np.nan)

        # F9: velocity = log(F2 / SplyCur) where both available
        if sply is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                vel = np.log(np.where(f2_vals > 0, f2_vals, np.nan) / np.where(sply > 0, sply, np.nan))
            raw[:, i, feat_idx["f9_velocity"]] = np.nan_to_num(vel, nan=np.nan)

        # F10: supply on exchanges (SplyExNtv or cumsum reconstruction)
        if "f10_SplyExNtv" in cm.columns and not cm["f10_SplyExNtv"].isna().all():
            raw[:, i, feat_idx["f10_supply_on_ex"]] = cm["f10_SplyExNtv"].values
        else:
            # Reconstruct from cumsum of net flows
            f3 = raw[:, i, feat_idx["f3_exchange_inflow"]].copy()
            f4 = raw[:, i, feat_idx["f4_exchange_outflow"]].copy()
            valid = ~np.isnan(f3) & ~np.isnan(f4)
            if valid.any():
                net = np.where(valid, f3 - f4, 0.0)
                raw[:, i, feat_idx["f10_supply_on_ex"]] = np.cumsum(net)
                # Mark as NaN where neither F3 nor F4 was ever valid
                raw[:, i, feat_idx["f10_supply_on_ex"]] = np.where(
                    valid.cumsum() > 0, raw[:, i, feat_idx["f10_supply_on_ex"]], np.nan
                )

        # F11: TVL (DefiLlama)
        raw[:, i, feat_idx["f11_tvl"]] = tvl.values.astype(np.float32)

        # F12: developer activity (GitHub)
        raw[:, i, feat_idx["f12_dev_activity"]] = gh.values.astype(np.float32)

    # Normalize: robust scaler per feature across all assets and time
    # Reshape to (T*N, 11) for fitting, then reshape back
    flat = raw.reshape(-1, N_ONCHAIN)
    flat_train = raw[train_mask].reshape(-1, N_ONCHAIN)
    q25 = np.nanpercentile(flat_train, 25, axis=0)
    q75 = np.nanpercentile(flat_train, 75, axis=0)
    med = np.nanmedian(flat_train, axis=0)
    iqr = q75 - q25
    iqr[iqr < 1e-8] = 1.0
    flat_scaled = (flat - med) / iqr
    flat_scaled = np.clip(flat_scaled, -10, 10)
    scaled = flat_scaled.reshape(T, N, N_ONCHAIN).astype(np.float32)

    # Feature mask: build (N, 11) and apply
    mask = build_mask([a.lower() for a in assets])  # (N, 11) bool
    mask_np = mask.numpy().astype(np.float32)       # (N, 11)

    # Zero-fill NaN where feature is unavailable (mask=0) or just NaN
    for i in range(N):
        for f in range(N_ONCHAIN):
            if not mask_np[i, f]:
                scaled[:, i, f] = 0.0
            else:
                scaled[:, i, f] = np.nan_to_num(scaled[:, i, f], nan=0.0)

    # Concatenate mask channels → (T, N, 22)
    mask_broadcast = mask_np[np.newaxis, :, :]  # (1, N, 11)
    mask_broadcast = np.broadcast_to(mask_broadcast, (T, N, N_ONCHAIN))
    combined = np.concatenate([scaled, mask_broadcast], axis=-1)  # (T, N, 22)

    stats = {"median": med, "iqr": iqr}
    return torch.from_numpy(combined.astype(np.float32)), mask, stats


# ── Events ─────────────────────────────────────────────────────────────────────

def build_events(assets: list[str], date_index: pd.DatetimeIndex) -> torch.Tensor:
    from src.data.events_loader import load_events, build_feature_tensor
    try:
        df = load_events()
        # events_loader expects timezone-naive DatetimeIndex (events.csv has no tz)
        naive_index = date_index.tz_localize(None) if date_index.tz is not None else date_index
        return build_feature_tensor(df, assets, naive_index)
    except FileNotFoundError as e:
        log.warning("events.csv not found (%s) — using zeros for events", e)
        return torch.zeros(len(date_index), len(assets), 32, dtype=torch.float32)


# ── Future covariates ──────────────────────────────────────────────────────────

def build_future(date_index: pd.DatetimeIndex, N: int) -> torch.Tensor:
    """Calendar features broadcast across all N assets. Shape: (T, N, 6)."""
    T = len(date_index)
    feat = np.zeros((T, 6), dtype=np.float32)

    for t, dt in enumerate(date_index):
        dow = dt.dayofweek                          # 0=Mon
        feat[t, 0] = dow / 6.0                      # day of week [0,1]
        feat[t, 1] = (dt.day - 1) / 30.0            # day of month [0,1]
        feat[t, 2] = (dt.month - 1) / 11.0          # month [0,1]
        feat[t, 3] = float(dow >= 5)                 # is_weekend
        feat[t, 4] = (dt.isocalendar()[1] - 1) / 52.0  # week of year [0,1]
        feat[t, 5] = (dt.quarter - 1) / 3.0         # quarter [0,1]

    # Broadcast to (T, N, 6)
    feat_broadcast = np.broadcast_to(feat[:, np.newaxis, :], (T, N, 6))
    return torch.from_numpy(feat_broadcast.copy())


# ── Sentiment ──────────────────────────────────────────────────────────────────

def build_sentiment(assets: list[str], date_index: pd.DatetimeIndex, raw_dir: Path) -> torch.Tensor:
    """Load pre-computed CryptoBERT embeddings. Returns zeros if not available."""
    T = len(date_index)
    N = len(assets)
    out = torch.zeros(T, N, 768, dtype=torch.float32)

    missing = []
    for i, asset in enumerate(assets):
        # Look for data/raw/sentiment/{ASSET}_sentiment.parquet or .pt
        for suffix, loader in [
            (f"{asset.upper()}_sentiment.pt", "pt"),
            (f"{asset.lower()}_sentiment.parquet", "parquet"),
        ]:
            path = raw_dir / "sentiment" / suffix
            if path.exists():
                if loader == "pt":
                    t = torch.load(path, map_location="cpu", weights_only=True)
                    # Expect (T, 768) or (T_subset, 768)
                    if t.shape[0] == T:
                        out[:, i, :] = t.float()
                    else:
                        out[-t.shape[0]:, i, :] = t.float()
                else:
                    df = pd.read_parquet(path)
                    # Expect index=date, columns=dim_0..dim_767
                    df.index = pd.DatetimeIndex(df.index).normalize()
                    df = df.reindex(date_index).fillna(0.0)
                    out[:, i, :] = torch.from_numpy(df.values[:, :768].astype(np.float32))
                break
        else:
            missing.append(asset)

    if missing:
        log.warning("Sentiment embeddings missing for %d assets: %s → zeros", len(missing), missing[:5])

    return out


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess raw data → tensors")
    parser.add_argument("--universe", default="prod")
    parser.add_argument("--compute", default="single_gpu")
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2026-04-26")
    parser.add_argument("--force", action="store_true", help="Re-run even if outputs exist")
    args = parser.parse_args()

    cfg = OmegaConf.merge(
        OmegaConf.load(ROOT / "configs" / "default.yaml"),
        OmegaConf.load(ROOT / "configs" / "model.yaml"),
        OmegaConf.load(ROOT / "configs" / "data.yaml"),
        OmegaConf.load(ROOT / "configs" / f"universe/{args.universe}.yaml"),
        OmegaConf.load(ROOT / "configs" / f"compute/{args.compute}.yaml"),
    )

    processed_dir = ROOT / cfg.paths.data_processed
    processed_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = ROOT / "data" / "raw"

    # Check if outputs already exist
    outputs = ["ohlcv.pt", "sentiment.pt", "onchain.pt", "events.pt", "future.pt", "returns.pt"]
    if not args.force and all((processed_dir / f).exists() for f in outputs):
        log.info("All processed tensors already exist. Use --force to re-run.")
        return

    # Master date index
    date_index = pd.date_range(args.start, args.end, freq="D", tz="UTC")
    T = len(date_index)
    train_mask = np.array(date_index <= pd.Timestamp(TRAIN_END, tz="UTC"))

    assets = [str(a) for a in cfg.assets]  # preserve original case for path lookups
    N = len(assets)
    log.info(
        "Preprocessing: %s universe (%d assets) | %s → %s (%d days)",
        args.universe, N, args.start, args.end, T,
    )

    normalizers: dict = {}

    # ── OHLCV ────────────────────────────────────────────────────────────────
    log.info("Building OHLCV tensor (%d, %d, 7) ...", T, N)
    ohlcv_t, ohlcv_stats, close_store = build_ohlcv(assets, date_index, train_mask, raw_dir)
    normalizers["ohlcv"] = ohlcv_stats
    log.info("  OHLCV: %s, range [%.3f, %.3f]", tuple(ohlcv_t.shape), ohlcv_t.min(), ohlcv_t.max())

    # ── Returns ──────────────────────────────────────────────────────────────
    log.info("Building returns tensor (%d, %d, 1) ...", T, N)
    returns_t = build_returns(close_store, assets, date_index)
    log.info("  Returns: %s, mean=%.5f", tuple(returns_t.shape), returns_t[:-1].mean())

    # ── On-chain ─────────────────────────────────────────────────────────────
    log.info("Building on-chain tensor (%d, %d, 22) ...", T, N)
    onchain_t, onchain_mask, onchain_stats = build_onchain(
        assets, date_index, close_store, train_mask, raw_dir
    )
    normalizers["onchain"] = onchain_stats
    # Count available features per asset
    n_avail = onchain_mask.float().sum(dim=1)
    log.info(
        "  On-chain: %s | fill rate %.0f%% (%d/%d feature-slots)",
        tuple(onchain_t.shape),
        100 * onchain_mask.float().mean(),
        onchain_mask.sum(),
        N * N_ONCHAIN,
    )

    # ── Events ───────────────────────────────────────────────────────────────
    log.info("Building events tensor (%d, %d, 32) ...", T, N)
    events_t = build_events(assets, date_index)  # assets in universe case (uppercase)
    nonzero_days = (events_t.abs().sum(dim=-1) > 0).sum()
    log.info("  Events: %s | %d non-zero (asset, day) pairs", tuple(events_t.shape), nonzero_days)

    # ── Future covariates ────────────────────────────────────────────────────
    log.info("Building future covariates tensor (%d, %d, 6) ...", T, N)
    future_t = build_future(date_index, N)
    log.info("  Future: %s", tuple(future_t.shape))

    # ── Sentiment ────────────────────────────────────────────────────────────
    log.info("Building sentiment tensor (%d, %d, 768) ...", T, N)
    sentiment_t = build_sentiment(assets, date_index, raw_dir)
    nonzero_sent = (sentiment_t.abs().sum(dim=-1) > 0).sum()
    log.info(
        "  Sentiment: %s | %d non-zero (asset, day) pairs",
        tuple(sentiment_t.shape), nonzero_sent,
    )

    # ── Save ─────────────────────────────────────────────────────────────────
    log.info("Saving tensors to %s ...", processed_dir)
    torch.save(ohlcv_t,      processed_dir / "ohlcv.pt")
    torch.save(sentiment_t,  processed_dir / "sentiment.pt")
    torch.save(onchain_t,    processed_dir / "onchain.pt")
    torch.save(events_t,     processed_dir / "events.pt")
    torch.save(future_t,     processed_dir / "future.pt")
    torch.save(returns_t,    processed_dir / "returns.pt")

    # Save normalizer state for inference
    norm_path = processed_dir / "normalizers.pkl"
    with open(norm_path, "wb") as f:
        pickle.dump(normalizers, f)

    # Save date index for reproducibility
    pd.Series(date_index, name="date").to_frame().to_parquet(processed_dir / "date_index.parquet")

    log.info("Done. Outputs:")
    for name in outputs:
        t = torch.load(processed_dir / name, weights_only=True)
        log.info("  %-20s %s  %.2fMB", name, tuple(t.shape), t.nbytes / 1e6)


if __name__ == "__main__":
    main()
