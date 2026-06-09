# Data Directory — What Exists, What to Fetch, What to Regenerate

**Universe:** N=25 assets | **Window:** 2020-01-01 → 2026-04-26 | **Budget:** $0

---

## What Is (and Is Not) in This Repository

| Path | In Git | Size | Notes |
|------|--------|------|-------|
| `data/raw/<TICKER>/ohlcv.parquet` | ✅ Yes | ~5 KB each | Per-asset OHLCV from Binance/Kraken |
| `data/raw/sentiment/` | ✅ Yes | ~1.1 MB | PAXG + XAUT fallback parquets (low-volume assets) |
| `data/raw/coinmetrics/` | ✅ Yes | ~1.2 MB | Per-asset on-chain CoinMetrics community data |
| `data/raw/defillama/` | ✅ Yes | ~236 KB | TVL parquets for DeFi assets |
| `data/raw/github/` | ✅ Yes | ~276 KB | Commit-count parquets per asset |
| `data/raw/bitinfocharts/` | ✅ Yes | ~232 KB | F2 (sent-by-address) + F5 (new-address) for BTC/ETH/DOGE/LTC/XRP |
| `data/raw/onchain/erc20_exchange_flows.csv` | ✅ Yes | ~236 KB | Dune export of ERC-20 CEX flows |
| `data/coinmetrics/` | ✅ Yes | ~356 KB | API catalog + coverage matrix |
| `data/events/events.csv` | ✅ Yes | small | CoinMarketCal event log |
| `data/coinmetrics/events/events_final.csv` | ✅ Yes | small | Cleaned event log |
| `data/processed/ohlcv.pt` | ✅ Yes | ~1.5 MB | Normalised OHLCV tensor `(B,N,T,5)` |
| `data/processed/onchain.pt` | ✅ Yes | ~4.8 MB | Normalised on-chain tensor |
| `data/processed/events.pt` | ✅ Yes | ~7.0 MB | Event proximity + type-embedding tensor |
| `data/processed/future.pt` | ✅ Yes | ~1.3 MB | Forward-return targets |
| `data/processed/returns.pt` | ✅ Yes | ~228 KB | Daily return matrix for CVaR scenarios |
| `data/processed/adj_matrices.pt` | ✅ Yes | ~16 KB | 4-type adjacency matrices `(E,N,N)` |
| `data/processed/date_index.parquet` | ✅ Yes | ~24 KB | Timestamp index for all tensors |
| `data/processed/normalizers.pkl` | ✅ Yes | ~4 KB | Sklearn scaler objects (needed at inference) |
| **`data/processed/sentiment.pt`** | ✅ **Git LFS** | **169 MB** | CryptoBERT embeddings `(T_total,N,768)` |
| `data/raw/reddit/` | ❌ **Excluded** | **3.2 GB** | Raw Pushshift + Arctic Shift Reddit dumps |

---

## Critical: What to Transfer Manually

The Reddit raw dump (`data/raw/reddit/`) is 3.2 GB and cannot go through GitHub.
Transfer it to the new machine before running `run_02_preprocess.py`:

```bash
# From the old machine (replace paths/host as needed):
rsync -avz --progress /path/to/DL-Optimization/data/raw/reddit/ \
    user@newmachine:/path/to/DL-Optimization/data/raw/reddit/
```

If you have already transferred `data/processed/sentiment.pt` via Git LFS (it is
in the repo), you do **not** need the Reddit dump to retrain — the CryptoBERT
embeddings are pre-computed and committed. You only need the raw Reddit dump if
you want to re-embed from scratch (e.g., to extend the training window past 2026-04-26).

---

## API Keys Needed on the New Machine

Copy `.env.example` → `.env` and fill in:

| Key | Required for | Where to get |
|-----|-------------|--------------|
| `COINMARKETCAL_API_KEY` | Events modality (run_01) | coinmarketcal.com/en/developer |
| `GITHUB_TOKEN` | Developer-activity features | github.com/settings/tokens (no scopes) |
| `DUNE_API_KEY` | ERC-20 exchange flows | dune.com/settings/api (free tier) |
| `REDDIT_CLIENT_ID/SECRET` | Reddit fallback only | reddit.com/prefs/apps (optional) |

No key is needed for: CoinMetrics Community, Binance REST, Kraken CSV, DefiLlama, BitInfoCharts, Arctic Shift Reddit.

**Binance geo-block note:** `api.binance.com` was geo-blocked from the previous
machine. The new machine should be able to reach it directly. If not, use a VPN
or the Binance US endpoint before running `run_01_fetch_ohlcv.py`.

---

## Data Modality Map

| Modality | Files | Script | Source |
|----------|-------|--------|--------|
| **M1 OHLCV** | `data/raw/<TICKER>/ohlcv.parquet` | `run_01_fetch_ohlcv.py` | Binance klines (XAUT → Kraken CSV) |
| **M2 Sentiment** | `data/processed/sentiment.pt` (LFS) | `run_01b_embed_sentiment.py` | CryptoBERT on Reddit dump |
| **M3 On-chain** | `data/raw/coinmetrics/`, `data/raw/bitinfocharts/`, `data/raw/onchain/` | `run_01_fetch_onchain.py` | CoinMetrics Community + BitInfoCharts scraper + Dune |
| **M4 Events** | `data/events/events.csv` | `run_01_fetch_data.py` | CoinMarketCal API |

---

## How to Resume on the New Machine

```bash
# 1. Clone and pull LFS objects (sentiment.pt = 169 MB download)
git clone https://github.com/beaubarthuly/DL-Optimization.git
cd DL-Optimization
git lfs pull

# 2. Install dependencies
conda env create -f environment.yml && conda activate mdca
# or: pip install -e ".[dev]"

# 3. Copy your .env
cp .env.example .env
# Fill in COINMARKETCAL_API_KEY, GITHUB_TOKEN, DUNE_API_KEY

# 4. Verify environment
python scripts/run_00_env_check.py

# 5. Transfer the Reddit raw dump manually (see above), then:
#    OR skip straight to training if you only need processed data

# 6. If you need to re-fetch any raw data:
python scripts/run_01_fetch_ohlcv.py --universe prod
python scripts/run_01_fetch_onchain.py --universe prod
python scripts/run_01_fetch_data.py --universe prod       # events

# 7. Preprocess (skip if data/processed/*.pt already downloaded via LFS)
python scripts/run_02_preprocess.py --universe prod
python scripts/run_03_build_graph.py --universe prod

# 8. Train (3 stages)
bash scripts/run_all.sh --from-step 04 --universe prod --compute single_gpu
```

---

## Processed Tensor Shapes

All tensors use the same time axis indexed by `data/processed/date_index.parquet`.

| File | Shape | Dtype | Description |
|------|-------|-------|-------------|
| `ohlcv.pt` | `(T, N, 5)` | float32 | Log-return OHLCV, z-scored volume |
| `sentiment.pt` | `(T, N, 768)` | float32 | CryptoBERT embeddings (768-dim) |
| `onchain.pt` | `(T, N, F_oc)` | float32 | Robust-scaled on-chain features |
| `events.pt` | `(T, N, F_ev)` | float32 | Event proximity float + type embedding |
| `future.pt` | `(T, N, tau)` | float32 | Forward log-returns (tau=24h horizon) |
| `returns.pt` | `(T, N)` | float32 | Daily returns for CVaR scenario matrix |
| `adj_matrices.pt` | `(E, N, N)` | float32 | Adjacency: sector, protocol_dep, correlation, liquidity |
| `normalizers.pkl` | — | pickle | Sklearn scalers; required for inference |

`T` = total hourly timesteps across training window. `N` = 25. See `configs/data.yaml` for split boundaries.

---

## Known Data Caveats

- **DAI depeg (March 2023):** Do NOT exclude this from the training window — it is a critical CVaR training signal.
- **CryptoBERT must run offline:** `sentiment.pt` was produced by running CryptoBERT on GPU over the Reddit dump. It is committed to the repo via Git LFS; you do not need to re-embed unless extending the training window.
- **XAUT not on Binance:** Uses Kraken CSV bulk download. See `run_01_fetch_ohlcv.py`.
- **Correlation edges:** `adj_matrices.pt` was computed from training data. Re-run `run_03_build_graph.py` after adding new assets.
- **BitInfoCharts parser:** HTML format changed in 2025; the parser fix is in `scripts/bitinfocharts_scraper.py` (uses `new Date("YYYY/MM/DD")` format).
- **CM TxTfrValAdjUSD / AdrNewCnt:** Still 403 on CoinMetrics community tier. BitInfoCharts is the authoritative source for F2/F5.
