# On-Chain Feature Decision Document

**Date**: 2026-04-25  
**Status**: Authoritative — supersedes §4 of data_collection.pdf  
**Resolution**: Daily for ALL features. Universe: N=25 assets. Total data budget: $0.

---

## Resolution change (hourly → daily)

All free sources provide daily granularity for on-chain metrics. The TFT receives
daily values; forward-filling to sub-daily bins is removed. This is consistent with
the original TFT paper's experiments and reduces CryptoBERT compute by ~24×.

Exception: F3/F4 for the 9 ERC-20 tokens via Dune can be aggregated hourly if needed.

---

## Feature registry (11 features; F8 dropped)

| F# | Name | Status | Source | Frequency |
|----|------|--------|--------|-----------|
| F1 | Active addresses | **IN** | CoinMetrics (`AdrActCnt`) + BIC patch | Daily |
| F2 | Transaction volume USD | **IN** | BitInfoCharts (`sentbyaddress`) + Dune | Daily |
| F3 | Exchange inflow | **IN** | CM (`FlowInExUSD`) BTC/ETH; Dune ERC-20s | Daily |
| F4 | Exchange outflow | **IN** | CM (`FlowOutExUSD`) BTC/ETH; Dune ERC-20s | Daily |
| F5 | Network growth | **IN** | BitInfoCharts (`newaddresses`) | Daily |
| F6 | MVRV ratio | **IN** | CoinMetrics (`CapMVRVCur`) | Daily |
| F7 | NVT ratio | **IN (computed)** | `CapMrktCurUSD` / F2 | Daily |
| F8 | Mean coin age | **DROPPED** | UTXO-only; ill-defined for 23/25 assets | — |
| F9 | Velocity | **IN (computed)** | F2 / `SplyCur` (SplyCur from CM) | Daily |
| F10 | Supply on exchanges | **IN (reconstructed)** | CM `SplyExNtv` BTC/ETH; cumsum(F3−F4) others | Daily |
| F11 | TVL | **IN** | DefiLlama (DeFi assets only) | Daily |
| F12 | Developer activity | **IN** | GitHub API commit count | Daily |

**F8 drop rationale**: Mean coin age is a UTXO-native concept with no account-model
analogue. Zero-filling 23/25 assets feeds the model a mostly-noise channel. Dropped.
`dim_onchain` updated: 12 → 11.

**F9 note**: Velocity = F2 / SplyCur. Both pulled separately; SplyCur from CoinMetrics
community, F2 from BitInfoCharts/Dune. Masked where F2 is unavailable.

**F10 note**: Reconstructed as `cumsum(F3 - F4)` from day-0 baseline of zero. The
unknown absolute intercept is absorbed by a per-asset learned bias in the model.

---

## Per-(asset, feature) source matrix

Legend: `CM`=CoinMetrics community, `Dune`=Dune SQL, `BIC`=BitInfoCharts,
`GH`=GitHub API, `DFL`=DefiLlama, `comp`=computed, `recon`=cumsum reconstructed, `mask`=zero+masked

| Asset | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F9 | F10 | F11 | F12 |
|-------|----|----|----|----|----|----|----|----|-----|-----|-----|
| BTC | CM | BIC | CM | CM | BIC | CM | comp | comp | CM | — | GH |
| ETH | CM | BIC | CM | CM | BIC | CM | comp | comp | CM | — | GH |
| SOL | BIC | BIC | mask | mask | BIC | mask | comp | comp | mask | — | GH |
| ADA | CM | BIC | mask | mask | BIC | CM | comp | comp | mask | — | GH |
| AVAX | BIC | BIC | mask | mask | BIC | mask | comp | comp | mask | — | GH |
| DOT | CM | BIC | mask | mask | BIC | CM | comp | comp | mask | — | GH |
| ATOM | BIC | BIC | mask | mask | BIC | mask | comp | comp | mask | — | GH |
| DOGE | CM | BIC | mask | mask | BIC | CM | comp | comp | mask | — | mask |
| SHIB | mask | Dune | Dune | Dune | mask | mask | mask | mask | recon | — | mask |
| PEPE | mask | Dune | Dune | Dune | mask | mask | mask | mask | recon | — | mask |
| UNI | CM | Dune | Dune | Dune | mask | CM | comp | comp | recon | DFL | GH |
| AAVE | CM | Dune | Dune | Dune | mask | CM | comp | comp | recon | DFL | GH |
| MKR | CM | Dune | Dune | Dune | mask | CM | comp | comp | recon | DFL | GH |
| CRV | CM | Dune | Dune | Dune | mask | CM | comp | comp | recon | DFL | GH |
| LDO | CM | Dune | Dune | Dune | mask | CM | comp | comp | recon | DFL | GH |
| LINK | CM | Dune | Dune | Dune | mask | CM | comp | comp | recon | — | GH |
| GRT | mask | Dune | Dune | Dune | mask | mask | mask | mask | recon | — | GH |
| FIL | mask | BIC | mask | mask | BIC | mask | comp | comp | mask | — | GH |
| XRP | CM | BIC | mask | mask | BIC | CM | comp | comp | mask | — | mask |
| LTC | CM | BIC | mask | mask | BIC | CM | comp | comp | mask | — | mask |
| XLM | CM | BIC | mask | mask | BIC | CM | comp | comp | mask | — | mask |
| BNB | CM | BIC | mask | mask | BIC | CM | comp | comp | mask | — | GH |
| PAXG | CM | mask | mask | mask | mask | CM | mask | mask | mask | — | mask |
| XAUT | mask | mask | mask | mask | mask | mask | mask | mask | mask | — | mask |
| DAI | CM | Dune | Dune | Dune | mask | CM | comp | comp | recon | DFL | GH |

---

## dim_inputs update

`dim_inputs = [7, 768, 11, 32]`  (on-chain: 12→11, F8 removed)  
`configs/model.yaml` → `dim_onchain: 11`

---

## Asset information asymmetry

BTC, ETH, and the 9 ERC-20 tokens have materially fuller coverage than non-EVM L1s.
XAUT is the weakest (OHLCV only in practice). Ablation studies should compare
EVM-only vs full-universe to verify allocations are not confounded by signal density.

---

## Data pipeline order ($0 plan)

Recommended collection sequence based on speed and dependencies:

1. **OHLCV** (Binance daily klines + Kraken CSV for XAUT) — fastest, validates universe,
   creates the temporal index all other modalities align to.

2. **CoinMetrics Community** — free, scriptable, ~1 min for full 5-year backfill of
   all available metrics across 18 assets. Run `scripts/coinmetrics_client.py`.

3. **BitInfoCharts scraping** — slower due to 2.5s polite delay. ~14 assets × 2 metrics
   × 2.5s ≈ 70s total. Run `scripts/bitinfocharts_scraper.py`.

4. **Dune SQL** — one-shot: paste `scripts/dune_exchange_flows.sql` into dune.com,
   run, export CSV → `data/raw/dune/erc20_exchange_flows.csv`. ~5–10 min query time.
   Alternatively programmatic via `DUNE_API_KEY`.

5. **DefiLlama TVL** — 5 DeFi assets, instant API calls, free.

6. **GitHub commit counts** — 17 assets, rate-limited to 5000 RPH with token.
   Mechanical; ~minutes with `GITHUB_TOKEN`.

7. **CoinMarketCal events** — requires `COINMARKETCAL_API_KEY` (free registration).

8. **Reddit torrent + CryptoBERT** — longest step. Start torrent immediately (days
   to download). CryptoBERT embedding runs offline on GPU after download. Now 1/24th
   the compute vs hourly spec since bins are daily.

---

## Pushshift archive status (2026-04-25)

- Official Pushshift archive ends **December 2024**. No confirmed update past that.
- Arctic Shift (academictorrents.com alternative) may have partial 2025 data but
  coverage is inconsistent. Do not rely on it for training data.
- Training window is bounded by **January 2020 – December 2024** (5 years).
- Reddit data cutoff is not a blocker: the 2024 BTC ETF approval and halving are
  within the window, which is the most recent major catalyst in the spec.
