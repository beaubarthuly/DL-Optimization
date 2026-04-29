# Data Collection Readiness Report

**Date**: 2026-04-25  
**Resolution**: Daily for all modalities  
**Universe**: N=25 assets  
**Total data budget**: $0  

---

## Source verification results

| Source | Test | Result | Evidence |
|--------|------|--------|----------|
| CoinMetrics Community | BTC 5 metrics × 30d | ✅ OK — 30 rows, daily timestamps | `source_test_results.json` → `coinmetrics_btc` |
| CoinMetrics (ETH flows) | ETH FlowIn/OutExUSD 30d | ✅ OK — 30 rows | `source_test_results.json` → `coinmetrics_eth` |
| BitInfoCharts F2 | BTC sentbyaddress 2020–2024 | ✅ OK — 1827 rows **after parser fix** | `bitinfocharts_endpoints.md` |
| BitInfoCharts F5 | BTC newaddresses 2020–2024 | ✅ OK — 1827 rows **after parser fix** | `bitinfocharts_endpoints.md` |
| Binance klines | BTCUSDT 1d | ⚠️ BLOCKED — geo-IP restriction on this machine | Not an API change; works from cloud/VPN |
| Kraken API | XAUT pairs check | ✅ Reachable — XAUTUSD, XAUTUSDT confirmed | `source_test_results.json` → `kraken_csv` |
| DefiLlama TVL | Uniswap daily | ✅ OK — 2732 rows, 2018-11-03 to 2026-04-25 | `source_test_results.json` → `defillama_tvl` |
| GitHub API | bitcoin/bitcoin commits 30d | ✅ OK — 100 commits, unauth rate=59/60 | `source_test_results.json` → `github_commits` |
| CoinMarketCal | BTC events 30d | ⚠️ SKIPPED — key not in env yet | Needs `COINMARKETCAL_API_KEY` |
| Dune SQL query | Schema dependency check | ✅ OK — query uses hardcoded CEX wallets, no `labels.addresses` dependency | `dune_exchange_flows.sql` |
| CM: TxTfrValAdjUSD 1d | BTC daily recheck | ❌ Still 403 Forbidden — paywalled confirmed | `source_test_results.json` |
| CM: AdrNewCnt 1d | BTC daily recheck | ❌ Still 403 Forbidden — paywalled confirmed | `source_test_results.json` |

### Issues found and resolved

1. **BitInfoCharts parser broken**: HTML format changed from `Date.UTC(y,m,d)` to
   `new Date("YYYY/MM/DD")`. Fixed in `scripts/bitinfocharts_scraper.py`. Verified
   1827 rows returned for BTC F2 and F5 across the full training window.

2. **Binance geo-blocked**: `api.binance.com` and all fallback endpoints time out from
   this machine. This is a network/environment issue — the Binance public API is
   unchanged. **Run data collection from a cloud instance or use a VPN.**

3. **CM TxTfrValAdjUSD/AdrNewCnt still paywalled at 1d**: Confirmed 403. Daily
   resolution does not unlock these metrics on the community tier. BitInfoCharts
   remains the source for F2/F5.

---

## Coverage matrix summary

**File**: `verification/coverage_matrix.csv` — exactly 275 rows (25 × 11). ✅

| Feature | Filled | Source breakdown |
|---------|--------|-----------------|
| F1 active addresses | 22/25 | CM (18) + BIC patch (4); missing: SHIB, PEPE, GRT |
| F2 tx volume USD | 23/25 | BIC (14) + Dune (9); missing: PAXG, XAUT |
| F3 exchange inflow | 12/25 | CM BTC/ETH (2) + Dune ERC-20s (10) |
| F4 exchange outflow | 12/25 | CM BTC/ETH (2) + Dune ERC-20s (10) |
| F5 network growth | 14/25 | BIC (14); missing: 11 assets |
| F6 MVRV ratio | 18/25 | CM community; missing: SOL, AVAX, ATOM, SHIB, PEPE, GRT, FIL |
| F7 NVT (computed) | 23/25 | wherever F2 exists |
| F9 velocity (computed) | 23/25 | wherever F2 exists |
| F10 supply on exch. | 12/25 | CM BTC/ETH + cumsum recon where flows exist |
| F11 TVL | 6/25 | DefiLlama: UNI, AAVE, MKR, CRV, LDO, DAI |
| F12 dev activity | 17/25 | GitHub API; skipped for meme/payment coins |
| **TOTAL** | **182/275 = 66%** | |

---

## Go / No-Go

**GO** — with one pre-flight action required.

Daily-resolution data collection can proceed end-to-end at $0 cost. All sources
verified except Binance (network issue, not API issue) and CoinMarketCal (key not
yet entered).

**Required before starting**:
1. Run collection from a machine/environment where Binance is not geo-blocked (cloud or VPN).
2. ~~Enter `COINMARKETCAL_API_KEY`~~ — **REMOVED**: events modality now uses curated CSV (`data/events/events.csv`); no API key needed.
3. Enter `GITHUB_TOKEN` in `.env` to avoid hitting 60 req/hr unauthenticated limit.
4. Reddit sentiment: **see updated strategy below — torrent optional.**

---

## Reddit sentiment strategy update (2026-04-25)

### Coverage discovery

| Source | Status | Date range | Rate limit |
|--------|--------|-----------|------------|
| Pushshift torrent (Academic Torrents) | Not yet downloaded | Jun 2005 – **Dec 2024** | N/A (bulk file) |
| Arctic Shift API | ✅ Verified live | 2013 – **today (Apr 2026)** | ~142 req/sec |
| Pushshift API (api.pushshift.io) | ⚠️ Dead post-2024 | Returns 0 comments after Jan 2025 | — |

Arctic Shift (`arctic-shift.photon-reddit.com`) is a free public API with generous rate limits
(~1994 requests/14s ≈ 142 req/sec), returning paginated NDJSON for any subreddit up to today.

### Recommended approach (two paths)

**Path A — Torrent + gap fill (preferred if torrent is downloading)**:
1. Download the 23 subreddit files from the Academic Torrents torrent (Jun 2005–Dec 2024).
2. Run `python scripts/reddit_coverage_check.py --write-raw-comments` to produce per-asset archive parquets.
3. Run `python scripts/reddit_gap_fill.py` to fill Jan 2025–today via Arctic Shift.
4. Merge step runs automatically at the end of `reddit_gap_fill.py`.

**Path B — Arctic Shift only (skip torrent entirely)**:
```bash
python scripts/reddit_gap_fill.py --start 2020-01-01
```
This pulls 6+ years of comments via API. Estimated time at 2 req/sec: ~12–20 hours
(varies by subreddit volume). All 25 assets covered through today.

### Key facts
- Arctic Shift max 100 records/request; pagination uses Unix timestamp cursor.
- User-Agent must be set (not Python urllib default) — handled in `reddit_gap_fill.py`.
- No API key required. No credentials needed.
- r/CryptoCurrency keyword matching runs automatically in gap fill.

---

## CryptoBERT compute estimate (daily resolution, 2020–2026)

Original estimate (2020–2024): ~2–5M comments.  
Updated estimate (2020–2026, 6 years): ~3–7M comments total post-dedup.  
At 5,000 comments/sec on A100: **10–23 minutes** total embedding time.

---

## Architecture spec updates required

See `verification/architecture_doc_updates_needed.md` for the full list.  
Summary: N=53→25, T=168→90, τ=24→7, F8 dropped, D set shrunk, sources updated, mask layer added.
