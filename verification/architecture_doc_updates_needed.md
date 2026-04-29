# Architecture PDF — Updates Needed

**File**: `docs/architecture_plan.pdf` / `docs/architecture_plan.tex`  
**Do NOT edit the PDF directly** — update the `.tex` source and recompile.  
**Status**: Implementation now diverges from spec on the items below.

---

## 1. Asset universe: N=53 → N=25

**Scope**: pervasive — affects notation table, module shapes, sector reasoning.

- **§1 / notation table**: Change `N = 53` to `N = 25`.
- **§1**: Remove the "48 crypto + 2 gold + 3 stablecoin" breakdown. Replace with:
  "22 crypto + 2 gold (PAXG, XAUT) + 1 stablecoin (DAI)".
  EURS and EURT were dropped (no Reddit volume, minimal signal). See data_collection.pdf §1.3.
- **Module 6 (QP)**: Decision variable `w ∈ R^N` footnotes should read N=25.
- **Module 6 sector caps**: The sector reasoning was written for a 53-asset universe.
  With N=25 the sector concentrations are different — verify sector cap constants C4 are
  still sensible given actual sector sizes (e.g., DeFi is 5/25=20% of universe).
- **SAB comment** (already fixed in code): "N=25–53" → "N=25".

---

## 2. Resolution: hourly → daily

**Scope**: T, τ, and any per-hour language throughout.

- **§2 (TFT)**: T=168 hours → T=90 days. τ=24 hours → τ=7 days.
  Update all equations that reference hourly binning.
- **§3 (Sentiment)**: "per (asset, hour) bins" → "per (asset, day) bins".
  Eq. 4 denominator `|C_{i,t}|` remains correct (mean-pool), granularity changes.
- **§4 (On-chain)**: "hourly resolution" references in feature table → "daily".
  Forward-fill note (§4.6 of data_collection.pdf) is now the primary alignment strategy.
- **§6 (SNGP)**: No hourly references found — likely OK.
- **§8 (Training)**: Any per-step timing estimates based on hourly data will change.
  Daily T=90, τ=7 means sequence length is 97 vs 192 (hourly T+τ=192). Faster.

---

## 3. On-chain feature set: 12 → 11 features (F8 dropped)

- **§4 (data spec companion)**: Remove F8 (mean coin age) from the feature table.
  Add note: "F8 is a UTXO-native concept with no account-model analogue for 23/25
  assets; dropped from universal feature set."
- **Module 1 dim_inputs**: `dim_inputs[2] = 12` → `11`.
- **§2.1 eq 5**: `x_t^(3) ∈ R^12` → `x_t^(3) ∈ R^11`.

---

## 4. Defensive asset set D

- **§7.3 (constraint C5)**: `D = {PAXG, XAUT, DAI, EURS, EURT}` → `D = {PAXG, XAUT, DAI}`.
  EURS and EURT are not in the training universe.

---

## 5. CVaR scenario count S=500 at daily resolution

- **§7 (QP / CVaR)**: S=500 historical scenarios was sized for hourly data.
  At daily resolution, 5 years = 1826 days. S=500 scenarios is still reasonable
  (≈27% of history). No change strictly required, but the spec note should clarify
  the scenario sampling is from the daily return distribution, not hourly.

---

## 6. Data source references (§4 companion doc)

- Remove Santiment and Glassnode references entirely. Replace with:
  - CoinMetrics Community API (free) for F1, F3/F4 (BTC/ETH), F6, SplyCur
  - BitInfoCharts scraping for F2, F5
  - Dune Analytics SQL for F3/F4 on 9 ERC-20 tokens
  - All at daily resolution; $0 total cost
- Budget table: "$84 total" → "$0 total".

---

## 7. Feature availability mask (new — not in current spec)

The implementation adds a binary mask tensor `M ∈ {0,1}^{N×11}` to handle missing
on-chain features per asset (66% fill rate). This is not in the architecture spec.
Consider adding a brief note in §2 (TFT inputs) or §4 (data): "Missing on-chain
features are zero-filled; a binary mask channel is concatenated, making effective
`dim_onchain = 22` (11 features + 11 mask bits). The VSN learns to down-weight
masked channels."

---

## 8. Events modality: CoinMarketCal API dropped; manually curated corpus

- **§5 (Events modality) / data_collection.pdf**: Remove CoinMarketCal API dependency.
  The events corpus is now a **manually curated CSV** (`data/events/events.csv`).
  Key facts to reflect in the spec:
  - 89 unique events, 747 rows after fan-out to all affected assets.
  - Spans **March 2020 – December 2025** (covers full training + evaluation window).
  - 6 columns: `asset`, `date` (ISO 8601), `event_type_id` (int ∈ {1,2,3,4,5,7,8,10}),
    `event_title` (str), `source` (URL), `confidence_score` (float ∈ {0.6,0.7,0.8,0.9,1.0}).
  - No API key or network call needed at data collection time.

- **Events feature encoding** (`dim_events = 32`) — add to §5 or §2.1:
  The loader (`src/data/events_loader.py`) produces a `(T, N, 32)` tensor per window:
    - `[0:10]` — per-type-id occurrence flag (binary), event types indexed 1→0 … 10→9
    - `[10:20]` — per-type-id max `confidence_score` today (0.0 if absent)
    - `[20]` — normalised event count: `min(n, 5) / 5`
    - `[21]` — max confidence across all events today
    - `[22:32]` — reserved zeros (future extension)
  `confidence_score` is **not filtered** — it is stored as a soft-mask feature and the
  VSN learns whether to down-weight low-confidence events.

- **`.env` update** (already done): `COINMARKETCAL_API_KEY` line can be removed; the
  key is no longer used by any script in the pipeline.

