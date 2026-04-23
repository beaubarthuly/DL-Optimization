# CLAUDE.md — Unified Multimodal Decision-Connected Architecture

Read this before touching any code. It is the authoritative context for any Claude Code session.

---

## What This Project Is

An end-to-end differentiable portfolio optimization neural network for large-cap cryptocurrency markets.
The model ingests 4 data modalities per asset, routes them through 6 sequential modules, and outputs
portfolio weights. Crucially, gradients flow **through the QP solver** (via CVXPYLayers KKT
differentiation) all the way back to the TFT encoder — the whole pipeline learns to make
**good decisions**, not just good forecasts.

Full mathematical specification: `docs/architecture_plan.pdf` (source: `docs/architecture_plan.tex`).
Data pipeline specification: `docs/data_collection.pdf`.

---

## Dimensional Vocabulary

| Symbol | Default | Meaning |
|--------|---------|---------|
| `N` | from universe cfg | Number of assets — **never hardcode, always read from config** |
| `T` | 168 | Lookback window (hours) |
| `tau` | 24 | Forecast horizon (hours) |
| `d` | 128 | Shared hidden dimension |
| `M` | 4 | Number of modalities (OHLCV, Sentiment, On-chain, Events) |
| `K` | 3 | Number of MMoE experts |
| `E` | 4 | Edge types (sector, protocol_dep, correlation, liquidity) |
| `r` | 10 | Covariance factor rank |
| `S` | 500 | CVaR historical scenarios |
| `D_RF` | 256 | Random Fourier feature dimension |
| `d_regime` | 8 | Observable regime feature dimension |
| `B` | varies | Batch size (from compute profile) |

---

## Module Shape Contracts

Data flows `(B, N, T, dim_m)` → ... → `(B, N)` weights.

| Module | File | Input → Output |
|--------|------|----------------|
| **M1: TFT** | `src/modules/tft/tft.py` | `list of M (B,N,T,dim_m)` → `e: (B,N,d)`, `y_hat: (B,N,Q,tau)`, `vsn_weights: (B,N,T,M)`, `modality_tokens: M×(B,N,d)` |
| **M2: Cross-Modal Fusion** | `src/modules/fusion/cross_modal.py` | `e:(B,N,d)` + `tokens:M×(B,N,d)` → `f:(B,N,d)` |
| **M3: Cross-Asset (HAN)** | `src/modules/cross_asset/han.py` | `f:(B,N,d)` + `E×adj:(N,N)` → `z_han:(B,N,d)` |
| **M3: Cross-Asset (SAB)** | `src/modules/cross_asset/set_transformer.py` | `f:(B,N,d)` → `z_set:(B,N,d)` |
| **M3: Gated Combine** | `src/modules/cross_asset/combiner.py` | `z_han,z_set,f:(B,N,d)` → `c:(B,N,d)` |
| **M4: MMoE** | `src/modules/mmoe/regime_moe.py` | `c:(B,N,d)` + `rho:(B,d_regime)` → `a:(B,N,d)`, `g:(B,K)` |
| **M5: SNGP** | `src/modules/sngp/sngp.py` | `a:(B,N,d)` + `rho:(B,d_regime)` → `mu:(B,N)`, `sigma2:(B,N)`, `L:(B,N,r)`, `delta:(B,)`, `sigma_target:(B,N)` |
| **M6: QP** | `src/modules/optimization/qp_layer.py` | `mu,L,sigma2 + floored_params` → `w*:(B,N)` |

The full wiring is in `src/model.py:UnifiedMDCA.forward()`.

---

## Safety Floors — NEVER TOUCH THESE

These five constants are `Final` in `src/modules/optimization/safety_floors.py`.
They cannot be overridden by config, CLI, or NN outputs. Any code that modifies them breaks the risk model.

```python
W_BAR      = 0.15   # max single-asset position
C_MIN_FLOOR = 0.05   # min defensive allocation
D_THRESHOLD = 0.25   # max drawdown before CVaR tightens mechanically
L_BASE_FLOOR = 0.005  # min CVaR loss budget
E_MIN_FLOOR = 0.20   # min net market exposure
```

The NN can **tighten** (increase defensiveness) but never **loosen** these floors.

---

## Training Stages

| Stage | Trainable | Frozen | Loss | LR | Epochs |
|-------|-----------|--------|------|----|--------|
| **1** (`run_04`) | TFT encoder | Everything else | Quantile (pinball) | 1e-3 | ~50 |
| **2** (`run_05`) | Fusion, Cross-asset, MMoE, SNGP | TFT input projections | MSE + contrastive + balance | 5e-4 | ~30 |
| **3** (`run_06`) | **All modules** | Nothing | Regret + 0.1·MSE + 0.05·quantile + balance | 1e-4 | ~20 |

Stage 3 is the bottleneck — CVXPYLayers implicit differentiation is ~3–5× slower per step than Stages 1/2.

---

## Run Order

```bash
# Quick check first:
python scripts/run_00_env_check.py

# Full pipeline:
bash scripts/run_all.sh --universe prod --compute single_gpu

# Resume from a specific step:
bash scripts/run_all.sh --from-step 04 --universe prod --compute multi_gpu

# Dry run (prints commands without executing):
bash scripts/run_all.sh --dry-run
```

---

## Asset Universe

**The universe is NOT hardcoded.** Set it via `--universe <name>` where `<name>` maps to
`configs/universe/<name>.yaml`.

- `tiny_synthetic.yaml` — 4 fake assets, for tests only
- `template.yaml` — copy this → `prod.yaml` and fill in real assets
- See `docs/data_collection.pdf §1` for the 25-asset training universe recommendation

`N` is always derived as `len(universe.assets)`. Never hardcode it.

---

## Compute Profiles

Set via `--compute <name>`:
- `tiny` — CPU, fp32, small batch (local dev / CI)
- `single_gpu` — A100/H100/4090, bf16 (default for real training)
- `multi_gpu` — 4–8 GPU DDP, bf16 (use when large compute is confirmed)

---

## Adding a New Modality

1. Add input dim to `configs/model.yaml` (e.g. `dim_newmodal: 64`)
2. Add projection in `src/modules/tft/tft.py` `self.input_projs`
3. Increment `M` in config
4. Update `configs/data.yaml` preprocessing spec
5. Add fetch stub in `scripts/run_01_fetch_data.py`
6. Ensure `test_shapes.py` still passes

## Adding a New Constraint

1. Add CVXPY constraint to `src/modules/optimization/qp_layer.py` `_build_cvxpy_problem()`
2. Verify `problem.is_dcp()` assertion still holds
3. If it needs a learned parameter, add the head to `src/modules/sngp/sngp.py`
4. Apply any safety floor in `src/modules/optimization/safety_floors.py`
5. Test with `pytest tests/test_shapes.py::test_safety_floors_clamp`

---

## Known Caveats

- **Stage 3 speed**: CVXPYLayers solves the QP once per batch item — not batched. For large N or S
  this is the pipeline bottleneck. Profile before requesting more compute.
- **CryptoBERT inference**: must be run offline (batched on GPU) to produce `sentiment.pt` before
  training. It is NOT called at training time — embeddings are pre-computed.
- **XAUT**: not on Binance — uses Kraken CSV fallback. See `scripts/run_01_fetch_data.py`.
- **DAI depeg event (March 2023)**: a critical training signal for CVaR (C6). Do not exclude it from
  the training window.
- **Correlation edges**: computed from training data in `run_03_build_graph.py`. Must re-run after
  adding new assets.

---

## Code Conventions

- **No bare `print()`** — use `src.logging_setup.setup()` logger
- **No hardcoded N** — always `n_assets(cfg)` or `universe.N`
- **`MDCA_DEBUG_SHAPES=1`** enables runtime shape assertions at module seams
- **`pytest -q` must pass** before committing any code
- Typing: all functions annotated, `from __future__ import annotations` at top
- Config keys are always `cfg.model.d`, never magic numbers in `src/`

---

## Repository Layout

```
Architecture/
├── CLAUDE.md           ← You are here
├── docs/               ← Mathematical specification (PDF + LaTeX source)
├── configs/            ← OmegaConf configs (model, training, universe, compute)
├── src/
│   ├── modules/        ← 6 neural network modules (tft/, fusion/, cross_asset/, mmoe/, sngp/, optimization/)
│   ├── losses/         ← quantile, contrastive, balance, regret
│   ├── training/       ← Lightning module + stage-specific freeze logic
│   ├── evaluation/     ← metrics, backtest
│   ├── data/           ← universe, dataset, graph_builder
│   └── model.py        ← UnifiedMDCA top-level wiring
├── scripts/            ← run_00_env_check.py → run_08_evaluate.py + run_all.sh
└── tests/              ← shape tests + e2e tiny test
```
