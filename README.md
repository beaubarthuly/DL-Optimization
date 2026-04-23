# Unified Multimodal Decision-Connected Architecture (MDCA)

End-to-end differentiable portfolio optimization for large-cap cryptocurrency markets.

## What It Does

Takes 4 data modalities per asset (OHLCV, NLP sentiment, on-chain metrics, events), routes them through a 6-module pipeline, and outputs portfolio weights. The entire pipeline — including the convex portfolio optimizer — is differentiable and trained jointly to maximize **decision quality**, not just prediction accuracy.

**Read first:** `docs/architecture_plan.pdf` — complete mathematical specification.

## Quick Start

```bash
# 1. Install
pip install -e ".[dev]"
# or: conda env create -f environment.yml && conda activate mdca

# 2. Verify environment
python scripts/run_00_env_check.py

# 3. Create your universe config
cp configs/universe/template.yaml configs/universe/prod.yaml
# Edit prod.yaml with your assets, sectors, defensive set

# 4. Fetch data (implement API keys in run_01_fetch_data.py first)
python scripts/run_01_fetch_data.py --universe prod

# 5. Preprocess
python scripts/run_02_preprocess.py --universe prod

# 6. Build asset graph
python scripts/run_03_build_graph.py --universe prod

# 7. Train (3 stages)
bash scripts/run_all.sh --from-step 04 --universe prod --compute single_gpu

# 8. Backtest & evaluate
bash scripts/run_all.sh --from-step 07 --universe prod
```

## Architecture Overview

```
OHLCV, Sentiment, On-chain, Events
     ↓ (per asset, shared weights)
[M1] Temporal Fusion Transformer     — variable selection, LSTM, attention
[M2] Cross-Modal Fusion              — attention between modalities
     ↓ (all N assets together)
[M3] HAN + Set Transformer           — cross-asset graph + permutation-invariant attention
[M4] Regime Mixture of Experts       — K=3 experts, market-condition gate
[M5] SNGP Uncertainty                — calibrated μ, σ², Σ per asset
[M6] Differentiable QP (CVXPYLayers) — constrained mean-variance optimization
     ↓
Portfolio weights w* ∈ R^N
     ↓
Regret loss → backprop through QP → all upstream modules
```

## Training Stages

| Stage | Script | What Trains | Loss |
|-------|--------|-------------|------|
| 1 | `run_04_stage1_tft.py` | TFT encoder only | Quantile (pinball) |
| 2 | `run_05_stage2_fusion.py` | Fusion + cross-asset + MMoE + SNGP | MSE + contrastive + balance |
| 3 | `run_06_stage3_decision.py` | All modules (incl. QP) | Portfolio regret |

## Tests

```bash
pytest tests/ -q                    # all tests
pytest tests/test_shapes.py -q      # shape contracts only
pytest tests/test_e2e_tiny.py -q    # end-to-end with tiny synthetic universe
```

## Compute Profiles

| Profile | Use when |
|---------|----------|
| `--compute tiny` | Local dev / CI (CPU, no GPU needed) |
| `--compute single_gpu` | One A100/H100/4090 |
| `--compute multi_gpu` | 4–8 GPU cluster |

## Key Files

| File | Purpose |
|------|---------|
| `CLAUDE.md` | Claude Code context — read before editing |
| `docs/architecture_plan.pdf` | Full mathematical specification |
| `docs/data_collection.pdf` | Data pipeline specification |
| `configs/universe/template.yaml` | Fill this in for your real asset list |
| `src/modules/optimization/safety_floors.py` | **Hardcoded risk floors — do not modify** |
| `src/model.py` | Top-level module wiring |
