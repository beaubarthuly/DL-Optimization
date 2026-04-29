#!/usr/bin/env bash
# Full pipeline orchestrator.
# Usage:
#   bash scripts/run_all.sh                         # run all steps
#   bash scripts/run_all.sh --from-step 04          # resume from step 04
#   bash scripts/run_all.sh --universe prod --compute multi_gpu
#   bash scripts/run_all.sh --dry-run               # print steps without executing

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"

# ── Defaults ──────────────────────────────────────────────────────────────────
FROM_STEP="00"
UNIVERSE="tiny_synthetic"
COMPUTE="single_gpu"
DRY_RUN=false
STAGE1_CKPT=""
STAGE2_CKPT=""

# ── Argument parsing ──────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
  case $1 in
    --from-step) FROM_STEP="$2"; shift 2 ;;
    --universe)  UNIVERSE="$2"; shift 2 ;;
    --compute)   COMPUTE="$2"; shift 2 ;;
    --dry-run)   DRY_RUN=true; shift ;;
    --stage1-ckpt) STAGE1_CKPT="$2"; shift 2 ;;
    --stage2-ckpt) STAGE2_CKPT="$2"; shift 2 ;;
    *) echo "Unknown argument: $1"; exit 1 ;;
  esac
done

# ── Helper ────────────────────────────────────────────────────────────────────
run_step() {
  local step="$1"; shift
  local label="$1"; shift
  local cmd="$@"

  if [[ "$step" < "$FROM_STEP" ]]; then
    echo "  [SKIP] Step $step: $label"
    return 0
  fi

  echo ""
  echo "══════════════════════════════════════════"
  echo "  Step $step: $label"
  echo "══════════════════════════════════════════"

  if [[ "$DRY_RUN" == "true" ]]; then
    echo "  [DRY-RUN] $cmd"
    return 0
  fi

  eval "$cmd"
}

echo ""
echo "MDCA Training Pipeline"
echo "  Universe: $UNIVERSE | Compute: $COMPUTE | From step: $FROM_STEP"
echo ""

run_step "00" "Environment check" \
  "python $ROOT/scripts/run_00_env_check.py"

run_step "01" "Fetch raw data" \
  "python $ROOT/scripts/run_01_fetch_data.py --universe $UNIVERSE"

run_step "01b" "Embed Reddit sentiment (CryptoBERT)" \
  "python $ROOT/scripts/run_01b_embed_sentiment.py"

run_step "02" "Preprocess data" \
  "python $ROOT/scripts/run_02_preprocess.py --universe $UNIVERSE --compute $COMPUTE"

run_step "03" "Build asset graph" \
  "python $ROOT/scripts/run_03_build_graph.py --universe $UNIVERSE"

run_step "04" "Stage 1: TFT pretraining" \
  "python $ROOT/scripts/run_04_stage1_tft.py --universe $UNIVERSE --compute $COMPUTE"

S1_CKPT="${STAGE1_CKPT:-${ROOT}/checkpoints/stage1/best.ckpt}"
run_step "05" "Stage 2: Fusion + cross-asset training" \
  "python $ROOT/scripts/run_05_stage2_fusion.py --universe $UNIVERSE --compute $COMPUTE --stage1-ckpt $S1_CKPT"

S2_CKPT="${STAGE2_CKPT:-${ROOT}/checkpoints/stage2/best.ckpt}"
run_step "06" "Stage 3: Decision-focused fine-tuning" \
  "python $ROOT/scripts/run_06_stage3_decision.py --universe $UNIVERSE --compute $COMPUTE --stage2-ckpt $S2_CKPT"

run_step "07" "Walk-forward backtest" \
  "python $ROOT/scripts/run_07_backtest.py --universe $UNIVERSE --compute $COMPUTE"

run_step "08" "Evaluate + interpret" \
  "python $ROOT/scripts/run_08_evaluate.py"

echo ""
echo "Pipeline complete."
