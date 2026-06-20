#!/bin/bash
# =============================================================================
# QA-SparseVLM Training — Launch Script
# =============================================================================
# Usage:
#   bash run_train.sh                              # REINFORCE training without pre-filter
#   bash run_train.sh --filter                     # Pre-filter then REINFORCE train
#   bash run_train.sh --supervised                 # Pre-filter then SUPERVISED train
#   bash run_train.sh --supervised --filter-only   # Only pre-filter, skip training
#   FILTER_RATIO=0.15 bash run_train.sh --filter   # Pre-filter 15% data
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

source venv/bin/activate
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONPATH="${SPARSEVLM_PATH:-../SparseVLMs-main}:${PYTHONPATH:-}"

# ── Wandb login ────────────────────────────────────────────────
WANDB_KEY_FILE="${WANDB_KEY_FILE:-./wandb_key.txt}"
if [ -f "$WANDB_KEY_FILE" ]; then
    export WANDB_API_KEY=$(cat "$WANDB_KEY_FILE")
    python3 -c "import wandb; wandb.login(key='$WANDB_API_KEY')" 2>/dev/null || true
fi

# ── Config ─────────────────────────────────────────────────────
SAMPLE_RATIO="${SAMPLE_RATIO:-0.03}"
EPOCHS="${EPOCHS:-5}"
BATCH_SIZE="${BATCH_SIZE:-4}"
LR="${LR:-1e-4}"
SPARSITY_BONUS="${SPARSITY_BONUS:-0.25}"
WANDB_MODE="${WANDB_MODE:-online}"
FILTER_RATIO="${FILTER_RATIO:-0.10}"          # 10% for pre-filter pool
SUPERVISED_EPOCHS="${SUPERVISED_EPOCHS:-20}"   # More epochs for supervised (no VLM cost)
SUPERVISED_BATCH="${SUPERVISED_BATCH:-32}"     # Larger batch for supervised
SUPERVISED_LR="${SUPERVISED_LR:-1e-3}"

MODE="reinforce"        # reinforce | supervised
FILTER_ONLY=false

# ── Parse arguments ────────────────────────────────────────────
for arg in "$@"; do
    case $arg in
        --filter)       ;;  # handled below
        --supervised)   MODE="supervised" ;;
        --filter-only)  FILTER_ONLY=true ;;
        --reinforce)    MODE="reinforce" ;;
        *)              ;;  # pass through
    esac
done

# ── Optional: Pre-filter ───────────────────────────────────────
FILTERED_FILE=""
if [[ "${*}" =~ "--filter" ]] || [[ "${*}" =~ "--supervised" ]]; then
    echo "============================================"
    echo " Step 1: Robust Pre-filtering Data"
    echo "============================================"
    echo " Testing questions at ALL 5 sparsity levels"
    echo " 4 trials per level, pass@≥3 majority vote"
    echo " Filter ratio: $FILTER_RATIO"
    echo ""

    python3 prefilter/prefilter_data.py \
        --sample_ratio "$FILTER_RATIO" \
        --test_levels 0,1,2,3,4 \
        --num_attempts 4 \
        --pass_threshold 3

    # Find the latest filtered file
    FILTER_DIR="checkpoints/data/filtered"
    FILTERED_FILE=$(ls -t "$FILTER_DIR"/filtered_robust_*.json 2>/dev/null | head -1)
    if [ -z "$FILTERED_FILE" ]; then
        echo "WARNING: No filtered file found, training without filter"
    else
        echo " Filtered data: $FILTERED_FILE"
    fi
    echo ""
fi

if [ "$FILTER_ONLY" = true ]; then
    echo "Filter-only mode, skipping training."
    exit 0
fi

# ── Training ───────────────────────────────────────────────────
echo "============================================"
echo " QA-SparseVLM Training ($MODE)"
echo "============================================"

FILTER_ARG=""
[ -n "$FILTERED_FILE" ] && FILTER_ARG="--filtered_data $FILTERED_FILE"

if [ "$MODE" = "supervised" ]; then
    echo " Mode:          SUPERVISED (Cross-Entropy)"
    echo " Filter data:   ${FILTERED_FILE:-none}"
    echo " Epochs:        $SUPERVISED_EPOCHS"
    echo " Batch size:    $SUPERVISED_BATCH"
    echo " LR:            $SUPERVISED_LR"
    echo "============================================"
    echo ""

    if [ -z "$FILTERED_FILE" ]; then
        echo "ERROR: Supervised mode requires filtered data."
        echo "Run with --filter first, or specify --filtered_data."
        exit 1
    fi

    python3 training/train_supervised.py \
        --filtered_data "$FILTERED_FILE" \
        --epochs "$SUPERVISED_EPOCHS" \
        --batch_size "$SUPERVISED_BATCH" \
        --lr "$SUPERVISED_LR" \
        --wandb_mode "$WANDB_MODE" \
        --wandb_project "qa-sparsevlm-supervised" \
        "$@"

else
    echo " Sample ratio:  $SAMPLE_RATIO"
    echo " Epochs:        $EPOCHS"
    echo " Batch size:    $BATCH_SIZE"
    echo " LR:            $LR"
    echo " Sparsity bonus:$SPARSITY_BONUS"
    echo " Wandb mode:    $WANDB_MODE"
    echo " Filter:        ${FILTERED_FILE:-none}"
    echo " GPU:           $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
    echo "============================================"
    echo ""

    python3 training/train_classifier.py \
        --sample_ratio "$SAMPLE_RATIO" \
        --epochs "$EPOCHS" \
        --batch_size "$BATCH_SIZE" \
        --lr "$LR" \
        --sparsity_bonus "$SPARSITY_BONUS" \
        --wandb_mode "$WANDB_MODE" \
        --wandb_project "qa-sparsevlm" \
        $FILTER_ARG \
        "$@"
fi

echo ""
echo "============================================"
echo " Training complete!"
echo " Checkpoints saved to: checkpoints/"
echo "============================================"
