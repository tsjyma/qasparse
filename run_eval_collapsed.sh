#!/bin/bash
# Collapsed evaluation: re-uses saved MM classifier results, only re-runs VLM.
# 5→2 levels: L0→L1(192), L3/L4→L2(64)
set -e
source ./venv/bin/activate
cd .
python3 -c "import py_compile; py_compile.compile('eval_collapsed.py', doraise=True); print('Compile: OK')"
export PYTHONPATH="${SPARSEVLM_PATH:-../SparseVLMs-main}:${LMMS_EVAL_PATH:-../lmms-eval-main}:$PYTHONPATH"
python3 evaluation/eval_collapsed.py \
    --results_json checkpoints/eval_full_final/mm_classifier_full_results.json \
    --gqa_max 2000 \
    --per_benchmark_max 2000 \
    --output_dir checkpoints/eval_full_collapsed
