#!/bin/bash
# QA-SparseVLM Full Evaluation Script
# Full dataset (--per_benchmark_max 999999), GQA at 10% (1258/12578)
# Includes Random baselines matching each classifier's level distribution
set -e

source ./venv/bin/activate && cd . && python3 -c "import py_compile; py_compile.compile('evaluate_full.py', doraise=True); print('OK')" && export PYTHONPATH="${SPARSEVLM_PATH:-../SparseVLMs-main}:${LMMS_EVAL_PATH:-../lmms-eval-main}:$PYTHONPATH" && python3 evaluation/evaluate_full.py \
    --mm_ckpt ./checkpoints/supervised_mm/best/classifier.pt \
    --gqa_max 300 \
    --per_benchmark_max 50 \
    --output_dir checkpoints/eval_full_final_1


# source ./venv/bin/activate && cd . && python3 -c "import py_compile; py_compile.compile('evaluate_full.py', doraise=True); print('OK')" && export PYTHONPATH="${SPARSEVLM_PATH:-../SparseVLMs-main}:${LMMS_EVAL_PATH:-../lmms-eval-main}:$PYTHONPATH" && python3 evaluation/evaluate_full.py \
#     --text_ckpt checkpoints/supervised_qc_filtered/best/classifier.pt \
#     --mm_ckpt ./checkpoints/supervised_mm/best/classifier.pt \
#     --gqa_max 300 \
#     --per_benchmark_max 50 \
#     --output_dir checkpoints/eval_full_v5