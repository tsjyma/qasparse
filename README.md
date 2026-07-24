# QA-SparseVLM: Question-Adaptive Visual Token Pruning

Code and experiments for "From Computation to Information to Accuracy: On the Feasibility of Adaptive Visual Token Pruning."

📄 **Paper**: [report/report.pdf](report/report.pdf)

## Directory Structure

```
qasparse/
├── config.py                  # Central config — all paths via env vars
├── dataset.py                 # Multi-benchmark dataset loader
├── classifier.py              # Text-only sparsity classifier
├── classifier_multimodal.py   # Multimodal classifier (text + vision)
├── eval_match.py              # Official answer matching (lmms-eval)
│
├── prefilter/                 # Data pre-filtering (Experiment 1)
│   └── prefilter_data.py      # Oracle sparsity labeling pipeline
│
├── training/                  # Classifier training (Experiment 2)
│   ├── train_supervised.py    # Train text-only classifier (CE loss)
│   ├── train_supervised_mm.py # Train multimodal classifier (CE loss)
│   └── train_classifier.py    # (Legacy) RL-based training
│
├── evaluation/                # Evaluation scripts
│   ├── evaluate_full.py       # Exp 2: 5-level evaluation
│   ├── eval_collapsed.py      # Exp 3: Collapsed 2-level evaluation
│   ├── eval_official_v2.py    # Official SparseVLM baseline eval
│   ├── evaluate.py            # Legacy evaluation script
│   └── eval_lmms.py           # LMMS-Eval integration
│
├── plots/                     # Figure generation scripts
│   ├── plot_qc_merged.py      # Exp 1 master figure
│   ├── plot_hierarchy.py      # Three-tier theory figure
│   ├── plot_architecture.py   # Architecture diagram
│   ├── plot_exp3_tradeoff.py  # Exp 3 trade-off figure
│   └── plot_filter_results.py # Per-benchmark oracle plots
│
├── checkpoints/               # Output directory (configurable)
├── run_train.sh               # Training launcher
├── run_eval.sh                # Evaluation launcher
├── requirements.txt           # Dependencies
└── setup_venv.sh              # Environment setup
```

## Configuration

All paths are set via environment variables (see `config.py`):

| Variable | Description |
|----------|-------------|
| `LLAVA_MODEL_PATH` | LLaVA-7B checkpoint directory |
| `DATASET_ROOT` | Benchmark data root (parquet files) |
| `SPARSEVLM_PATH` | SparseVLM codebase (for `llava` imports) |
| `LMMS_EVAL_PATH` | lmms-eval for answer matching |
| `OUTPUT_DIR` | Checkpoint and result output directory |

## Setup

```bash
cd qasparse
source venv/bin/activate
export HF_ENDPOINT="https://hf-mirror.com"
export SPARSEVLM_PATH=/path/to/SparseVLMs-main
export LLAVA_MODEL_PATH=/path/to/llava
export DATASET_ROOT=/path/to/datasets
export PYTHONPATH="${SPARSEVLM_PATH}:${PYTHONPATH}"
```

## Usage

**Experiment 1 — Oracle Pre-filtering:**
```bash
python prefilter/prefilter_data.py --sample_ratio 0.10
python plots/plot_qc_merged.py
python plots/plot_hierarchy.py
```

**Experiment 2 — Classifier Training:**
```bash
python training/train_supervised.py --filtered_data checkpoints/data/filtered/filtered_r0.1_*.json
python training/train_supervised_mm.py --filtered_data checkpoints/data/filtered/filtered_r0.1_*.json
python evaluation/evaluate_full.py --text_ckpt <path> --mm_ckpt <path>
```

**Experiment 3 — Collapsed Evaluation:**
```bash
python evaluation/eval_collapsed.py
python plots/plot_exp3_tradeoff.py
```

## Sparsity Levels

| Level | Retain $N$ | Sparsity | Profile (L2, L6, L15) |
|-------|-----------|----------|----------------------|
| L0 | 576 | 0.00 | [576, 576, 576] |
| L1 | 192 | 0.67 | [300, 200, 110] |
| L2 | 64 | 0.89 | [66, 30, 17] |
| L3 | 32 | 0.94 | [33, 15, 8] |
| L4 | 16 | 0.97 | [17, 8, 4] |

L0–L2 correspond to official SparseVLM profiles; L3–L4 are extended via interpolation.

## Datasets

Seven benchmarks: GQA, MMBench, MME, POPE, ScienceQA, SEED-Bench, TextVQA.  
Data stored as HuggingFace parquet files under `DATASET_ROOT`.
