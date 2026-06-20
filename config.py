"""
QA-SparseVLM Configuration.

All paths are configurable via environment variables. Set the following before running:
  export LLAVA_MODEL_PATH=/path/to/llava-checkpoint
  export DATASET_ROOT=/path/to/benchmark-data
  export SPARSEVLM_PATH=/path/to/SparseVLMs-main
  export LMMS_EVAL_PATH=/path/to/lmms-eval-main   (for evaluation)
  export OUTPUT_DIR=/path/to/output               (default: ./checkpoints)
  export HF_ENDPOINT=https://hf-mirror.com        (optional mirror)
"""

import os

# Hugging Face mirror
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# ── External dependencies ──────────────────────────────────
LLAVA_MODEL_PATH = os.environ.get("LLAVA_MODEL_PATH", "./llava-checkpoint")
DATASET_ROOT     = os.environ.get("DATASET_ROOT",     "./datasets")
SPARSEVLM_PATH   = os.environ.get("SPARSEVLM_PATH",   "../SparseVLMs-main")
LMMS_EVAL_PATH   = os.environ.get("LMMS_EVAL_PATH",   "../lmms-eval-main")

# ── Project output ─────────────────────────────────────────
OUTPUT_DIR = os.environ.get("OUTPUT_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints"))

# ──────────────────────────────────────────────────────────────
# Dataset Configuration
# ──────────────────────────────────────────────────────────────
BENCHMARKS = [
    "GQA",
    "MMBench",
    "MME",
    "POPE",
    "ScienceQA",
    "SEED-Bench",
    "textvqa",   # now uses validation split with answers
]

# Mapping from benchmark name to dataset directory and image location
DATASET_CONFIG = {
    "GQA": {
        "data_dir": "GQA",
        # Use val_balanced split which has ground truth answers
        "question_parquet": "val_balanced_instructions/val-00000-of-00001.parquet",
        "image_parquet": "val_balanced_images/val-*-of-*.parquet",  # glob pattern for multi-file
        "image_dir": None,
        "question_col": "question",
        "answer_col": "answer",
        "image_col_type": "gqa_parquet",  # images in separate parquet, keyed by imageId
        "image_id_col": "imageId",
        "id_col": "id",
    },
    "MMBench": {
        "data_dir": "MMBench",
        # Use dev split which has ground truth answers
        "question_parquet": "en/dev-00000-of-00001.parquet",
        "image_dir": None,     # image bytes in parquet
        "question_col": "question",
        "answer_col": "answer",  # A/B/C/D
        "image_col_type": "bytes",
        "image_col": "image",
        "id_col": "index",
        "options_cols": ["A", "B", "C", "D"],
    },
    "MME": {
        "data_dir": "MME",
        "question_parquet": "data/test-00000-of-00004-a25dbe3b44c4fda6.parquet",
        "image_dir": None,
        "question_col": "question",
        "answer_col": "answer",
        "image_col_type": "bytes",
        "image_col": "image",
        "id_col": "question_id",
    },
    "POPE": {
        "data_dir": "POPE",
        "question_parquet": "data/test-00000-of-00003.parquet",
        "image_dir": None,
        "question_col": "question",
        "answer_col": "answer",
        "image_col_type": "bytes",
        "image_col": "image",
        "id_col": "id",
    },
    "ScienceQA": {
        "data_dir": "ScienceQA",
        "question_parquet": "ScienceQA-FULL/validation-00000-of-00001.parquet",
        "image_dir": "ScienceQA-IMG/validation-00000-of-00001.parquet",
        "question_col": "question",
        "answer_col": "answer",
        "image_col_type": "separate_parquet",
        "image_id_col": None,  # index-aligned
        "id_col": None,
        "options_cols": ["choices"],
        "hint_col": "hint",
    },
    "SEED-Bench": {
        "data_dir": "SEED-Bench",
        "question_parquet": "data/test-00000-of-00273.parquet",
        "image_dir": None,
        "question_col": "question",
        "answer_col": "answer",
        "image_col_type": "bytes",
        "image_col": "image",
        "id_col": "question_id",
        "options_cols": ["choice_a", "choice_b", "choice_c", "choice_d"],
    },
    "textvqa": {
        "data_dir": "textvqa",
        "question_parquet": "data/validation-00000-of-00003.parquet",  # val has answers, test does not
        "image_dir": None,
        "question_col": "question",
        "answer_col": "answers",  # list of 10 annotator answers
        "image_col_type": "bytes",
        "image_col": "image",
        "id_col": "question_id",
    },
}

# ──────────────────────────────────────────────────────────────
# Classifier Configuration
# ──────────────────────────────────────────────────────────────
# Number of discrete sparsity levels (K)
# Level 0: no pruning      (retain 576, sparsity 0.00)
# Level 1: light pruning   (retain 384, sparsity 0.33)
# Level 2: moderate        (retain 192, sparsity 0.67) — SparseVLM default
# Level 3: heavy           (retain 128, sparsity 0.78)
# Level 4: extreme         (retain 16,  sparsity 0.97)
NUM_SPARSITY_LEVELS = 5

# Sparsity ratios corresponding to each level (fraction pruned)
# sparsity = 1 - retain / 576
SPARSITY_RATIOS = [0.0, 0.67, 0.89, 0.94, 0.97]

# Corresponding RETAIN_TOKN values for SparseVLM
#   Level 0: 576 = no pruning
#   Level 1: 192 = SparseVLM default
#   Level 2: 64  = SparseVLM aggressive
#   Level 3: 32  = heavy pruning
#   Level 4: 16  = extreme pruning (only ~3% of tokens kept)
RETAIN_TOKN_VALUES = [576, 192, 64, 32, 16]

# Quality check: test without visual tokens to flag biased questions
# If the model answers correctly without seeing the image, the question
# may not actually require visual reasoning (e.g., memorized trivia).
QC_RETAIN_TOKN = 0  # no visual tokens at all

# ── SparseVLM per-layer token profiles ────────────────────
# Maps RETAIN_TOKN → [layer2_tokens, layer6_tokens, layer15_tokens]
# These are the official SparseVLM profiles from score.py
_KNOWN_SPARSE_PROFILES = {
    576: [576, 576, 576],
    192: [300, 200, 110],
    128: [303, 110, 36],
    96:  [238, 48, 26],
    64:  [66, 30, 17],
    32:  [33, 15, 8],
    16:  [17, 8, 4],
    0:   [0, 0, 0],
}

def get_sparse_token_profile(retain_tokn: int):
    """Get [layer2, layer6, layer15] token counts for any retain value.
    
    Interpolates between nearest known SparseVLM profiles for values
    that don't exactly match a known level (e.g., retain=143 from
    classifier average).
    """
    profiles = _KNOWN_SPARSE_PROFILES

    # Exact match
    if retain_tokn in profiles:
        return list(profiles[retain_tokn])

    # Find two nearest profiles for interpolation
    sorted_keys = sorted(profiles.keys())
    lower_key = None
    upper_key = None
    for k in sorted_keys:
        if k <= retain_tokn:
            lower_key = k
        if k >= retain_tokn and upper_key is None:
            upper_key = k

    # Extrapolation edge cases
    if lower_key is None:
        lower_key = sorted_keys[0]
    if upper_key is None:
        upper_key = sorted_keys[-1]

    if lower_key == upper_key:
        return list(profiles[lower_key])

    # Linear interpolation
    ratio = (retain_tokn - lower_key) / (upper_key - lower_key)
    lower_profile = profiles[lower_key]
    upper_profile = profiles[upper_key]

    return [
        round(lower_profile[i] + (upper_profile[i] - lower_profile[i]) * ratio)
        for i in range(3)
    ]

# MLP hidden dimensions for the classifier
# Deeper/wider for better accuracy:
#   v1 (light):    [256, 64]        ~1.1M params
#   v2 (current):  [512, 256, 128]  ~2.4M params
CLASSIFIER_HIDDEN_DIMS = [512, 256, 128]

# Dropout rate for classifier
CLASSIFIER_DROPOUT = 0.2

# Pooling method for question embeddings: "mean" | "cls" | "last"
QUESTION_POOLING = "mean"

# ──────────────────────────────────────────────────────────────
# RL Training Configuration
# ──────────────────────────────────────────────────────────────
# Reward: R = accuracy * (1 + sparsity_bonus * sparsity)
# Only correct answers get sparsity bonus; wrong answers get 0.
# This prevents the classifier from hacking by always picking max sparsity.
REWARD_SPARSITY_BONUS = 0.25

# Learning rate for the classifier
LEARNING_RATE = 1e-4

# Weight decay
WEIGHT_DECAY = 1e-4

# Number of training epochs
NUM_EPOCHS = 5

# Batch size (small — each sample requires a full VLM forward pass)
BATCH_SIZE = 4

# Gradient accumulation steps
GRADIENT_ACCUMULATION_STEPS = 4

# Max gradient norm for clipping
MAX_GRAD_NORM = 1.0

# Number of warmup steps for LR scheduler
WARMUP_STEPS = 100

# Training data: proportion of each benchmark to use (0.03 = 3%)
DEFAULT_SAMPLE_RATIO = 0.03

# Minimum samples per benchmark (ensures small benchmarks still contribute)
MIN_SAMPLES_PER_BENCHMARK = 10

# ──────────────────────────────────────────────────────────────
# Sampling Configuration
# ──────────────────────────────────────────────────────────────
# Default proportion for test/eval set sampling
DEFAULT_TEST_SAMPLE_RATIO = 0.1  # 10%

# ──────────────────────────────────────────────────────────────
# Wandb Configuration
# ──────────────────────────────────────────────────────────────
WANDB_PROJECT = "qa-sparsevlm"
WANDB_ENTITY = os.environ.get("WANDB_ENTITY", None)
WANDB_API_KEY = os.environ.get("WANDB_API_KEY", None)

# ──────────────────────────────────────────────────────────────
# SparseVLM Integration
# ──────────────────────────────────────────────────────────────
# Environment variable used by SparseVLM to control pruning
SPARSEVLM_ENV_VAR = "RETAIN_TOKN"

# Pruning layers in SparseVLM
PRUNING_LAYERS = [2, 6, 15]

# Total visual tokens from CLIP-ViT-L/14 (336x336 -> 24x24 patches = 576)
TOTAL_VISUAL_TOKENS = 576
