#!/bin/bash
# =============================================================================
# QA-SparseVLM Virtual Environment Setup (China Mirror Edition)
# =============================================================================
# Creates a Python virtual environment with all required dependencies.
# Uses Chinese mirror sources for pip and Hugging Face.
#
# Usage:
#   chmod +x setup_venv.sh
#   ./setup_venv.sh                # Default: venv in current directory
#   ./setup_venv.sh /path/to/venv  # Custom venv location
#   ./setup_venv.sh --cpu          # CPU-only PyTorch
#   ./setup_venv.sh --cuda 12.6    # CUDA 12.6 (default)
# =============================================================================

set -e

# ── Chinese Mirror Configuration ─────────────────────────────
# pip mirrors
PIP_INDEX="https://pypi.tuna.tsinghua.edu.cn/simple"
PIP_TRUSTED_HOST="pypi.tuna.tsinghua.edu.cn"

# Hugging Face mirror
export HF_ENDPOINT="https://hf-mirror.com"

# PyTorch mirror (uses tsinghua pypi with wheelhouse or official with proxy)
# Tsinghua PyTorch mirror is typically available via their pypi
PYTORCH_INDEX="https://download.pytorch.org/whl/cu121"
PYTORCH_INDEX_CPU="https://download.pytorch.org/whl/cpu"

# ── Configuration ──────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/venv"
CUDA_VERSION="12.6"
USE_CUDA=true

# Parse arguments (flags first, then optional positional VENV_DIR)
while [[ $# -gt 0 ]]; do
    case $1 in
        --cpu)
            USE_CUDA=false
            shift
            ;;
        --cuda)
            CUDA_VERSION="$2"
            USE_CUDA=true
            shift 2
            ;;
        *)
            VENV_DIR="$1"
            shift
            ;;
    esac
done

PIP_FLAGS="-i $PIP_INDEX --trusted-host $PIP_TRUSTED_HOST"

echo "============================================"
echo " QA-SparseVLM Environment Setup"
echo "============================================"
echo "Venv location: $VENV_DIR"
echo "CUDA: $([ "$USE_CUDA" = true ] && echo "Yes (v$CUDA_VERSION)" || echo "No (CPU-only)")"
echo "HF mirror: $HF_ENDPOINT"
echo "pip mirror: $PIP_INDEX"
echo ""

# ── Create virtual environment ─────────────────────────────
if [ -d "$VENV_DIR" ]; then
    echo "[1/5] Removing existing virtual environment..."
    rm -rf "$VENV_DIR"
fi

echo "[1/5] Creating Python virtual environment..."
python3 -m venv "$VENV_DIR"

# Activate
source "$VENV_DIR/bin/activate"
echo "      Python: $(which python3)"
echo "      Version: $(python3 --version)"

# ── Upgrade pip ────────────────────────────────────────────
echo ""
echo "[2/5] Upgrading pip, setuptools, wheel (via mirror)..."
pip install --upgrade pip setuptools wheel $PIP_FLAGS  

# ── Install PyTorch ────────────────────────────────────────
echo ""
echo "[3/5] Installing PyTorch..."
if [ "$USE_CUDA" = true ]; then
    # Try CUDA version via tsinghua mirror first, fallback to official
    pip install torch torchvision --index-url "$PYTORCH_INDEX"   || \
    pip install torch torchvision $PIP_FLAGS  
else
    pip install torch torchvision --index-url "$PYTORCH_INDEX_CPU"   || \
    pip install torch torchvision $PIP_FLAGS  
fi

# Verify PyTorch installation
python3 -c "
import torch
print(f'      PyTorch: {torch.__version__}')
print(f'      CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'      CUDA version: {torch.version.cuda}')
    print(f'      GPU: {torch.cuda.get_device_name(0)}')
    print(f'      GPU count: {torch.cuda.device_count()}')
" || echo "      [WARNING] PyTorch verification failed, continuing..."

# ── Install core dependencies ──────────────────────────────
echo ""
echo "[4/5] Installing core dependencies (via mirror)..."
pip install $PIP_FLAGS \
    pandas \
    pyarrow \
    Pillow \
    numpy \
    tqdm \
    sentencepiece \
    protobuf \
    einops \
    wandb \
    accelerate \
    bitsandbytes \
    peft \
    loguru \
    matplotlib 

# ── Install transformers ──────────────────────────────────
# Pin to 4.37.2 and tokenizers 0.15.x for compatibility with SparseVLMs-main
# (newer versions removed beam_constraints and _prepare_4d_causal_attention_mask)
echo ""
echo "[5/5] Installing transformers==4.37.2 + tokenizers==0.15.1 (via mirror)..."
pip install "transformers==4.37.2" "tokenizers>=0.14,<0.19" $PIP_FLAGS 

# ── Verify key packages ────────────────────────────────────
echo ""
echo "============================================"
echo " Installed Packages"
echo "============================================"
python3 -c "
packages = ['torch', 'transformers', 'pandas', 'PIL', 'wandb', 'einops',
            'accelerate', 'sentencepiece', 'tqdm', 'numpy', 'peft', 'pyarrow']
for pkg in packages:
    try:
        mod = __import__(pkg)
        version = getattr(mod, '__version__', '?')
        print(f'  {pkg:20s} {version}')
    except ImportError:
        print(f'  {pkg:20s} NOT INSTALLED')
"

# ── Configure HF mirror persistently ───────────────────────
echo ""
echo "============================================"
echo " Setting Hugging Face Mirror"
echo "============================================"
# Write a .env file for easy sourcing
cat > "$SCRIPT_DIR/.env" << 'ENVEOF'
# QA-SparseVLM environment (China mirrors)
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_ENABLE_HF_TRANSFER=1
ENVEOF
echo "      Created .env file (source .env to use)"

# ── Enable venv activate hook ──────────────────────────────
# Add HF mirror to venv activation
ACTIVATE_SCRIPT="$VENV_DIR/bin/activate"
if ! grep -q "HF_ENDPOINT" "$ACTIVATE_SCRIPT" 2>/dev/null; then
    cat >> "$ACTIVATE_SCRIPT" << 'ENVEOF'

# QA-SparseVLM: Hugging Face mirror (China)
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
ENVEOF
    echo "      Added HF mirror to venv activate script"
fi

echo ""
echo "============================================"
echo " Setup Complete!"
echo "============================================"
echo ""
echo "To activate the environment:"
echo "  source $VENV_DIR/bin/activate"
echo ""
echo "To test the installation:"
echo "  python3 -c 'from classifier import QuestionToSparsityClassifier; print(\"OK\")'"
echo ""
echo "To run training (dry-run with debug mode):"
echo "  python3 train_classifier.py --debug --epochs 1 --samples_per_benchmark 10"
echo ""
