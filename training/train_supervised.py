#!/usr/bin/env python3
"""
Supervised Training for QA-SparseVLM Classifier.

Uses pre-filtered data (from prefilter_data.py) where each question has been
labeled with its maximum tolerable pruning level (0-4). Trains the classifier
via standard cross-entropy loss to predict the appropriate sparsity level
directly from question text.

This is a lightweight alternative to REINFORCE training:
  - No VLM inference during training → much faster (minutes vs hours)
  - Stable cross-entropy loss → no reward variance
  - Directly learns difficulty → sparsity mapping

The classifier architecture is identical to the REINFORCE version,
so checkpoints can be used interchangeably for evaluation.

Usage:
    # Train on pre-filtered data
    python train_supervised.py --filtered_data checkpoints/data/filtered/filtered_robust_*.json

    # Train with class weights to balance level distribution
    python train_supervised.py --filtered_data <path> --balance_levels

    # Quick test
    python train_supervised.py --filtered_data <path> --epochs 3 --debug
"""

import os, sys, json, argparse, time, math
from typing import Dict, List, Optional, Tuple
from collections import defaultdict, Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    LLAVA_MODEL_PATH, OUTPUT_DIR,
    NUM_SPARSITY_LEVELS, SPARSITY_RATIOS, RETAIN_TOKN_VALUES,
    CLASSIFIER_HIDDEN_DIMS, CLASSIFIER_DROPOUT, QUESTION_POOLING,
    WANDB_PROJECT, WANDB_ENTITY,
)
from classifier import QuestionToSparsityClassifier


# ──────────────────────────────────────────────────────────────
# Dataset for Supervised Training
# ──────────────────────────────────────────────────────────────

class FilteredLabelDataset(Dataset):
    """
    Dataset that loads pre-filtered questions with their max pruning level labels.

    Each sample contains:
      - question: raw question text
      - label: max_passing_level (0-4), the highest sparsity level where
               the VLM answered correctly in ≥3/4 trials.
      - benchmark: source benchmark name (for logging)
    """

    def __init__(self, filtered_json_path: str, split: str = "train",
                 split_ratio: float = 0.9, seed: int = 42):
        with open(filtered_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.config = data["config"]
        all_samples = data["samples"]

        # Train/val split
        np.random.seed(seed)
        indices = np.random.permutation(len(all_samples))
        split_idx = int(len(all_samples) * split_ratio)

        if split == "train":
            self.samples = [all_samples[i] for i in indices[:split_idx]]
        else:
            self.samples = [all_samples[i] for i in indices[split_idx:]]

        # Compute label distribution
        self.label_counts = Counter(s["max_passing_level"] for s in self.samples)
        print(f"[FilteredLabelDataset] {split}: {len(self.samples)} samples")
        print(f"  Label distribution: {dict(sorted(self.label_counts.items()))}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        s = self.samples[idx]
        return {
            "question": s["question"],
            "label": s["max_passing_level"],
            "benchmark": s["benchmark"],
            "max_sparsity_ratio": s["max_sparsity_ratio"],
        }

    def get_class_weights(self) -> torch.Tensor:
        """Compute inverse-frequency class weights for balanced loss."""
        total = len(self.samples)
        weights = []
        for level in range(NUM_SPARSITY_LEVELS):
            count = self.label_counts.get(level, 0)
            if count > 0:
                weights.append(total / (NUM_SPARSITY_LEVELS * count))
            else:
                weights.append(0.0)  # No samples for this level
        return torch.tensor(weights, dtype=torch.float32)


def collate_supervised(batch: List[Dict]) -> Dict:
    """Collate function for supervised training batches."""
    return {
        "questions": [item["question"] for item in batch],
        "labels": torch.tensor([item["label"] for item in batch], dtype=torch.long),
        "benchmarks": [item["benchmark"] for item in batch],
        "max_sparsity_ratios": [item["max_sparsity_ratio"] for item in batch],
    }


# ──────────────────────────────────────────────────────────────
# Wandb Setup
# ──────────────────────────────────────────────────────────────

def setup_wandb(args, class_weights=None):
    """Initialize wandb logging."""
    key_file = os.environ.get("WANDB_KEY_FILE", "./wandb_key.txt")
    api_key = None

    if os.path.exists(key_file):
        with open(key_file) as f:
            api_key = f.read().strip()

    if api_key and args.wandb_mode != "disabled":
        os.environ["WANDB_API_KEY"] = api_key
        try:
            import wandb
            wandb.login(key=api_key, relogin=True)
            config_dict = {
                **vars(args),
                "num_sparsity_levels": NUM_SPARSITY_LEVELS,
                "sparsity_ratios": SPARSITY_RATIOS,
            }
            if class_weights is not None:
                config_dict["class_weights"] = class_weights.tolist()
            wandb.init(
                project=args.wandb_project,
                entity=args.wandb_entity,
                mode=args.wandb_mode,
                config=config_dict,
            )
            return wandb
        except ImportError:
            print("[Warning] wandb not installed, logging disabled")
            return None
    return None


# ──────────────────────────────────────────────────────────────
# Argparse
# ──────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Supervised training for QA-SparseVLM classifier")
    p.add_argument("--filtered_data", type=str, required=True,
                   help="Path to pre-filtered data JSON (from prefilter_data.py)")
    p.add_argument("--epochs", type=int, default=20,
                   help="Number of training epochs (default: 20)")
    p.add_argument("--batch_size", type=int, default=32,
                   help="Batch size (default: 32, no VLM inference needed)")
    p.add_argument("--lr", type=float, default=1e-3,
                   help="Learning rate (default: 1e-3, higher than RL since no VLM)")
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--warmup_epochs", type=int, default=2)
    p.add_argument("--balance_levels", action="store_true",
                   help="Use class weights to balance sparse/frequent levels")
    p.add_argument("--model_path", type=str, default=LLAVA_MODEL_PATH)
    p.add_argument("--output_dir", type=str, default=os.path.join(OUTPUT_DIR, "supervised"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--wandb_project", type=str, default="qa-sparsevlm-supervised")
    p.add_argument("--wandb_entity", type=str, default=WANDB_ENTITY)
    p.add_argument("--wandb_mode", type=str, default="online",
                   choices=["online", "offline", "disabled"])
    p.add_argument("--eval_every", type=int, default=50,
                   help="Evaluate every N steps")
    p.add_argument("--save_every", type=int, default=200,
                   help="Save checkpoint every N steps")
    p.add_argument("--debug", action="store_true",
                   help="Debug mode: random embeddings, no VLM loaded")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────────

def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_embed_tokens(model_path: str, device: str = "cuda"):
    """Load only the LLM's embedding layer from the VLM checkpoint."""
    from llava.model.builder import load_pretrained_model
    from llava.utils import disable_torch_init
    disable_torch_init()
    _, model, _, _ = load_pretrained_model(
        model_path=model_path, model_base=None, model_name="llava_llama",
        device_map=device, dynamic_sparse=True,
    )
    embed_tokens = model.get_model().embed_tokens
    embed_dim = embed_tokens.weight.shape[1]
    # Freeze and keep on device
    for p in embed_tokens.parameters():
        p.requires_grad = False
    # We don't need the full model anymore, but keep it to avoid GC issues
    return embed_tokens, embed_dim, model


@torch.no_grad()
def evaluate_supervised(classifier, val_loader, tokenizer, device, criterion):
    """Evaluate classification accuracy and loss on validation set."""
    classifier.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    level_correct = defaultdict(int)
    level_total = defaultdict(int)

    for batch in val_loader:
        tok = tokenizer(batch["questions"], return_tensors="pt",
                        padding=True, truncation=True, max_length=256)
        q_ids = tok.input_ids.to(device)
        q_mask = tok.attention_mask.to(device)
        labels = batch["labels"].to(device)

        q_emb = classifier.embed_question(q_ids, q_mask)
        logits, probs = classifier(q_emb)
        loss = criterion(logits, labels)

        total_loss += loss.item() * len(labels)
        preds = logits.argmax(dim=-1)
        total_correct += (preds == labels).sum().item()
        total_samples += len(labels)

        for i in range(len(labels)):
            lvl = labels[i].item()
            level_total[lvl] += 1
            if preds[i] == labels[i]:
                level_correct[lvl] += 1

    classifier.train()
    metrics = {
        "val/loss": total_loss / max(total_samples, 1),
        "val/accuracy": total_correct / max(total_samples, 1),
        "val/samples": total_samples,
    }
    for lvl in sorted(level_total.keys()):
        metrics[f"val/acc_level_{lvl}"] = level_correct[lvl] / max(level_total[lvl], 1)
        metrics[f"val/count_level_{lvl}"] = level_total[lvl]
    return metrics


def save_ckpt(classifier, output_dir, name):
    save_dir = os.path.join(output_dir, name)
    os.makedirs(save_dir, exist_ok=True)
    torch.save(classifier.state_dict(), os.path.join(save_dir, "classifier.pt"))
    print(f"  Checkpoint saved to {save_dir}/classifier.pt")


def train(args):
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── Load embedding layer ───────────────────────────
    if not args.debug:
        print("[Setup] Loading VLM embedding layer...")
        embed_tokens, embed_dim, vlm_model = load_embed_tokens(args.model_path, device)
        # Also get tokenizer for question tokenization
        from llava.model.builder import load_pretrained_model
        from llava.utils import disable_torch_init
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model_path)
        print(f"[Setup] Embedding dim: {embed_dim}")
    else:
        print("[Setup] DEBUG MODE — random embeddings")
        embed_dim = 4096
        embed_tokens = nn.Embedding(32000, embed_dim, padding_idx=0).to(device)
        for p in embed_tokens.parameters():
            p.requires_grad = False
        from transformers import AutoTokenizer
        try:
            tokenizer = AutoTokenizer.from_pretrained(args.model_path)
        except Exception:
            tokenizer = None

    # ── Dataset ────────────────────────────────────────
    print(f"[Setup] Loading filtered data from {args.filtered_data}...")
    train_dataset = FilteredLabelDataset(args.filtered_data, split="train",
                                          split_ratio=0.9, seed=args.seed)
    val_dataset = FilteredLabelDataset(args.filtered_data, split="val",
                                        split_ratio=0.9, seed=args.seed)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                               shuffle=True, collate_fn=collate_supervised,
                               num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                             shuffle=False, collate_fn=collate_supervised,
                             num_workers=0)

    # ── Classifier ─────────────────────────────────────
    classifier = QuestionToSparsityClassifier(
        embed_tokens=embed_tokens, embed_dim=embed_dim,
        hidden_dims=CLASSIFIER_HIDDEN_DIMS,
        num_levels=NUM_SPARSITY_LEVELS,
        dropout=CLASSIFIER_DROPOUT, pooling=QUESTION_POOLING,
    ).to(device)
    classifier.train()

    # ── Loss function ──────────────────────────────────
    if args.balance_levels:
        class_weights = train_dataset.get_class_weights().to(device)
        print(f"[Setup] Class weights: {class_weights.tolist()}")
    else:
        class_weights = None
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # ── Optimizer & Scheduler ──────────────────────────
    trainable_params = [p for p in classifier.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr,
                                   weight_decay=args.weight_decay)
    steps_per_epoch = len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, total_iters=warmup_steps)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_steps - warmup_steps))
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, [warmup, cosine], milestones=[warmup_steps])

    # ── Wandb ──────────────────────────────────────────
    wandb_run = setup_wandb(args, class_weights)
    use_wandb = wandb_run is not None

    # ── Training State ─────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)
    global_step = 0
    best_val_acc = 0.0

    print(f"\n{'='*60}")
    print(f" Supervised Training — QA-SparseVLM Classifier")
    print(f"{'='*60}")
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Val samples:   {len(val_dataset)}")
    print(f"  Sparsity levels: {NUM_SPARSITY_LEVELS} ({SPARSITY_RATIOS})")
    print(f"  Class weights: {args.balance_levels}")
    print(f"  Epochs: {args.epochs}, Batch: {args.batch_size}, LR: {args.lr}")
    print(f"  Total steps: {total_steps}")
    print(f"{'='*60}\n")

    # ── Training Loop ──────────────────────────────────
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        epoch_acc = 0.0
        n_steps = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for batch in pbar:
            # Tokenize questions
            if tokenizer is not None:
                tok = tokenizer(batch["questions"], return_tensors="pt",
                                padding=True, truncation=True, max_length=256)
                q_ids = tok.input_ids.to(device)
                q_mask = tok.attention_mask.to(device)
            else:
                q_ids = torch.randint(0, 1000, (len(batch["questions"]), 20)).to(device)
                q_mask = torch.ones_like(q_ids)

            labels = batch["labels"].to(device)

            # Forward
            q_emb = classifier.embed_question(q_ids, q_mask)
            logits, probs = classifier(q_emb)
            loss = criterion(logits, labels)

            # Accuracy
            preds = logits.argmax(dim=-1)
            acc = (preds == labels).float().mean()

            # Backward
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
            optimizer.step()
            scheduler.step()

            global_step += 1
            n_steps += 1
            epoch_loss += loss.item()
            epoch_acc += acc.item()

            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{acc.item():.3f}',
                'lr': f'{scheduler.get_last_lr()[0]:.2e}',
            })

            # Logging
            if use_wandb and global_step % 10 == 0:
                wandb_run.log({
                    "train/loss": loss.item(),
                    "train/accuracy": acc.item(),
                    "train/lr": scheduler.get_last_lr()[0],
                    "train/global_step": global_step,
                    "train/epoch": epoch + n_steps / max(steps_per_epoch, 1),
                })

            # Evaluation
            if global_step % args.eval_every == 0:
                val_metrics = evaluate_supervised(
                    classifier, val_loader, tokenizer, device, criterion)
                if use_wandb:
                    wandb_run.log({**val_metrics, "train/global_step": global_step})
                print(f"\n  [Eval @{global_step}] loss={val_metrics['val/loss']:.4f} "
                      f"acc={val_metrics['val/accuracy']:.3f}")

                if val_metrics["val/accuracy"] > best_val_acc:
                    best_val_acc = val_metrics["val/accuracy"]
                    save_ckpt(classifier, args.output_dir, "best")
                    print(f"  -> New best! (acc={best_val_acc:.4f})")

            # Save checkpoint
            if global_step % args.save_every == 0:
                save_ckpt(classifier, args.output_dir, f"step_{global_step}")

        # End of epoch
        avg_loss = epoch_loss / max(n_steps, 1)
        avg_acc = epoch_acc / max(n_steps, 1)
        print(f"[Epoch {epoch+1}] loss={avg_loss:.4f} acc={avg_acc:.3f}")

        # Epoch-level validation
        val_metrics = evaluate_supervised(
            classifier, val_loader, tokenizer, device, criterion)
        print(f"  Val: loss={val_metrics['val/loss']:.4f} acc={val_metrics['val/accuracy']:.3f}")
        for lvl in sorted([int(k.split('_')[-1]) for k in val_metrics if 'acc_level' in k]):
            print(f"    Level {lvl}: {val_metrics.get(f'val/acc_level_{lvl}', 0):.3f} "
                  f"({val_metrics.get(f'val/count_level_{lvl}', 0)} samples)")

        if use_wandb:
            wandb_run.log({**val_metrics, "train/epoch": epoch + 1})

        if val_metrics["val/accuracy"] > best_val_acc:
            best_val_acc = val_metrics["val/accuracy"]
            save_ckpt(classifier, args.output_dir, "best")
            print(f"  -> New best! (acc={best_val_acc:.4f})")

        save_ckpt(classifier, args.output_dir, f"epoch_{epoch+1}")

    # ── Final ──────────────────────────────────────────
    save_ckpt(classifier, args.output_dir, "final")
    print(f"\n{'='*60}")
    print(f" Training Complete")
    print(f"{'='*60}")
    print(f"  Best val accuracy: {best_val_acc:.4f}")
    print(f"  Checkpoints: {args.output_dir}/")
    print(f"\n  To evaluate:")
    print(f"    python evaluate.py --classifier_path {args.output_dir}/best/classifier.pt")

    if use_wandb:
        wandb_run.finish()


if __name__ == "__main__":
    args = parse_args()
    train(args)
