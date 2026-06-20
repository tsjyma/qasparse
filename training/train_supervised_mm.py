#!/usr/bin/env python3
"""
Supervised Training for Multimodal QA-SparseVLM Classifier.

Uses pre-filtered data with BOTH question text AND image features
to predict the maximum tolerable sparsity level.

The vision tower from LLaVA is used to extract image features.
Training is still relatively fast since only the fusion MLP is trained
(vision tower and text embedder are frozen).

Usage:
    python train_supervised_mm.py --filtered_data <path> --epochs 30
"""

import os, sys, json, argparse
from typing import Dict, List
from collections import defaultdict, Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    LLAVA_MODEL_PATH, DATASET_ROOT, OUTPUT_DIR,
    DATASET_CONFIG,
    NUM_SPARSITY_LEVELS, SPARSITY_RATIOS, RETAIN_TOKN_VALUES,
    CLASSIFIER_HIDDEN_DIMS, CLASSIFIER_DROPOUT, QUESTION_POOLING,
    WANDB_PROJECT, WANDB_ENTITY, SPARSEVLM_PATH,
)
if SPARSEVLM_PATH not in sys.path:
    sys.path.insert(0, SPARSEVLM_PATH)
from classifier_multimodal import MultimodalClassifier


# ── Dataset ────────────────────────────────────────────

class MultimodalFilteredDataset(Dataset):
    """Loads questions + images from pre-filtered data using direct parquet access."""

    def __init__(self, filtered_json_path, split="train", split_ratio=0.9, seed=42):
        with open(filtered_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.config = data["config"]
        all_samples = data["samples"]

        np.random.seed(seed)
        indices = np.random.permutation(len(all_samples))
        split_idx = int(len(all_samples) * split_ratio)

        if split == "train":
            self.samples = [all_samples[i] for i in indices[:split_idx]]
        else:
            self.samples = [all_samples[i] for i in indices[split_idx:]]

        # Lazy-load parquet references (only open when needed)
        self._df_cache = {}
        self._id_col_cache = {}
        self._image_col_cache = {}
        print(f"[MMDataset] {split}: {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def _get_df(self, benchmark):
        """Lazy load parquet for a benchmark."""
        if benchmark in self._df_cache:
            return self._df_cache[benchmark]

        cfg = DATASET_CONFIG[benchmark]
        data_dir = os.path.join(DATASET_ROOT, cfg["data_dir"])
        pq_path = os.path.join(data_dir, cfg["question_parquet"])

        if '*' in pq_path:
            import glob
            files = sorted(glob.glob(pq_path))
            import pandas as pd
            df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        else:
            import pandas as pd
            df = pd.read_parquet(pq_path)

        self._df_cache[benchmark] = df
        self._id_col_cache[benchmark] = cfg.get("id_col")
        self._image_col_cache[benchmark] = cfg.get("image_col", "image")
        return df

    def _load_image(self, benchmark, original_id, idx):
        """Load image from parquet using original_id or index."""
        from dataset import array_to_image
        df = self._get_df(benchmark)
        id_col = self._id_col_cache[benchmark]
        img_col = self._image_col_cache[benchmark]

        row = None
        # Try original_id first
        if original_id and id_col:
            oid_str = str(original_id).split('#row')[0]  # strip row suffix
            matches = df[df[id_col].astype(str) == oid_str]
            if len(matches) > 0:
                row = matches.iloc[0]
        # Fallback: use index
        if row is None and idx < len(df):
            row = df.iloc[idx]

        if row is not None:
            return array_to_image(row[img_col])
        return Image.new('RGB', (336, 336), color=(128, 128, 128))

    def __getitem__(self, idx):
        s = self.samples[idx]
        try:
            image = self._load_image(s["benchmark"], s.get("original_id"), s["index"])
        except Exception:
            image = Image.new('RGB', (336, 336), color=(128, 128, 128))
        return {
            "question": s["question"],
            "label": s["max_passing_level"],
            "benchmark": s["benchmark"],
            "image": image,
        }


def collate_mm(batch):
    return {
        "questions": [item["question"] for item in batch],
        "labels": torch.tensor([item["label"] for item in batch], dtype=torch.long),
        "images": [item["image"] for item in batch],
        "benchmarks": [item["benchmark"] for item in batch],
    }


# ── Helpers ────────────────────────────────────────────

def set_seed(seed):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_wandb(args):
    key_file = os.environ.get("WANDB_KEY_FILE", "./wandb_key.txt")
    api_key = None
    if os.path.exists(key_file):
        with open(key_file) as f:
            api_key = f.read().strip()
    if api_key and args.wandb_mode != "disabled":
        os.environ["WANDB_API_KEY"] = api_key
        import wandb
        wandb.login(key=api_key, relogin=True)
        wandb.init(project=args.wandb_project, mode=args.wandb_mode,
                   config=vars(args))
        return wandb
    return None


# ── Argparse ───────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Multimodal supervised training")
    p.add_argument("--filtered_data", type=str, required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--warmup_epochs", type=int, default=2)
    p.add_argument("--model_path", type=str, default=LLAVA_MODEL_PATH)
    p.add_argument("--output_dir", type=str, default=os.path.join(OUTPUT_DIR, "supervised_mm"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--wandb_project", type=str, default="qa-sparsevlm-mm")
    p.add_argument("--wandb_mode", type=str, default="disabled")
    p.add_argument("--eval_every", type=int, default=100)
    p.add_argument("--save_every", type=int, default=400)
    return p.parse_args()


# ── Training ───────────────────────────────────────────

def load_models(model_path, device):
    """Load VLM, extract embed_tokens and vision_tower."""
    from llava.model.builder import load_pretrained_model
    from llava.utils import disable_torch_init
    from transformers import AutoTokenizer

    disable_torch_init()
    tokenizer_vlm, model, image_processor, _ = load_pretrained_model(
        model_path=model_path, model_base=None, model_name="llava_llama",
        device_map=device, dynamic_sparse=True,
    )

    embed_tokens = model.get_model().embed_tokens
    vision_tower = model.get_vision_tower()
    embed_dim = embed_tokens.weight.shape[1]

    # Get vision output dim
    dummy = torch.randn(1, 3, 336, 336).to(device=device, dtype=torch.float16)
    with torch.no_grad():
        vis_out = vision_tower(dummy)
    vision_dim = vis_out.shape[-1]
    print(f"[Setup] Vision dim: {vision_dim}, Embed dim: {embed_dim}")

    # Standard tokenizer for questions
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    for p in model.parameters():
        p.requires_grad = False
    model.eval()

    return embed_tokens, vision_tower, image_processor, tokenizer, embed_dim, vision_dim


@torch.no_grad()
def evaluate_mm(classifier, val_loader, tokenizer, image_processor, device, criterion):
    classifier.eval()
    total_loss = 0.0; total_correct = 0; total_samples = 0
    level_correct = defaultdict(int); level_total = defaultdict(int)

    for batch in val_loader:
        images = batch["images"]
        questions = batch["questions"]
        labels = batch["labels"].to(device)

        # Tokenize questions
        tok = tokenizer(questions, return_tensors="pt", padding=True,
                        truncation=True, max_length=256)
        q_ids = tok.input_ids.to(device)
        q_mask = tok.attention_mask.to(device)

        # Process images through vision tower
        from llava.mm_utils import process_images
        img_tensors = []
        for img in images:
            it = process_images([img], image_processor, classifier.vision_tower.config)[0]
            img_tensors.append(it)
        img_batch = torch.stack(img_tensors).to(device=device, dtype=torch.float16)

        # Forward
        q_emb = classifier.embed_question(q_ids, q_mask)
        v_emb = classifier.embed_vision(img_batch)
        logits, probs = classifier(q_emb, v_emb)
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
    }
    for lvl in sorted(level_total.keys()):
        metrics[f"val/acc_L{lvl}"] = level_correct[lvl] / max(level_total[lvl], 1)
    return metrics


def save_ckpt(classifier, output_dir, name):
    d = os.path.join(output_dir, name)
    os.makedirs(d, exist_ok=True)
    torch.save(classifier.state_dict(), os.path.join(d, "classifier.pt"))


def train(args):
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── Load models ──
    print("[Setup] Loading VLM (embed + vision tower)...")
    embed_tokens, vision_tower, image_processor, tokenizer, embed_dim, vision_dim = \
        load_models(args.model_path, device)

    # Suppress Efficiency INFO
    import logging
    log = logging.getLogger("llava.model.language_model.utils")
    log.handlers.clear(); log.propagate = False

    # ── Dataset ──
    train_ds = MultimodalFilteredDataset(args.filtered_data, "train", 0.9, args.seed)
    val_ds = MultimodalFilteredDataset(args.filtered_data, "val", 0.9, args.seed + 1)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               collate_fn=collate_mm, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             collate_fn=collate_mm, num_workers=0)

    # ── Classifier ──
    classifier = MultimodalClassifier(
        embed_tokens=embed_tokens, vision_tower=vision_tower,
        embed_dim=embed_dim, vision_dim=vision_dim,
        hidden_dims=CLASSIFIER_HIDDEN_DIMS, dropout=CLASSIFIER_DROPOUT,
        pooling=QUESTION_POOLING,
    ).to(device)
    classifier.train()

    criterion = nn.CrossEntropyLoss()
    trainable = [p for p in classifier.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup_steps)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps - warmup_steps))
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], milestones=[warmup_steps])

    # ── Wandb ──
    wandb_run = setup_wandb(args)
    use_wandb = wandb_run is not None

    os.makedirs(args.output_dir, exist_ok=True)
    global_step = 0; best_val_acc = 0.0

    print(f"\n{'='*60}")
    print(f" Multimodal Supervised Training")
    print(f"{'='*60}")
    print(f"  Train: {len(train_ds)}, Val: {len(val_ds)}")
    print(f"  Batch: {args.batch_size}, LR: {args.lr}, Epochs: {args.epochs}")
    print(f"  Vision dim: {vision_dim}, Embed dim: {embed_dim}")
    print(f"{'='*60}\n")

    for epoch in range(args.epochs):
        epoch_loss = 0.0; epoch_acc = 0.0; n_steps = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")

        for batch in pbar:
            images = batch["images"]
            tok = tokenizer(batch["questions"], return_tensors="pt", padding=True,
                            truncation=True, max_length=256)
            q_ids = tok.input_ids.to(device)
            q_mask = tok.attention_mask.to(device)
            labels = batch["labels"].to(device)

            # Process images
            from llava.mm_utils import process_images
            img_tensors = []
            for img in images:
                it = process_images([img], image_processor, classifier.vision_tower.config)[0]
                img_tensors.append(it)
            img_batch = torch.stack(img_tensors).to(device=device, dtype=torch.float16)

            # Forward
            q_emb = classifier.embed_question(q_ids, q_mask)
            v_emb = classifier.embed_vision(img_batch)
            logits, probs = classifier(q_emb, v_emb)
            loss = criterion(logits, labels)
            acc = (logits.argmax(-1) == labels).float().mean()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
            optimizer.step()
            scheduler.step()

            global_step += 1; n_steps += 1
            epoch_loss += loss.item(); epoch_acc += acc.item()

            pbar.set_postfix({'loss': f'{loss.item():.3f}', 'acc': f'{acc.item():.2f}'})

            if use_wandb and global_step % 20 == 0:
                wandb_run.log({"train/loss": loss.item(), "train/acc": acc.item(),
                               "train/lr": scheduler.get_last_lr()[0], "step": global_step})

            if global_step % args.eval_every == 0:
                metrics = evaluate_mm(classifier, val_loader, tokenizer, image_processor, device, criterion)
                if use_wandb:
                    wandb_run.log({**metrics, "step": global_step})
                print(f"  [Eval @{global_step}] loss={metrics['val/loss']:.4f} acc={metrics['val/accuracy']:.4f}")
                if metrics["val/accuracy"] > best_val_acc:
                    best_val_acc = metrics["val/accuracy"]
                    save_ckpt(classifier, args.output_dir, "best")
                    print(f"  -> New best! ({best_val_acc:.4f})")

            if global_step % args.save_every == 0:
                save_ckpt(classifier, args.output_dir, f"step_{global_step}")

        avg_loss = epoch_loss / max(n_steps, 1)
        avg_acc = epoch_acc / max(n_steps, 1)
        print(f"[Epoch {epoch+1}] loss={avg_loss:.4f} acc={avg_acc:.4f}")
        save_ckpt(classifier, args.output_dir, f"epoch_{epoch+1}")

    save_ckpt(classifier, args.output_dir, "final")
    print(f"\nDone. Best val acc: {best_val_acc:.4f}")
    if use_wandb:
        wandb_run.finish()


if __name__ == "__main__":
    train(parse_args())
