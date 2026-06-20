#!/usr/bin/env python3
"""
Comprehensive Evaluation for QA-SparseVLM Classifiers.

Evaluates multiple methods across all 7 benchmarks:
  1. No pruning (baseline upper bound)
  2. Text-only classifier (supervised)
  3. Multimodal classifier (text + vision)
  4. SparseVLM at fixed sparsity (matched to multimodal avg)

Metrics per question: accuracy, sparsity level, retain_tokn
Aggregated: per-dataset sparsity distribution, accuracy vs sparsity curves

Usage:
    python evaluate_full.py --output_dir eval_results/
"""

import os, sys, json, argparse, time
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
from datetime import datetime

import torch
import numpy as np
from tqdm import tqdm
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    LLAVA_MODEL_PATH, DATASET_ROOT, OUTPUT_DIR,
    BENCHMARKS, SPARSITY_RATIOS, RETAIN_TOKN_VALUES,
    NUM_SPARSITY_LEVELS, SPARSEVLM_ENV_VAR,
    CLASSIFIER_HIDDEN_DIMS, CLASSIFIER_DROPOUT, QUESTION_POOLING,
    SPARSEVLM_PATH,
)
if SPARSEVLM_PATH not in sys.path:
    sys.path.insert(0, SPARSEVLM_PATH)
from classifier import QuestionToSparsityClassifier
from classifier_multimodal import MultimodalClassifier
from dataset import BenchmarkDataset
from training.train_classifier import process_single_sample, answer_match
from eval_match import official_answer_match
import llava.model.language_model.score as sparsescore


def parse_args():
    p = argparse.ArgumentParser(description="Comprehensive evaluation")
    p.add_argument("--text_ckpt", type=str, default=None,
                   help="Path to text-only classifier checkpoint")
    p.add_argument("--mm_ckpt", type=str, default=None,
                   help="Path to multimodal classifier checkpoint (full data)")
    p.add_argument("--mm_ckpt_1of5", type=str, default=None,
                   help="Path to multimodal classifier checkpoint (1/5 data)")
    p.add_argument("--model_path", type=str, default=LLAVA_MODEL_PATH)
    p.add_argument("--dataset_root", type=str, default=DATASET_ROOT)
    p.add_argument("--output_dir", type=str, default=os.path.join(OUTPUT_DIR, "eval_full"))
    p.add_argument("--benchmarks", nargs="+", default=BENCHMARKS)
    p.add_argument("--gqa_max", type=int, default=500,
                   help="Max GQA questions to evaluate (default: 500)")
    p.add_argument("--per_benchmark_max", type=int, default=100,
                   help="Max questions per other benchmark (default: 100)")
    p.add_argument("--max_new_tokens", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def set_sparsity(retain_tokn):
    from config import get_sparse_token_profile
    os.environ[SPARSEVLM_ENV_VAR] = str(retain_tokn)
    sparsescore.RETAIN_TOKN = retain_tokn
    if retain_tokn not in sparsescore.sparse_token_dict:
        sparsescore.sparse_token_dict[retain_tokn] = get_sparse_token_profile(retain_tokn)


# ── Data Loading ────────────────────────────────────────

def load_eval_data(args):
    """Load evaluation samples from all benchmarks."""
    all_samples = []
    per_bm_counts = {}
    for bm in args.benchmarks:
        try:
            max_n = args.gqa_max if bm == "GQA" else args.per_benchmark_max
            ds = BenchmarkDataset(benchmark_name=bm, max_samples=max_n)
            count = len(ds)
            per_bm_counts[bm] = count
            for idx in range(count):
                all_samples.append((bm, idx, ds[idx]))
            print(f"  [{bm:15s}] {count} samples")
        except Exception as e:
            print(f"  [{bm:15s}] SKIP: {e}")
    print(f"  Total: {len(all_samples)} questions")
    return all_samples, per_bm_counts


# ── Model Loading ───────────────────────────────────────

def load_vlm(model_path, device):
    from llava.model.builder import load_pretrained_model
    from llava.utils import disable_torch_init
    import logging
    logging.getLogger("llava.model.language_model.utils").handlers.clear()
    disable_torch_init()
    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path=model_path, model_base=None, model_name="llava_llama",
        device_map=device, dynamic_sparse=True)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    # Suppress INFO
    log = logging.getLogger("llava.model.language_model.utils")
    log.handlers.clear(); log.propagate = False
    return model, tokenizer, image_processor


def load_text_classifier(model, ckpt_path, device):
    """Load text classifier, auto-detecting architecture from checkpoint."""
    embed_tokens = model.get_model().embed_tokens
    embed_dim = embed_tokens.weight.shape[1]

    # Auto-detect architecture from checkpoint
    ckpt = torch.load(ckpt_path, map_location="cpu")
    # Find hidden dims by inspecting MLP layer shapes
    linear_shapes = {}
    for k, v in ckpt.items():
        if k.startswith("mlp.") and k.endswith(".weight"):
            idx = int(k.split(".")[1])
            linear_shapes[idx] = (v.shape[0], v.shape[1])  # (out, in)

    # Reconstruct hidden_dims from shapes
    sorted_idx = sorted(linear_shapes.keys())
    hidden_dims = []
    for i in sorted_idx[:-1]:  # all except last (output layer)
        hidden_dims.append(linear_shapes[i][0])
    print(f"  Auto-detected hidden_dims: {hidden_dims}")

    c = QuestionToSparsityClassifier(
        embed_tokens=embed_tokens, embed_dim=embed_dim,
        hidden_dims=hidden_dims,
        num_levels=NUM_SPARSITY_LEVELS,
        dropout=0.0, pooling=QUESTION_POOLING,
    ).to(device)
    c.load_state_dict(ckpt, strict=True)
    c.eval()
    return c


def load_mm_classifier(model, ckpt_path, device):
    """Load multimodal classifier, auto-detecting architecture."""
    embed_tokens = model.get_model().embed_tokens
    vision_tower = model.get_vision_tower()
    embed_dim = embed_tokens.weight.shape[1]
    # Get vision dim
    dummy = torch.randn(1, 3, 336, 336).to(device=device, dtype=torch.float16)
    with torch.no_grad():
        vis_out = vision_tower(dummy)
    vision_dim = vis_out.shape[-1]

    # Auto-detect architecture
    ckpt = torch.load(ckpt_path, map_location="cpu")
    linear_shapes = {}
    for k, v in ckpt.items():
        if k.startswith("mlp.") and k.endswith(".weight"):
            idx = int(k.split(".")[1])
            linear_shapes[idx] = (v.shape[0], v.shape[1])
    sorted_idx = sorted(linear_shapes.keys())
    hidden_dims = [linear_shapes[i][0] for i in sorted_idx[:-1]]
    print(f"  Auto-detected hidden_dims: {hidden_dims}")

    c = MultimodalClassifier(
        embed_tokens=embed_tokens, vision_tower=vision_tower,
        embed_dim=embed_dim, vision_dim=vision_dim,
        hidden_dims=hidden_dims,
        num_levels=NUM_SPARSITY_LEVELS,
        dropout=0.0, pooling=QUESTION_POOLING,
    ).to(device)
    c.load_state_dict(ckpt, strict=True)
    c.eval()
    return c


# ── Evaluation Methods ──────────────────────────────────

def evaluate_nopruning(model, tokenizer, image_processor, samples, args):
    """Baseline: no pruning (retain=576)."""
    results = []
    for bm, idx, s in tqdm(samples, desc="NoPrune"):
        set_sparsity(576)
        pred = process_single_sample(model, tokenizer, image_processor,
                                      s["image"], s["question"], 576,
                                      max_new_tokens=args.max_new_tokens,
                                      temperature=0.0, benchmark=bm)
        acc = official_answer_match(pred, s["answer"], bm)
        results.append({"benchmark": bm, "idx": idx, "acc": acc,
                        "sparsity": 0.0, "retain_tokn": 576,
                        "pred": pred[:200], "gt": str(s["answer"])[:200]})
        torch.cuda.empty_cache()
    return results


def evaluate_text_classifier(classifier, model, tokenizer, image_processor,
                              samples, args, device):
    """Text-only classifier: predict level from question text."""
    results = []
    for bm, idx, s in tqdm(samples, desc="TextCLS"):
        tok = tokenizer(s["question"], return_tensors="pt",
                        truncation=True, max_length=256)
        q_ids = tok.input_ids.to(device)
        q_mask = torch.ones_like(q_ids)
        with torch.no_grad():
            q_emb = classifier.embed_question(q_ids, q_mask)
            logits, probs = classifier(q_emb)
            action = classifier.select_action(probs, deterministic=True)
            level = action.item()
        retain = classifier.get_retain_tokn(level)
        sparsity = classifier.get_sparsity_ratio(level)
        set_sparsity(retain)
        pred = process_single_sample(model, tokenizer, image_processor,
                                      s["image"], s["question"], retain,
                                      max_new_tokens=args.max_new_tokens,
                                      temperature=0.0, benchmark=bm)
        acc = official_answer_match(pred, s["answer"], bm)
        results.append({"benchmark": bm, "idx": idx, "acc": acc,
                        "sparsity": sparsity, "retain_tokn": retain,
                        "level": level, "pred": pred[:200],
                        "gt": str(s["answer"])[:200]})
        torch.cuda.empty_cache()
    return results


def evaluate_mm_classifier(classifier, model, tokenizer, image_processor,
                            samples, args, device):
    """Multimodal classifier: predict level from question + image."""
    from llava.mm_utils import process_images
    results = []
    for bm, idx, s in tqdm(samples, desc="MM_CLS"):
        tok = tokenizer(s["question"], return_tensors="pt",
                        truncation=True, max_length=256)
        q_ids = tok.input_ids.to(device)
        q_mask = torch.ones_like(q_ids)
        # Process image
        img_tensor = process_images([s["image"]], image_processor,
                                     classifier.vision_tower.config)[0]
        img_tensor = img_tensor.unsqueeze(0).to(device=device, dtype=torch.float16)
        with torch.no_grad():
            q_emb = classifier.embed_question(q_ids, q_mask)
            v_emb = classifier.embed_vision(img_tensor)
            logits, probs = classifier(q_emb, v_emb)
            action = classifier.select_action(probs, deterministic=True)
            level = action.item()
        retain = classifier.get_retain_tokn(level)
        sparsity = classifier.get_sparsity_ratio(level)
        set_sparsity(retain)
        pred = process_single_sample(model, tokenizer, image_processor,
                                      s["image"], s["question"], retain,
                                      max_new_tokens=args.max_new_tokens,
                                      temperature=0.0, benchmark=bm)
        acc = official_answer_match(pred, s["answer"], bm)
        results.append({"benchmark": bm, "idx": idx, "acc": acc,
                        "sparsity": sparsity, "retain_tokn": retain,
                        "level": level, "pred": pred[:200],
                        "gt": str(s["answer"])[:200]})
        torch.cuda.empty_cache()
    return results


def evaluate_fixed_sparsity(model, tokenizer, image_processor,
                             samples, retain_tokn, args):
    """Baseline: fixed SparseVLM at a specific retention level."""
    sparsity = round(1 - retain_tokn / 576, 4)
    results = []
    set_sparsity(retain_tokn)
    for bm, idx, s in tqdm(samples, desc=f"Fixed({retain_tokn})"):
        pred = process_single_sample(model, tokenizer, image_processor,
                                      s["image"], s["question"], retain_tokn,
                                      max_new_tokens=args.max_new_tokens,
                                      temperature=0.0, benchmark=bm)
        acc = official_answer_match(pred, s["answer"], bm)
        results.append({"benchmark": bm, "idx": idx, "acc": acc,
                        "sparsity": sparsity, "retain_tokn": retain_tokn,
                        "level": -1, "pred": pred[:200],
                        "gt": str(s["answer"])[:200]})
        torch.cuda.empty_cache()
    return results


def get_level_distribution(results):
    """Extract empirical level distribution from classifier results."""
    from collections import Counter
    cnt = Counter(r["level"] for r in results if r.get("level", -1) >= 0)
    total = sum(cnt.values())
    probs = [cnt.get(i, 0) / max(total, 1) for i in range(NUM_SPARSITY_LEVELS)]
    return probs


def evaluate_random_sparsity(model, tokenizer, image_processor,
                              samples, level_probs, args, seed_offset=0):
    """Random baseline: sample sparsity levels i.i.d. from given distribution."""
    import random
    rng = random.Random(args.seed + seed_offset)
    results = []
    levels = list(range(NUM_SPARSITY_LEVELS))
    for bm, idx, s in tqdm(samples, desc="Random"):
        level = rng.choices(levels, weights=level_probs, k=1)[0]
        retain = RETAIN_TOKN_VALUES[level]
        sparsity = SPARSITY_RATIOS[level]
        set_sparsity(retain)
        pred = process_single_sample(model, tokenizer, image_processor,
                                      s["image"], s["question"], retain,
                                      max_new_tokens=args.max_new_tokens,
                                      temperature=0.0, benchmark=bm)
        acc = official_answer_match(pred, s["answer"], bm)
        results.append({"benchmark": bm, "idx": idx, "acc": acc,
                        "sparsity": sparsity, "retain_tokn": retain,
                        "level": level, "pred": pred[:200],
                        "gt": str(s["answer"])[:200]})
        torch.cuda.empty_cache()
    return results


# ── Collapsed (5→2 level) Evaluation ────────────────────

# Collapse mapping: L0(retain=576)→L1(192), L3(32)/L4(16)→L2(64)
COLLAPSE_MAP = {0: 1, 1: 1, 2: 2, 3: 2, 4: 2}


def get_collapsed_distribution(mm_results):
    """Get 2-level distribution after collapsing MM predictions."""
    from collections import Counter
    cnt = Counter()
    for mr in mm_results:
        orig_level = mr.get("level", -1)
        if orig_level < 0:
            continue
        cnt[COLLAPSE_MAP.get(orig_level, orig_level)] += 1
    total = sum(cnt.values())
    probs = [cnt.get(i, 0) / max(total, 1) for i in range(NUM_SPARSITY_LEVELS)]
    return probs


def evaluate_collapsed(model, tokenizer, image_processor, samples,
                        mm_results, args):
    """Re-evaluate with collapsed MM predictions: L0→L1, L3/L4→L2."""
    results = []
    for (bm, idx, s), mr in tqdm(zip(samples, mm_results), desc="MM_5to2",
                                   total=len(samples)):
        orig_level = mr["level"]
        level = COLLAPSE_MAP.get(orig_level, orig_level)
        retain = RETAIN_TOKN_VALUES[level]
        sparsity = SPARSITY_RATIOS[level]
        set_sparsity(retain)
        pred = process_single_sample(model, tokenizer, image_processor,
                                      s["image"], s["question"], retain,
                                      max_new_tokens=args.max_new_tokens,
                                      temperature=0.0, benchmark=bm)
        acc = official_answer_match(pred, s["answer"], bm)
        results.append({"benchmark": bm, "idx": idx, "acc": acc,
                        "sparsity": sparsity, "retain_tokn": retain,
                        "level": level,
                        "pred": pred[:200], "gt": str(s["answer"])[:200]})
        torch.cuda.empty_cache()
    return results


# ── Aggregation ─────────────────────────────────────────

def aggregate(results, name, per_bm_counts):
    """Compute per-dataset and overall stats including level distributions."""
    import math
    stats = {"method": name, "per_dataset": {}, "overall": {}}
    total_acc = 0; total_sparsity = 0; total_count = 0
    total_retain_sq = 0.0  # sum of retain_tokn² for RMS
    level_dist = defaultdict(int)

    for bm in sorted(set(r["benchmark"] for r in results)):
        bm_results = [r for r in results if r["benchmark"] == bm]
        n = len(bm_results)
        acc = sum(r["acc"] for r in bm_results) / max(n, 1)
        sp = sum(r["sparsity"] for r in bm_results) / max(n, 1)
        retain_mean = 576 * (1 - sp)
        # RMS (quadratic mean) of retain_tokn — preserves total compute budget
        retain_rms = math.sqrt(sum(r["retain_tokn"]**2 for r in bm_results) / max(n, 1))
        # Per-dataset level distribution
        bm_levels = defaultdict(int)
        bm_acc_by_level = defaultdict(list)
        for r in bm_results:
            lvl = r.get("level", -1)
            if lvl >= 0:
                bm_levels[lvl] += 1
                bm_acc_by_level[lvl].append(r["acc"])
        bm_level_acc = {str(l): round(sum(v)/max(len(v),1), 4) for l, v in bm_acc_by_level.items()}

        stats["per_dataset"][bm] = {
            "count": n, "accuracy": round(acc, 4),
            "avg_sparsity": round(sp, 4), "avg_retain": round(retain_mean, 0),
            "avg_retain_rms": round(retain_rms, 0),
            "level_distribution": {str(k): v for k, v in sorted(bm_levels.items())},
            "accuracy_by_level": bm_level_acc,
        }
        total_acc += sum(r["acc"] for r in bm_results)
        total_sparsity += sum(r["sparsity"] for r in bm_results)
        total_count += n
        total_retain_sq += sum(r["retain_tokn"]**2 for r in bm_results)
        for r in bm_results:
            if "level" in r and r["level"] >= 0:
                level_dist[r["level"]] += 1
                stats.setdefault("acc_by_level", defaultdict(list))[r["level"]].append(r["acc"])

    # Overall accuracy by level
    overall_acc_by_level = {}
    if "acc_by_level" in stats:
        overall_acc_by_level = {str(l): round(sum(v)/max(len(v),1), 4)
                                for l, v in stats["acc_by_level"].items()}

    stats["overall"] = {
        "count": total_count,
        "accuracy": round(total_acc / max(total_count, 1), 4),
        "avg_sparsity": round(total_sparsity / max(total_count, 1), 4),
        "avg_retain": round(576 * (1 - total_sparsity / max(total_count, 1)), 0),
        "avg_retain_rms": round(math.sqrt(total_retain_sq / max(total_count, 1)), 0),
        "level_distribution": {str(k): v for k, v in sorted(level_dist.items())},
        "accuracy_by_level": overall_acc_by_level,
    }
    return stats


# ── Report Generation ───────────────────────────────────

def generate_report(all_stats, output_dir):
    """Generate comprehensive markdown report."""
    report = []
    report.append("# QA-SparseVLM Evaluation Report")
    report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # ── Overall Summary ──
    report.append("## Overall Results\n")
    report.append("| Method | Accuracy | Avg Sparsity | Avg Retain | RMS Retain |")
    report.append("|--------|----------|-------------|------------|------------|")
    for s in all_stats:
        o = s["overall"]
        rms = o.get("avg_retain_rms", "-")
        report.append(f"| {s['method']} | {o['accuracy']:.4f} | {o['avg_sparsity']:.4f} | {o['avg_retain']:.0f} | {rms} |")

    # ── Per-Dataset Accuracy ──
    report.append("\n## Per-Dataset Accuracy\n")
    # Header row with method names
    methods = [s["method"] for s in all_stats]
    header = "| Dataset | " + " | ".join(m.split("(")[0].strip() for m in methods) + " |"
    sep = "|" + "---|" * (len(methods) + 1)
    report.append(header)
    report.append(sep)
    for bm in sorted(all_stats[0]["per_dataset"].keys()):
        row = f"| {bm} |"
        for s in all_stats:
            ds = s["per_dataset"].get(bm, {})
            row += f" {ds.get('accuracy', 0):.4f} |"
        report.append(row)

    # ── Per-Dataset Sparsity ──
    report.append("\n## Per-Dataset Avg Sparsity\n")
    report.append(header.replace("Accuracy", "Sparsity"))
    report.append(sep)
    for bm in sorted(all_stats[0]["per_dataset"].keys()):
        row = f"| {bm} |"
        for s in all_stats:
            ds = s["per_dataset"].get(bm, {})
            row += f" {ds.get('avg_sparsity', 0):.4f} |"
        report.append(row)

    # ── Level Distribution ──
    for s in all_stats:
        ld = s["overall"].get("level_distribution", {})
        if not ld:
            continue
        report.append(f"\n## Level Distribution: {s['method']}\n")
        report.append("| Level | Sparsity | Retain | Count | Ratio | Accuracy |")
        report.append("|-------|----------|--------|-------|-------|----------|")
        total = s["overall"]["count"]
        acc_by_lvl = s["overall"].get("accuracy_by_level", {})
        for lvl in sorted(ld.keys(), key=int):
            cnt = ld[lvl]
            l = int(lvl)
            acc = acc_by_lvl.get(lvl, 0)
            report.append(f"| L{l} | {SPARSITY_RATIOS[l]:.2f} | {RETAIN_TOKN_VALUES[l]} | {cnt} | {cnt/max(total,1)*100:.1f}% | {acc:.4f} |")

    # ── Per-Dataset Level Distribution (Multimodal only) ──
    mm_stats = [s for s in all_stats if "mm_classifier" in s["method"] or "Multimodal" in s["method"]]
    if mm_stats:
        s = mm_stats[0]
        report.append(f"\n## Per-Dataset Sparsity Distribution: {s['method']}\n")
        for bm in sorted(s["per_dataset"].keys()):
            ds = s["per_dataset"][bm]
            ld = ds.get("level_distribution", {})
            if not ld:
                continue
            report.append(f"### {bm} (n={ds['count']}, acc={ds['accuracy']:.4f}, avg_sp={ds['avg_sparsity']:.4f})\n")
            report.append("| Level | Count | Ratio | Accuracy |")
            report.append("|-------|-------|-------|----------|")
            acc_bl = ds.get("accuracy_by_level", {})
            for lvl in sorted(ld.keys(), key=int):
                cnt = ld[lvl]
                acc = acc_bl.get(lvl, 0)
                report.append(f"| L{lvl} | {cnt} | {cnt/max(ds['count'],1)*100:.1f}% | {acc:.4f} |")

    # ── Accuracy vs Sparsity Analysis ──
    report.append(f"\n## Accuracy vs Sparsity Analysis\n")
    report.append("How accuracy changes when classifier assigns different sparsity levels.\n")
    for s in all_stats:
        ld = s["overall"].get("level_distribution", {})
        acc_bl = s["overall"].get("accuracy_by_level", {})
        if not ld or not acc_bl:
            continue
        report.append(f"### {s['method']}\n")
        report.append("| Level | Sparsity | Retain | Count | Accuracy |")
        report.append("|-------|----------|--------|-------|----------|")
        for lvl in sorted(ld.keys(), key=int):
            cnt = ld[lvl]
            l = int(lvl)
            acc = acc_bl.get(lvl, 0)
            report.append(f"| L{l} | {SPARSITY_RATIOS[l]:.2f} | {RETAIN_TOKN_VALUES[l]} | {cnt} | {acc:.4f} |")
        report.append("")
        # Summary insight
        l0_acc = acc_bl.get("0", 1.0)
        l4_acc = acc_bl.get("4", 0.0)
        report.append(f"*L0 accuracy: {l0_acc:.4f}, L4 accuracy: {l4_acc:.4f}, "
                      f"gap: {l0_acc - l4_acc:.4f} (accuracy drop at max pruning)*\n")

    path = os.path.join(output_dir, "evaluation_report.md")
    with open(path, "w") as f:
        f.write("\n".join(report))
    print(f"Report saved: {path}")
    return path

    # ── Level Distribution ──
    report.append("## Sparsity Level Distribution\n")
    for s in all_stats:
        ld = s["overall"].get("level_distribution", {})
        if ld:
            report.append(f"### {s['method']}\n")
            report.append("| Level | Sparsity | Retain | Count | Ratio |")
            report.append("|-------|----------|--------|-------|-------|")
            total = s["overall"]["count"]
            for lvl in sorted(ld.keys(), key=int):
                cnt = ld[lvl]
                l = int(lvl)
                report.append(f"| L{l} | {SPARSITY_RATIOS[l]:.2f} | {RETAIN_TOKN_VALUES[l]} | {cnt} | {cnt/max(total,1)*100:.1f}% |")
            report.append("")

    # ── Accuracy vs Sparsity Analysis ──
    report.append("## Accuracy vs Sparsity Analysis\n")
    for s in all_stats:
        if "level" not in s["overall"].get("level_distribution", {}):
            continue
        report.append(f"### {s['method']}\n")
        # Group results by sparsity level
        level_acc = defaultdict(list)
        for r_path in [os.path.join(output_dir, f"{s['method'].replace(' ', '_')}_results.json")]:
            pass
        report.append("(See per-question logs for detailed accuracy-by-level breakdown)\n")

    path = os.path.join(output_dir, "evaluation_report.md")
    with open(path, "w") as f:
        f.write("\n".join(report))
    print(f"Report saved: {path}")
    return path


# ── Main ────────────────────────────────────────────────

def main():
    args = parse_args()
    device = args.device
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(args.output_dir, exist_ok=True)

    # ── Load Data ──
    print("=" * 60)
    print(" Loading Evaluation Data")
    print("=" * 60)
    samples, per_bm_counts = load_eval_data(args)

    # ── Load VLM ──
    print("\n[1/11] Loading VLM...")
    model, tokenizer, image_processor = load_vlm(args.model_path, device)
    print("  VLM loaded")

    all_stats = []
    all_results = {}

    # ── 1. No Pruning Baseline ──
    # print("\n[2/11] No Pruning Baseline...")
    # r_no = evaluate_nopruning(model, tokenizer, image_processor, samples, args)
    # stats_no = aggregate(r_no, "No Pruning (576)", per_bm_counts)
    # all_stats.append(stats_no)
    # all_results["no_pruning"] = r_no
    # print(f"  Accuracy: {stats_no['overall']['accuracy']:.4f}")

    # ── 2. Text Classifier ──
    text_level_probs = None
    if args.text_ckpt:
        print("\n[3/11] Text-Only Classifier...")
        text_cls = load_text_classifier(model, args.text_ckpt, device)
        r_txt = evaluate_text_classifier(text_cls, model, tokenizer, image_processor,
                                          samples, args, device)
        stats_txt = aggregate(r_txt, "Text-Only Classifier", per_bm_counts)
        all_stats.append(stats_txt)
        all_results["text_classifier"] = r_txt
        text_level_probs = get_level_distribution(r_txt)
        print(f"  Accuracy: {stats_txt['overall']['accuracy']:.4f}, "
              f"Avg Sparsity: {stats_txt['overall']['avg_sparsity']:.4f}")

        # ── 2b. Random (text distribution) ──
        # print(f"\n[3/8] Random Baseline (text dist: {[f'{p:.3f}' for p in text_level_probs]})...")
        # r_rnd_txt = evaluate_random_sparsity(model, tokenizer, image_processor,
        #                                       samples, text_level_probs, args, seed_offset=1)
        # stats_rnd_txt = aggregate(r_rnd_txt, "Random (text dist)", per_bm_counts)
        # all_stats.append(stats_rnd_txt)
        # all_results["random_text_dist"] = r_rnd_txt
        # print(f"  Accuracy: {stats_rnd_txt['overall']['accuracy']:.4f}, "
        #       f"Avg Sparsity: {stats_rnd_txt['overall']['avg_sparsity']:.4f}")

    # ── 3. Multimodal Classifier (full data) ──
    mm_avg_sparsity = None
    mm_level_probs = None
    if args.mm_ckpt:
        print("\n[4/11] Multimodal Classifier (full data)...")
        mm_cls = load_mm_classifier(model, args.mm_ckpt, device)
        r_mm = evaluate_mm_classifier(mm_cls, model, tokenizer, image_processor,
                                       samples, args, device)
        stats_mm = aggregate(r_mm, "MM Classifier (full)", per_bm_counts)
        all_stats.append(stats_mm)
        all_results["mm_classifier_full"] = r_mm
        mm_avg_sparsity = stats_mm["overall"]["avg_sparsity"]
        mm_level_probs = get_level_distribution(r_mm)
        print(f"  Accuracy: {stats_mm['overall']['accuracy']:.4f}, "
              f"Avg Sparsity: {mm_avg_sparsity:.4f}")

    #     # ── 3b. Random (MM distribution) ──
    #     print(f"\n[5/11] Random Baseline (MM dist: {[f'{p:.3f}' for p in mm_level_probs]})...")
    #     r_rnd_mm = evaluate_random_sparsity(model, tokenizer, image_processor,
    #                                          samples, mm_level_probs, args, seed_offset=2)
    #     stats_rnd_mm = aggregate(r_rnd_mm, "Random (MM dist)", per_bm_counts)
    #     all_stats.append(stats_rnd_mm)
    #     all_results["random_mm_dist"] = r_rnd_mm
    #     print(f"  Accuracy: {stats_rnd_mm['overall']['accuracy']:.4f}, "
    #           f"Avg Sparsity: {stats_rnd_mm['overall']['avg_sparsity']:.4f}")

    # ── 4. Multimodal Classifier (1/5 data) ──
    mm_1of5_sparsity = None
    if args.mm_ckpt_1of5:
        print("\n[6/11] Multimodal Classifier (1/5 data)...")
        mm_cls_1of5 = load_mm_classifier(model, args.mm_ckpt_1of5, device)
        r_mm_1of5 = evaluate_mm_classifier(mm_cls_1of5, model, tokenizer, image_processor,
                                            samples, args, device)
        stats_mm_1of5 = aggregate(r_mm_1of5, "MM Classifier (1/5)", per_bm_counts)
        all_stats.append(stats_mm_1of5)
        all_results["mm_classifier_1of5"] = r_mm_1of5
        mm_1of5_sparsity = stats_mm_1of5["overall"]["avg_sparsity"]
        print(f"  Accuracy: {stats_mm_1of5['overall']['accuracy']:.4f}, "
              f"Avg Sparsity: {mm_1of5_sparsity:.4f}")

    # ── 5. Fixed Sparsity (RMS of MM full retain_tokn, preserves total compute) ──
    # if mm_avg_sparsity is not None:
    #     # RMS (quadratic mean) of per-question retain_tokn from MM classifier
    #     mm_retain_rms = round(np.sqrt(np.mean([r["retain_tokn"]**2 for r in r_mm])))
    #     fixed_retain = max(16, min(576, mm_retain_rms))
    #     fixed_sparsity = round(1 - fixed_retain / 576, 4)
    #     print(f"\n[7/11] Fixed SparseVLM (retain={fixed_retain}, "
    #           f"RMS of MM full retain_tokn, sparsity={fixed_sparsity:.4f})...")
    #     r_fix = evaluate_fixed_sparsity(model, tokenizer, image_processor,
    #                                      samples, fixed_retain, args)
    #     stats_fix = aggregate(r_fix, f"Fixed SparseVLM (retain={fixed_retain})",
    #                           per_bm_counts)
    #     all_stats.append(stats_fix)
    #     all_results["fixed_sparsity"] = r_fix
    #     print(f"  Accuracy: {stats_fix['overall']['accuracy']:.4f}")

    # ── 6. Fixed Sparsity (RMS of MM 1/5 retain_tokn) ──
    if mm_1of5_sparsity is not None:
        mm1_retain_rms = round(np.sqrt(np.mean([r["retain_tokn"]**2 for r in r_mm_1of5])))
        fixed_retain_1of5 = max(16, min(576, mm1_retain_rms))
        fixed_sp_1of5 = round(1 - fixed_retain_1of5 / 576, 4)
        print(f"\n[8/11] Fixed SparseVLM 1/5 (retain={fixed_retain_1of5}, "
              f"RMS of MM 1/5 retain_tokn, sparsity={fixed_sp_1of5:.4f})...")
        r_fix_1of5 = evaluate_fixed_sparsity(model, tokenizer, image_processor,
                                              samples, fixed_retain_1of5, args)
        stats_fix_1of5 = aggregate(r_fix_1of5, f"Fixed SparseVLM 1/5 (retain={fixed_retain_1of5})",
                                   per_bm_counts)
        all_stats.append(stats_fix_1of5)
        all_results["fixed_sparsity_1of5"] = r_fix_1of5
        print(f"  Accuracy: {stats_fix_1of5['overall']['accuracy']:.4f}")

    # ── 7. Collapsed MM (5→2 levels: L0→L1, L3/L4→L2) ──
    if mm_level_probs is not None:
        print(f"\n[9/11] Collapsed MM (5→2: L0→L1=192, L3/L4→L2=64)...")
        r_col = evaluate_collapsed(model, tokenizer, image_processor,
                                    samples, r_mm, args)
        stats_col = aggregate(r_col, "MM Collapsed (L1/L2 only)", per_bm_counts)
        all_stats.append(stats_col)
        all_results["mm_collapsed"] = r_col
        col_level_probs = get_collapsed_distribution(r_mm)
        print(f"  Accuracy: {stats_col['overall']['accuracy']:.4f}, "
              f"Avg Sparsity: {stats_col['overall']['avg_sparsity']:.4f}")
        print(f"  Collapsed dist: L0={col_level_probs[0]:.3f} L1={col_level_probs[1]:.3f} "
              f"L2={col_level_probs[2]:.3f} L3={col_level_probs[3]:.3f} L4={col_level_probs[4]:.3f}")

        # ── 7b. Random (collapsed distribution) ──
        print(f"\n[10/11] Random (collapsed dist)...")
        r_rnd_col = evaluate_random_sparsity(model, tokenizer, image_processor,
                                              samples, col_level_probs, args, seed_offset=3)
        stats_rnd_col = aggregate(r_rnd_col, "Random (collapsed dist)", per_bm_counts)
        all_stats.append(stats_rnd_col)
        all_results["random_collapsed"] = r_rnd_col
        print(f"  Accuracy: {stats_rnd_col['overall']['accuracy']:.4f}, "
              f"Avg Sparsity: {stats_rnd_col['overall']['avg_sparsity']:.4f}")

        # ── 7c. Fixed SparseVLM (RMS of collapsed retain) ──
        col_retain_rms = round(np.sqrt(np.mean([r["retain_tokn"]**2 for r in r_col])))
        fixed_col = max(16, min(576, col_retain_rms))
        fixed_col_sp = round(1 - fixed_col / 576, 4)
        print(f"\n[11/11] Fixed SparseVLM Collapsed (retain={fixed_col}, "
              f"RMS of collapsed, sparsity={fixed_col_sp:.4f})...")
        r_fix_col = evaluate_fixed_sparsity(model, tokenizer, image_processor,
                                             samples, fixed_col, args)
        stats_fix_col = aggregate(r_fix_col, f"Fixed SparseVLM (retain={fixed_col})",
                                  per_bm_counts)
        all_stats.append(stats_fix_col)
        all_results["fixed_sparsity_collapsed"] = r_fix_col
        print(f"  Accuracy: {stats_fix_col['overall']['accuracy']:.4f}")

    # ── Save ──
    for name, results in all_results.items():
        path = os.path.join(args.output_dir, f"{name}_results.json")
        safe_name = name.replace(" ", "_").replace("(", "").replace(")", "")
        path = os.path.join(args.output_dir, f"{safe_name}_results.json")
        with open(path, "w") as f:
            json.dump({"method": name, "results": results}, f, indent=2)
        print(f"  Saved: {path}")

    # Summary JSON
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(all_stats, f, indent=2)

    # ── Report ──
    generate_report(all_stats, args.output_dir)

    # ── Print Summary ──
    print("\n" + "=" * 60)
    print(" EVALUATION SUMMARY")
    print("=" * 60)
    for s in all_stats:
        o = s["overall"]
        rms_str = f"RMS={o.get('avg_retain_rms', 0):.0f}" if 'avg_retain_rms' in o else ""
        print(f"  {s['method']:40s} | Acc={o['accuracy']:.4f} | "
              f"Sparsity={o['avg_sparsity']:.4f} | Retain={o['avg_retain']:.0f} | {rms_str}")
    print(f"\n  Results saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
