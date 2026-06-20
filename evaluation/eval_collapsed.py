#!/usr/bin/env python3
"""
Collapsed evaluation from saved MM classifier results.
Re-uses pre-computed level predictions, only re-runs VLM inference.

Reads: checkpoints/eval_full_final/mm_classifier_full_results.json
Output: checkpoints/eval_full_collapsed/
"""

import os, sys, json, argparse, math, random
from collections import defaultdict, Counter
from datetime import datetime

import torch
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    LLAVA_MODEL_PATH, DATASET_ROOT, OUTPUT_DIR,
    BENCHMARKS, SPARSITY_RATIOS, RETAIN_TOKN_VALUES,
    NUM_SPARSITY_LEVELS, SPARSEVLM_ENV_VAR, SPARSEVLM_PATH,
)
if SPARSEVLM_PATH not in sys.path:
    sys.path.insert(0, SPARSEVLM_PATH)
from dataset import BenchmarkDataset
from training.train_classifier import process_single_sample
from eval_match import official_answer_match
import llava.model.language_model.score as sparsescore

# ── Collapse mapping: L0→L1, L3/L4→L2 ──────────────────
COLLAPSE_MAP = {0: 1, 1: 1, 2: 2, 3: 2, 4: 2}


def set_sparsity(retain_tokn):
    from config import get_sparse_token_profile
    os.environ[SPARSEVLM_ENV_VAR] = str(retain_tokn)
    sparsescore.RETAIN_TOKN = retain_tokn
    if retain_tokn not in sparsescore.sparse_token_dict:
        sparsescore.sparse_token_dict[retain_tokn] = get_sparse_token_profile(retain_tokn)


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
    log = logging.getLogger("llava.model.language_model.utils")
    log.handlers.clear(); log.propagate = False
    return model, tokenizer, image_processor


def load_samples(benchmarks, gqa_max, per_benchmark_max):
    """Load evaluation samples identically to evaluate_full.py's load_eval_data."""
    all_samples = []
    per_bm_counts = {}
    for bm in benchmarks:
        try:
            max_n = gqa_max if bm == "GQA" else per_benchmark_max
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


def evaluate_collapsed(model, tokenizer, image_processor, samples,
                        mm_results, args):
    """Re-evaluate collapsed: L0→L1, L3/L4→L2."""
    results = []
    for (bm, idx, s), mr in tqdm(zip(samples, mm_results), desc="Collapsed",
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


def evaluate_random_sparsity(model, tokenizer, image_processor,
                              samples, level_probs, args, seed_offset=0):
    """Random: sample sparsity i.i.d. from distribution."""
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


def evaluate_fixed_sparsity(model, tokenizer, image_processor,
                             samples, retain_tokn, args):
    """Fixed SparseVLM at a specific retention level."""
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


# ── Aggregation ─────────────────────────────────────────

def aggregate(results, name, per_bm_counts):
    stats = {"method": name, "per_dataset": {}, "overall": {}}
    total_acc = 0; total_sparsity = 0; total_count = 0
    total_retain_sq = 0.0
    level_dist = defaultdict(int)

    for bm in sorted(set(r["benchmark"] for r in results)):
        bm_results = [r for r in results if r["benchmark"] == bm]
        n = len(bm_results)
        acc = sum(r["acc"] for r in bm_results) / max(n, 1)
        sp = sum(r["sparsity"] for r in bm_results) / max(n, 1)
        retain_mean = 576 * (1 - sp)
        retain_rms = math.sqrt(sum(r["retain_tokn"]**2 for r in bm_results) / max(n, 1))
        bm_levels = defaultdict(int)
        bm_acc_by_level = defaultdict(list)
        for r in bm_results:
            lvl = r.get("level", -1)
            if lvl >= 0:
                bm_levels[lvl] += 1
                bm_acc_by_level[lvl].append(r["acc"])
        bm_level_acc = {str(l): round(sum(v)/max(len(v),1), 4)
                        for l, v in bm_acc_by_level.items()}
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


def get_distribution_from_results(mm_results, collapse=False):
    """Extract level distribution, optionally after collapse mapping."""
    cnt = Counter()
    for mr in mm_results:
        orig_level = mr.get("level", -1)
        if orig_level < 0:
            continue
        level = COLLAPSE_MAP.get(orig_level, orig_level) if collapse else orig_level
        cnt[level] += 1
    total = sum(cnt.values())
    return [cnt.get(i, 0) / max(total, 1) for i in range(NUM_SPARSITY_LEVELS)]


# ── Report ──────────────────────────────────────────────

def print_report(all_stats):
    print("\n" + "=" * 70)
    print(" EVALUATION SUMMARY")
    print("=" * 70)
    for s in all_stats:
        o = s["overall"]
        rms_str = f"RMS={o.get('avg_retain_rms', 0):.0f}"
        print(f"  {s['method']:45s} | Acc={o['accuracy']:.4f} | "
              f"Sparsity={o['avg_sparsity']:.4f} | Retain={o['avg_retain']:.0f} | {rms_str}")

    print("\n── Per-Dataset Accuracy ──")
    methods = [s["method"] for s in all_stats]
    header = "| Dataset | " + " | ".join(m.split("(")[0].strip()[:18] for m in methods) + " |"
    print(header)
    print("|" + "---|" * (len(methods) + 1))
    for bm in sorted(all_stats[0]["per_dataset"].keys()):
        row = f"| {bm:12s} |"
        for s in all_stats:
            ds = s["per_dataset"].get(bm, {})
            row += f" {ds.get('accuracy', 0):.4f} |"
        print(row)

    # Level distributions
    for s in all_stats:
        ld = s["overall"].get("level_distribution", {})
        if not ld:
            continue
        print(f"\n── Level Distribution: {s['method']} ──")
        acc_bl = s["overall"].get("accuracy_by_level", {})
        for lvl in sorted(ld.keys(), key=int):
            cnt = ld[lvl]
            l = int(lvl)
            acc = acc_bl.get(lvl, 0)
            print(f"  L{l} (retain={RETAIN_TOKN_VALUES[l]:3d}, sp={SPARSITY_RATIOS[l]:.2f}): "
                  f"n={cnt:5d}, acc={acc:.4f}")


# ── Main ────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Collapsed evaluation from saved MM results")
    p.add_argument("--results_json", type=str,
                   default="checkpoints/eval_full_final/mm_classifier_full_results.json")
    p.add_argument("--model_path", type=str, default=LLAVA_MODEL_PATH)
    p.add_argument("--output_dir", type=str, default="checkpoints/eval_full_collapsed")
    p.add_argument("--gqa_max", type=int, default=2000)
    p.add_argument("--per_benchmark_max", type=int, default=2000)
    p.add_argument("--benchmarks", nargs="+", default=BENCHMARKS)
    p.add_argument("--max_new_tokens", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ── Load saved MM results ──
    print("=" * 60)
    print(" Loading saved MM classifier results")
    print("=" * 60)
    with open(args.results_json) as f:
        saved = json.load(f)
    mm_results = saved["results"]
    print(f"  Loaded {len(mm_results)} results (method: {saved['method']})")

    # ── Load samples (same params as original eval) ──
    print("\n" + "=" * 60)
    print(" Loading evaluation data")
    print("=" * 60)
    samples, per_bm_counts = load_samples(args.benchmarks, args.gqa_max,
                                           args.per_benchmark_max)
    assert len(samples) == len(mm_results), \
        f"Sample count mismatch: {len(samples)} vs {len(mm_results)}"

    # ── Load VLM ──
    print("\n" + "=" * 60)
    print(" Loading VLM")
    print("=" * 60)
    device = args.device
    model, tokenizer, image_processor = load_vlm(args.model_path, device)
    print("  VLM loaded")

    all_stats = []
    all_results = {}

    # ── 1. Collapsed MM (5→2) ──
    print("\n[1/4] MM Collapsed (5→2: L0→L1, L3/L4→L2)...")
    r_col = evaluate_collapsed(model, tokenizer, image_processor,
                                samples, mm_results, args)
    stats_col = aggregate(r_col, "MM Collapsed (L1/L2 only)", per_bm_counts)
    all_stats.append(stats_col)
    all_results["mm_collapsed"] = r_col
    print(f"  Accuracy: {stats_col['overall']['accuracy']:.4f}, "
          f"Avg Sparsity: {stats_col['overall']['avg_sparsity']:.4f}")

    # ── 2. Random (collapsed distribution) ──
    col_probs = get_distribution_from_results(mm_results, collapse=True)
    print(f"\n[2/4] Random (collapsed dist: L1={col_probs[1]:.3f} L2={col_probs[2]:.3f})...")
    r_rnd = evaluate_random_sparsity(model, tokenizer, image_processor,
                                      samples, col_probs, args, seed_offset=10)
    stats_rnd = aggregate(r_rnd, "Random (collapsed dist)", per_bm_counts)
    all_stats.append(stats_rnd)
    all_results["random_collapsed"] = r_rnd
    print(f"  Accuracy: {stats_rnd['overall']['accuracy']:.4f}, "
          f"Avg Sparsity: {stats_rnd['overall']['avg_sparsity']:.4f}")

    # ── 3. Fixed SparseVLM (RMS of collapsed) ──
    col_retain_rms = round(np.sqrt(np.mean([r["retain_tokn"]**2 for r in r_col])))
    fixed_col = max(16, min(576, col_retain_rms))
    fixed_sp = round(1 - fixed_col / 576, 4)
    print(f"\n[3/4] Fixed SparseVLM RMS (retain={fixed_col}, "
          f"sparsity={fixed_sp:.4f})...")
    r_fix = evaluate_fixed_sparsity(model, tokenizer, image_processor,
                                     samples, fixed_col, args)
    stats_fix = aggregate(r_fix, f"Fixed SparseVLM RMS (retain={fixed_col})",
                          per_bm_counts)
    all_stats.append(stats_fix)
    all_results["fixed_rms_collapsed"] = r_fix
    print(f"  Accuracy: {stats_fix['overall']['accuracy']:.4f}")

    # ── 4. Fixed SparseVLM (arithmetic mean of collapsed) ──
    col_retain_mean = round(np.mean([r["retain_tokn"] for r in r_col]))
    fixed_mean = max(16, min(576, col_retain_mean))
    fixed_mean_sp = round(1 - fixed_mean / 576, 4)
    print(f"\n[4/4] Fixed SparseVLM Mean (retain={fixed_mean}, "
          f"sparsity={fixed_mean_sp:.4f})...")
    r_fix2 = evaluate_fixed_sparsity(model, tokenizer, image_processor,
                                      samples, fixed_mean, args)
    stats_fix2 = aggregate(r_fix2, f"Fixed SparseVLM Mean (retain={fixed_mean})",
                           per_bm_counts)
    all_stats.append(stats_fix2)
    all_results["fixed_mean_collapsed"] = r_fix2
    print(f"  Accuracy: {stats_fix2['overall']['accuracy']:.4f}")

    # ── Save ──
    for name, results in all_results.items():
        safe_name = name.replace(" ", "_").replace("(", "").replace(")", "")
        path = os.path.join(args.output_dir, f"{safe_name}_results.json")
        with open(path, "w") as f:
            json.dump({"method": name, "results": results}, f, indent=2)
        print(f"  Saved: {path}")

    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(all_stats, f, indent=2)

    # ── Report ──
    print_report(all_stats)
    print(f"\n  Results saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
