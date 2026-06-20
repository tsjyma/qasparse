#!/usr/bin/env python3
"""
Pre-filter training data by question difficulty.

For each sampled question, tests the VLM at multiple sparsity levels
(no pruning through aggressive pruning) with greedy decoding (temperature=0).
A level is "passed" if the answer is correct (single attempt).
Stops at the first failing level and records the maximum tolerable pruning.

Algorithm:
  1. Test level 0 (no pruning) — if wrong → discard question.
  2. For each subsequent level, test 1 attempt. Stop at first failure.
  3. Output: original info + max pruning level/ratio + per-level results.

Usage:
    # Default: 10% data, 5 levels, greedy, 1 attempt/level
    python prefilter_data.py --sample_ratio 0.10

    # Fast test on single benchmark
    python prefilter_data.py --sample_ratio 0.01 --benchmarks GQA
"""

import os, sys, json, argparse, time, hashlib, logging
from typing import List, Dict, Optional, Tuple
from collections import defaultdict

import torch
import numpy as np
from tqdm import tqdm

# ── Suppress SparseVLM "Efficiency INFO" noise ──────────────
# Must be done AFTER model load (model init re-creates logger)
def _suppress_sparse_logging():
    log = logging.getLogger("llava.model.language_model.utils")
    log.handlers.clear()
    log.propagate = False


# ── Incremental save ──────────────────────────────────────
def _save_checkpoint(output_dir, output_file, filtered_results, stats,
                     test_levels, per_bm_total, per_bm_filtered, args):
    """Save current state to JSON. Called periodically and at end."""
    level_dist = defaultdict(int)
    for r in filtered_results:
        level_dist[r["max_passing_level"]] += 1
    data = {
        "config": {
            "sample_ratio": args.sample_ratio,
            "test_levels": test_levels,
            "num_attempts": args.num_attempts,
            "pass_threshold": args.pass_threshold,
            "trial_temperature": args.trial_temperature,
            "total_evaluated": stats["total_questions"],
            "total_processed": stats.get("processed", 0),
            "total_filtered": stats["total_filtered"],
            "level0_pass_rate": stats["passed_level0"] / max(stats["total_questions"], 1),
            "filter_rate": stats["total_filtered"] / max(stats.get("processed", 1), 1),
            "total_inferences": stats["total_inferences"],
            "qc_passed": stats.get("qc_passed", 0),
            "per_benchmark_total": per_bm_total,
            "per_benchmark_filtered": dict(per_bm_filtered),
            "max_level_distribution": {str(k): v for k, v in sorted(level_dist.items())},
        },
        "samples": filtered_results,
    }
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

from config import (
    LLAVA_MODEL_PATH, DATASET_ROOT, OUTPUT_DIR,
    BENCHMARKS, SPARSITY_RATIOS, RETAIN_TOKN_VALUES,
    NUM_SPARSITY_LEVELS, SPARSEVLM_ENV_VAR, QC_RETAIN_TOKN,
    SPARSEVLM_PATH,
)
if SPARSEVLM_PATH not in sys.path:
    sys.path.insert(0, SPARSEVLM_PATH)
from dataset import BenchmarkDataset
from training.train_classifier import process_single_sample, answer_match
from eval_match import official_answer_match
import llava.model.language_model.score as sparsescore


# ──────────────────────────────────────────────────────────────
# Argparse
# ──────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Robust pre-filter: single-attempt greedy per level")
    p.add_argument("--sample_ratio", type=float, default=0.10,
                   help="Fraction of data to evaluate per benchmark (default: 0.10)")
    p.add_argument("--test_levels", type=str, default="0,1,2,3,4",
                   help="Sparsity levels to test, comma-separated (default: 0,1,2,3,4)")
    p.add_argument("--num_attempts", type=int, default=1,
                   help="Trials per level (default: 1; set >1 only if temperature>0)")
    p.add_argument("--pass_threshold", type=int, default=1,
                   help="Min correct trials to pass a level (default: 1)")
    p.add_argument("--benchmarks", nargs="+", default=BENCHMARKS)
    p.add_argument("--model_path", type=str, default=LLAVA_MODEL_PATH)
    p.add_argument("--dataset_root", type=str, default=DATASET_ROOT)
    p.add_argument("--output_dir", type=str,
                   default=os.path.join(OUTPUT_DIR, "data", "filtered"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_new_tokens", type=int, default=64)
    p.add_argument("--trial_temperature", type=float, default=0.0,
                   help="0=greedy (fast, deterministic), >0=sample (SparseVLMs not supported)")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────

def deterministic_hash(idx: int, level: int, trial: int, seed: int) -> int:
    """Generate a deterministic but varied seed for each trial."""
    h = hashlib.md5(f"{seed}_{idx}_{level}_{trial}".encode()).hexdigest()
    return int(h[:8], 16)


def set_sparsity_level(retain_tokn: int):
    """Configure SparseVLM to use the given retention level."""
    from config import get_sparse_token_profile
    os.environ[SPARSEVLM_ENV_VAR] = str(retain_tokn)
    sparsescore.RETAIN_TOKN = retain_tokn
    if retain_tokn not in sparsescore.sparse_token_dict:
        sparsescore.sparse_token_dict[retain_tokn] = get_sparse_token_profile(retain_tokn)


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    test_levels = [int(x) for x in args.test_levels.split(",")]
    # Validate levels
    for lvl in test_levels:
        if lvl < 0 or lvl >= NUM_SPARSITY_LEVELS:
            raise ValueError(f"Invalid level {lvl}, must be 0-{NUM_SPARSITY_LEVELS-1}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 70)
    print(" QA-SparseVLM Robust Data Pre-Filter")
    print("=" * 70)
    print(f" Sample ratio:      {args.sample_ratio}")
    print(f" Test levels:       {test_levels}")
    print(f"   Level → Sparsity: {dict(zip(test_levels, [SPARSITY_RATIOS[l] for l in test_levels]))}")
    print(f"   Level → Retain:   {dict(zip(test_levels, [RETAIN_TOKN_VALUES[l] for l in test_levels]))}")
    print(f" Trials per level:  {args.num_attempts}")
    print(f" Pass threshold:    ≥{args.pass_threshold}/{args.num_attempts} correct")
    print(f" Benchmarks:        {args.benchmarks}")
    print(f" Trial temperature: {args.trial_temperature}")
    print("=" * 70)

    # ── Load VLM ─────────────────────────────────────────
    print("\n[1/3] Loading VLM (LLaVA-7B + SparseVLM)...")
    from llava.model.builder import load_pretrained_model
    from llava.utils import disable_torch_init
    disable_torch_init()
    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path=args.model_path, model_base=None, model_name="llava_llama",
        device_map=device, dynamic_sparse=True)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    _suppress_sparse_logging()
    print("  VLM loaded successfully")

    # ── Load data ────────────────────────────────────────
    print(f"\n[2/3] Loading {args.sample_ratio*100:.0f}% of data per benchmark...")
    all_samples = []  # list of (benchmark_name, local_idx, sample_dict)
    per_bm_total = {}
    for bm in args.benchmarks:
        try:
            ds = BenchmarkDataset(benchmark_name=bm, max_samples=None,
                                  sample_ratio=args.sample_ratio)
            bm_count = len(ds)
            per_bm_total[bm] = bm_count
            for idx in range(bm_count):
                all_samples.append((bm, idx, ds[idx]))
            print(f"  [{bm:15s}] {bm_count} samples")
        except Exception as e:
            print(f"  [{bm:15s}] SKIP: {e}")

    total_questions = len(all_samples)
    print(f"  Total: {total_questions} questions to evaluate")
    # Average inferences: level-0 always runs, higher levels only if previous passed
    # Assume ~50% pass rate per level → avg ~2 levels per question
    avg_levels = min(len(test_levels), 2 + len(test_levels) * 0.3)
    estimated_infs = total_questions * avg_levels * args.num_attempts
    estimated_min = estimated_infs * 5 / 60  # ~5s per inference
    print(f"  Estimated inferences: ~{estimated_infs:.0f} (~{estimated_min:.0f} min)")

    # ── Evaluate each question ───────────────────────────
    trial_desc = f"{args.num_attempts} trial(s)" if args.num_attempts > 1 else "greedy"
    print(f"\n[3/3] Testing each question ({trial_desc}, up to {len(test_levels)} levels)...")

    # Results structure: list of dicts
    filtered_results = []
    stats = {
        "total_questions": total_questions,
        "processed": 0,
        "passed_level0": 0,
        "total_filtered": 0,
        "total_inferences": 0,
        "qc_passed": 0,
    }
    per_bm_filtered = defaultdict(int)

    # ── Output path ─────────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(
        args.output_dir,
        f"filtered_r{args.sample_ratio}_L{'-'.join(map(str,test_levels))}"
        f"_N{args.num_attempts}_{timestamp}.json"
    )
    print(f"  Checkpoint: {output_file}")

    # Per-level global stats for periodic reporting
    level_pass_counts = {lvl: 0 for lvl in test_levels}
    level_trial_correct = {lvl: 0 for lvl in test_levels}
    level_trial_total = {lvl: 0 for lvl in test_levels}
    report_interval = max(50, min(200, total_questions // 50))  # ~2% increments

    pbar = tqdm(all_samples, desc="Filtering", unit="q")
    for sample_idx, (bm, idx, sample) in enumerate(pbar):
        image = sample["image"]
        question = sample["question"]
        answer = sample["answer"]

        # Per-level pass/fail record
        level_results = {}  # level -> {"pass": bool, "correct_count": int, ...}
        max_passing_level = -1  # -1 means nothing passed yet

        for level in test_levels:
            retain_tokn = RETAIN_TOKN_VALUES[level]
            set_sparsity_level(retain_tokn)

            correct_count = 0
            trial_predictions = []

            for trial in range(args.num_attempts):
                trial_seed = deterministic_hash(idx, level, trial, args.seed)
                torch.manual_seed(trial_seed)
                np.random.seed(trial_seed % (2**31 - 1))

                temp = args.trial_temperature

                try:
                    prediction = process_single_sample(
                        model, tokenizer, image_processor,
                        image, question, retain_tokn,
                        max_new_tokens=args.max_new_tokens,
                        temperature=temp,
                        benchmark=bm,
                    )
                    acc = official_answer_match(prediction, answer, bm)
                    if acc > 0.5:
                        correct_count += 1
                    trial_predictions.append({
                        "trial": trial,
                        "prediction": prediction[:200],
                        "correct": bool(acc > 0.5),
                    })

                    # ── Diagnostic: print first 3 questions in detail ──
                    if sample_idx < 3 and trial == 0 and level == test_levels[0]:
                        print(f"\n  ┌─ [DIAG #{sample_idx}] {bm} idx={idx}")
                        print(f"  │ Q: {question[:120]}...")
                        print(f"  │ GT: {str(answer)[:100]}")
                        print(f"  │ PRED: {prediction[:150]}")
                        print(f"  │ MATCH: {acc:.1f}")
                        print(f"  └─")

                except Exception as e:
                    import traceback
                    trial_predictions.append({
                        "trial": trial,
                        "prediction": f"ERROR: {str(e)[:100]}",
                        "correct": False,
                    })
                    if sample_idx < 3:
                        print(f"\n  ┌─ [DIAG #{sample_idx}] ERROR in {bm} idx={idx} level={level} trial={trial}")
                        print(f"  │ {traceback.format_exc().strip().replace(chr(10), chr(10)+'  │ ')}")
                        print(f"  └─")

                stats["total_inferences"] += 1
                level_trial_total[level] += 1
                if trial_predictions[-1]["correct"]:
                    level_trial_correct[level] += 1

            # Cleanup after each level
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

            level_passed = correct_count >= args.pass_threshold
            level_results[level] = {
                "pass": level_passed,
                "correct_count": correct_count,
                "total_trials": args.num_attempts,
                "sparsity_ratio": SPARSITY_RATIOS[level],
                "retain_tokn": retain_tokn,
            }

            if level_passed:
                max_passing_level = level
                level_pass_counts[level] += 1
            else:
                # Once a level fails, no need to test higher (stricter) pruning
                break

        # ── QC: test without visual tokens (only if ALL levels passed) ──
        qc_passed = None   # None = not tested, False = tested & failed, True = tested & passed
        qc_prediction = ""
        if max_passing_level == test_levels[-1]:
            set_sparsity_level(QC_RETAIN_TOKN)
            torch.manual_seed(deterministic_hash(idx, -1, 0, args.seed))
            torch.cuda.empty_cache()
            try:
                qc_prediction = process_single_sample(
                    model, tokenizer, image_processor,
                    image, question, QC_RETAIN_TOKN,
                    max_new_tokens=args.max_new_tokens, temperature=0.0,
                    benchmark=bm,
                )
                qc_passed = official_answer_match(qc_prediction, answer, bm) > 0.5
                if qc_passed:
                    stats["qc_passed"] += 1
                stats["total_inferences"] += 1
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            except Exception:
                pass

        # Decision: keep or discard
        level0_passed = level_results.get(test_levels[0], {}).get("pass", False)

        if level0_passed:
            stats["passed_level0"] += 1

        if max_passing_level >= 0:
            # Question is answerable at some level
            stats["total_filtered"] += 1
            per_bm_filtered[bm] += 1

            filtered_results.append({
                "benchmark": bm,
                "index": idx,
                "original_id": sample.get("original_id"),
                "question": question,
                "answer": answer,
                "max_passing_level": max_passing_level,
                "max_sparsity_ratio": SPARSITY_RATIOS[max_passing_level],
                "max_retain_tokn": RETAIN_TOKN_VALUES[max_passing_level],
                "level0_passed": level0_passed,
                "per_level": {str(k): v for k, v in level_results.items()},
                "qc": {
                    "passed": qc_passed,
                    "prediction": qc_prediction[:200],
                },
            })

        stats["processed"] += 1

        # Update progress bar: compact level distribution + current max + QC
        postfix = {"kept": stats["total_filtered"], "L0": stats["passed_level0"]}
        if stats["total_filtered"] > 0:
            counts = [str(level_pass_counts.get(l, 0)) for l in range(len(test_levels))]
            postfix["Lv"] = "/".join(counts)
        postfix["cur"] = f"L{max_passing_level}" if max_passing_level >= 0 else "✗"
        postfix["QC"] = stats["qc_passed"]
        pbar.set_postfix(postfix)

        # ── Periodic summary ────────────────────────────
        if (sample_idx + 1) % report_interval == 0 or sample_idx == 0:
            n_done = sample_idx + 1
            print(f"\n  [Progress {n_done}/{total_questions}] "
                  f"kept={stats['total_filtered']} ({stats['total_filtered']/max(n_done,1)*100:.1f}%), "
                  f"L0_pass={stats['passed_level0']} ({stats['passed_level0']/max(n_done,1)*100:.1f}%)")
            # Per-level single-trial accuracy
            parts = []
            for lvl in test_levels:
                tot = level_trial_total[lvl]
                if tot > 0:
                    acc = level_trial_correct[lvl] / tot
                    parts.append(f"L{lvl}:{acc:.2f}")
            print(f"  [Trial-acc] {' | '.join(parts)}")
            # Per-level question pass rate
            qparts = []
            for lvl in test_levels:
                q_est = n_done  # rough: all questions were attempted at each level up to their max
                if q_est > 0 and lvl in level_pass_counts:
                    qparts.append(f"L{lvl}:{level_pass_counts[lvl]}")
            print(f"  [Q-pass] {' | '.join(qparts)}")
            # ── Incremental save ────────────────────────
            _save_checkpoint(args.output_dir, output_file, filtered_results,
                           stats, test_levels, per_bm_total, per_bm_filtered, args)

    # ── Final save ──────────────────────────────────────
    _save_checkpoint(args.output_dir, output_file, filtered_results,
                     stats, test_levels, per_bm_total, per_bm_filtered, args)

    # ── Summary ──────────────────────────────────────────
    level_dist = defaultdict(int)
    for r in filtered_results:
        level_dist[r["max_passing_level"]] += 1

    print(f"\n{'='*70}")
    print(f" Pre-Filtering Complete")
    print(f"{'='*70}")
    print(f"  Total evaluated:    {stats['total_questions']}")
    print(f"  Level-0 passed:     {stats['passed_level0']} "
          f"({stats['passed_level0']/max(stats['total_questions'],1)*100:.1f}%)")
    print(f"  Total filtered:     {stats['total_filtered']} "
          f"({stats['total_filtered']/max(stats['total_questions'],1)*100:.1f}%)")
    print(f"  Total inferences:   {stats['total_inferences']}")
    print(f"  QC passed (no img): {stats.get('qc_passed', 0)} "
          f"({stats.get('qc_passed',0)/max(stats['total_filtered'],1)*100:.1f}% of kept)")
    print(f"\n  Max pruning level distribution:")
    for level in sorted(level_dist.keys()):
        sp = SPARSITY_RATIOS[level]
        cnt = level_dist[level]
        print(f"    Level {level} (sp={sp:.2f}, retain={RETAIN_TOKN_VALUES[level]}): "
              f"{cnt} questions ({cnt/max(stats['total_filtered'],1)*100:.1f}%)")
    print(f"\n  Per benchmark:")
    for bm in args.benchmarks:
        total = per_bm_total.get(bm, 0)
        kept = per_bm_filtered.get(bm, 0)
        if total > 0:
            print(f"    {bm:15s}: {kept}/{total} kept ({kept/max(total,1)*100:.1f}%)")
    print(f"\n  Saved to: {output_file}")
    print(f"\n  Use for supervised training:")
    print(f"    python train_supervised.py --filtered_data {output_file}")
    print(f"  Use for RL training:")
    print(f"    python train_classifier.py --filtered_data {output_file}")


if __name__ == "__main__":
    main()
