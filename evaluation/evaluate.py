#!/usr/bin/env python3
"""
Evaluation script for QA-SparseVLM.

Loads a trained classifier and evaluates it against baseline SparseVLM
(with fixed pruning ratios) on the 7 benchmark datasets.

Computes:
- Accuracy at each sparsity level
- Average Token Pruning Ratio (ATPR)
- Efficiency-Accuracy Pareto frontier comparison

Usage:
    # Evaluate trained classifier
    python evaluate.py --classifier_path checkpoints/best/classifier.pt

    # Evaluate baselines (fixed sparsity)
    python evaluate.py --baseline --retain_tokn 192

    # Full comparison
    python evaluate.py --classifier_path checkpoints/best/classifier.pt --compare
"""

import os
import sys
import json
import argparse
import time
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

import torch
import numpy as np
from tqdm import tqdm

# Add project paths
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SPARSEVLM_PATH
if SPARSEVLM_PATH not in sys.path:
    sys.path.insert(0, SPARSEVLM_PATH)

from config import (
    LLAVA_MODEL_PATH, DATASET_ROOT, OUTPUT_DIR,
    BENCHMARKS, NUM_SPARSITY_LEVELS, SPARSITY_RATIOS, RETAIN_TOKN_VALUES,
    CLASSIFIER_HIDDEN_DIMS, CLASSIFIER_DROPOUT, QUESTION_POOLING,
    SPARSEVLM_ENV_VAR, TOTAL_VISUAL_TOKENS,
)
from classifier import QuestionToSparsityClassifier
from dataset import MultiBenchmarkDataset, create_dataloader
from training.train_classifier import answer_match, process_single_sample


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate QA-SparseVLM")
    parser.add_argument("--classifier_path", type=str, default=None,
                        help="Path to trained classifier checkpoint")
    parser.add_argument("--model_path", type=str, default=LLAVA_MODEL_PATH)
    parser.add_argument("--dataset_root", type=str, default=DATASET_ROOT)
    parser.add_argument("--output_dir", type=str, default=os.path.join(OUTPUT_DIR, "eval"))
    parser.add_argument("--benchmarks", nargs="+", default=BENCHMARKS)
    parser.add_argument("--samples_per_benchmark", type=int, default=50)
    parser.add_argument("--baseline", action="store_true",
                        help="Run fixed-sparsity baseline evaluation")
    parser.add_argument("--compare", action="store_true",
                        help="Run full comparison (classifier vs baselines)")
    parser.add_argument("--retain_tokn", type=int, default=192,
                        help="RETAIN_TOKN value for baseline evaluation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def load_models(args):
    """Load VLM and optionally the classifier."""
    from llava.model.builder import load_pretrained_model
    from llava.utils import disable_torch_init

    disable_torch_init()

    model_name = "llava_llama"
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=args.model_path,
        model_base=None,
        model_name=model_name,
        device_map=args.device,
        dynamic_sparse=True,
    )

    for param in model.parameters():
        param.requires_grad = False
    model.eval()

    classifier = None
    if args.classifier_path:
        embed_tokens = model.get_model().embed_tokens
        embed_dim = embed_tokens.weight.shape[1]
        classifier = QuestionToSparsityClassifier(
            embed_tokens=embed_tokens,
            embed_dim=embed_dim,
            hidden_dims=CLASSIFIER_HIDDEN_DIMS,
            num_levels=NUM_SPARSITY_LEVELS,
            dropout=0.0,  # No dropout at inference
            pooling=QUESTION_POOLING,
        )
        classifier.load_state_dict(torch.load(args.classifier_path, map_location=args.device))
        classifier = classifier.to(args.device)
        classifier.eval()
        print(f"[Setup] Classifier loaded from {args.classifier_path}")

    return model, tokenizer, image_processor, classifier


def evaluate_classifier(
    model, tokenizer, image_processor, classifier,
    dataloader, device, args,
) -> Dict:
    """
    Evaluate the classifier by running the VLM with classifier-selected sparsity.
    """
    results = []
    metrics = defaultdict(float)
    total_tokens_pruned = 0
    total_tokens_total = 0

    for batch in tqdm(dataloader, desc="Evaluating classifier"):
        images = batch["images"]
        questions = batch["questions"]
        answers = batch["answers"]
        benchmarks = batch["benchmarks"]

        for i in range(len(images)):
            # Tokenize question
            q_input_ids = tokenizer(
                questions[i], return_tensors="pt",
                padding=False, truncation=True, max_length=256,
            ).input_ids.to(device)
            q_attention_mask = torch.ones_like(q_input_ids)

            # Get classifier prediction (deterministic)
            with torch.no_grad():
                q_emb = classifier.embed_question(q_input_ids, q_attention_mask)
                logits, probs = classifier(q_emb)
                action = classifier.select_action(probs, deterministic=True)
                action_idx = action.item()

            retain_tokn = classifier.get_retain_tokn(action_idx)
            sparsity = classifier.get_sparsity_ratio(action_idx)

            # Run VLM
            prediction = process_single_sample(
                model, tokenizer, image_processor,
                images[i], questions[i], retain_tokn,
                max_new_tokens=args.max_new_tokens, temperature=0.0,
            )

            # Compute accuracy
            acc = answer_match(prediction, answers[i], benchmarks[i])

            # Track pruning stats
            pruned = TOTAL_VISUAL_TOKENS - retain_tokn
            total_tokens_pruned += pruned
            total_tokens_total += TOTAL_VISUAL_TOKENS

            results.append({
                "benchmark": benchmarks[i],
                "question": questions[i][:100],
                "ground_truth": answers[i],
                "prediction": prediction[:200],
                "sparsity_level": action_idx,
                "sparsity_ratio": sparsity,
                "retain_tokn": retain_tokn,
                "correct": bool(acc > 0.5),
            })

            metrics[f"acc_{benchmarks[i]}"] += acc
            metrics[f"count_{benchmarks[i]}"] += 1
            metrics["total_acc"] += acc
            metrics["total_count"] += 1
            metrics["total_sparsity"] += sparsity

    # Aggregate
    aggregated = {}
    aggregated["overall_accuracy"] = metrics["total_acc"] / max(metrics["total_count"], 1)
    aggregated["average_sparsity"] = metrics["total_sparsity"] / max(metrics["total_count"], 1)
    aggregated["atpr"] = total_tokens_pruned / max(total_tokens_total, 1)

    for b in args.benchmarks:
        cnt = metrics.get(f"count_{b}", 0)
        if cnt > 0:
            aggregated[f"{b}_accuracy"] = metrics[f"acc_{b}"] / cnt

    # Sparsity level distribution
    level_counts = defaultdict(int)
    for r in results:
        level_counts[r["sparsity_level"]] += 1
    for level in range(NUM_SPARSITY_LEVELS):
        aggregated[f"level_{level}_count"] = level_counts.get(level, 0)
        aggregated[f"level_{level}_ratio"] = level_counts.get(level, 0) / max(len(results), 1)

    aggregated["num_samples"] = len(results)
    aggregated["results"] = results
    return aggregated


def evaluate_baseline(model, tokenizer, image_processor, dataloader,
                      retain_tokn, args) -> Dict:
    """
    Evaluate SparseVLM with a fixed pruning ratio (baseline).
    """
    results = []
    total_acc = 0.0
    total_count = 0

    # Set fixed sparsity
    os.environ[SPARSEVLM_ENV_VAR] = str(retain_tokn)
    sparsity = 1.0 - (retain_tokn / TOTAL_VISUAL_TOKENS)

    for batch in tqdm(dataloader, desc=f"Baseline (retain={retain_tokn})"):
        images = batch["images"]
        questions = batch["questions"]
        answers = batch["answers"]
        benchmarks = batch["benchmarks"]

        for i in range(len(images)):
            prediction = process_single_sample(
                model, tokenizer, image_processor,
                images[i], questions[i], retain_tokn,
                max_new_tokens=args.max_new_tokens, temperature=0.0,
            )
            acc = answer_match(prediction, answers[i], benchmarks[i])
            total_acc += acc
            total_count += 1

            results.append({
                "benchmark": benchmarks[i],
                "correct": bool(acc > 0.5),
            })

    return {
        "retain_tokn": retain_tokn,
        "sparsity": sparsity,
        "overall_accuracy": total_acc / max(total_count, 1),
        "num_samples": total_count,
        "results": results,
    }


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Load models
    print("[Setup] Loading VLM...")
    model, tokenizer, image_processor, classifier = load_models(args)

    # Load dataset
    print(f"[Setup] Loading evaluation data ({args.samples_per_benchmark} per benchmark)...")
    eval_dataset = MultiBenchmarkDataset(
        benchmarks=args.benchmarks,
        split="test",
        samples_per_benchmark=args.samples_per_benchmark,
        seed=args.seed,
    )
    eval_loader = create_dataloader(
        eval_dataset, batch_size=1, shuffle=False, num_workers=0, seed=args.seed,
    )

    all_results = {}

    # ── Evaluate Classifier ────────────────────────────────
    if classifier is not None:
        print("\n" + "=" * 60)
        print(" Evaluating QA-SparseVLM Classifier")
        print("=" * 60)
        cls_results = evaluate_classifier(
            model, tokenizer, image_processor, classifier,
            eval_loader, args.device, args,
        )
        all_results["QA-SparseVLM"] = cls_results
        print(f"  Overall Accuracy: {cls_results['overall_accuracy']:.4f}")
        print(f"  Average Sparsity: {cls_results['average_sparsity']:.4f}")
        print(f"  ATPR: {cls_results['atpr']:.4f}")
        print(f"  Level distribution:")
        for level in range(NUM_SPARSITY_LEVELS):
            print(f"    Level {level} (sparsity={SPARSITY_RATIOS[level]:.1f}): "
                  f"{cls_results.get(f'level_{level}_count', 0)} samples "
                  f"({cls_results.get(f'level_{level}_ratio', 0)*100:.1f}%)")

    # ── Evaluate Baselines ─────────────────────────────────
    if args.baseline or args.compare:
        print("\n" + "=" * 60)
        print(" Evaluating Baselines (Fixed Sparsity)")
        print("=" * 60)

        baseline_configs = [
            ("SparseVLM-192", 192),
            ("SparseVLM-128", 128),
            ("SparseVLM-96", 96),
            ("SparseVLM-64", 64),
            ("Vanilla-LLaVA (no prune)", 576),
        ]

        for name, retain_tokn in baseline_configs:
            print(f"\n  [{name}] retain_tokn={retain_tokn}")
            bl_result = evaluate_baseline(
                model, tokenizer, image_processor, eval_loader,
                retain_tokn, args,
            )
            all_results[name] = bl_result
            print(f"    Accuracy: {bl_result['overall_accuracy']:.4f}")
            print(f"    Sparsity: {bl_result['sparsity']:.4f}")

    # ── Save Results ───────────────────────────────────────
    # Save metrics summary (without individual results for readability)
    summary = {}
    for name, result in all_results.items():
        summary[name] = {k: v for k, v in result.items() if k != "results"}

    summary_path = os.path.join(args.output_dir, "evaluation_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[Results] Summary saved to {summary_path}")

    # Save full results
    full_path = os.path.join(args.output_dir, "evaluation_full.json")
    with open(full_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"[Results] Full results saved to {full_path}")

    # ── Print Comparison Table ─────────────────────────────
    print("\n" + "=" * 60)
    print(" Comparison Summary")
    print("=" * 60)
    print(f"{'Method':<25s} {'Accuracy':>10s} {'Sparsity':>10s} {'ATPR':>10s}")
    print("-" * 55)
    for name, result in all_results.items():
        acc = result.get("overall_accuracy", 0)
        sparsity = result.get("average_sparsity", result.get("sparsity", 0))
        atpr = result.get("atpr", sparsity)
        print(f"{name:<25s} {acc:>10.4f} {sparsity:>10.4f} {atpr:>10.4f}")


if __name__ == "__main__":
    main()
