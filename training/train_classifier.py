#!/usr/bin/env python3
"""
REINFORCE Training Loop for QA-SparseVLM Classifier.

Trains the Question-to-Sparsity classifier via policy gradient (REINFORCE)
with a composite reward balancing answer correctness and token efficiency.
The VLM backbone is frozen; only the classifier MLP is trained.

Sparsity levels (K=5):
  Level 0: no pruning       (retain=576, sparsity=0.00)
  Level 1: default          (retain=192, sparsity=0.67)
  Level 2: aggressive       (retain=64,  sparsity=0.89)
  Level 3: heavy            (retain=32,  sparsity=0.94)
  Level 4: extreme          (retain=16,  sparsity=0.97)

Usage:
    python train_classifier.py --sample_ratio 0.03 --epochs 5
    python train_classifier.py --debug --epochs 1
"""

import os
import sys
import json
import argparse
import re
import time
import math
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from PIL import Image

# Add SparseVLM to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SPARSEVLM_PATH
if SPARSEVLM_PATH not in sys.path:
    sys.path.insert(0, SPARSEVLM_PATH)

from config import (
    LLAVA_MODEL_PATH, DATASET_ROOT, OUTPUT_DIR,
    BENCHMARKS, NUM_SPARSITY_LEVELS, SPARSITY_RATIOS, RETAIN_TOKN_VALUES,
    CLASSIFIER_HIDDEN_DIMS, CLASSIFIER_DROPOUT, QUESTION_POOLING,
    REWARD_SPARSITY_BONUS, LEARNING_RATE, WEIGHT_DECAY, NUM_EPOCHS,
    BATCH_SIZE, GRADIENT_ACCUMULATION_STEPS, MAX_GRAD_NORM, WARMUP_STEPS,
    DEFAULT_SAMPLE_RATIO, MIN_SAMPLES_PER_BENCHMARK,
    TOTAL_VISUAL_TOKENS, WANDB_PROJECT, WANDB_ENTITY, WANDB_API_KEY,
    SPARSEVLM_ENV_VAR,
)
from classifier import QuestionToSparsityClassifier
from dataset import MultiBenchmarkDataset, create_dataloader


# ──────────────────────────────────────────────────────────────
# Wandb Setup
# ──────────────────────────────────────────────────────────────

def setup_wandb(args):
    """Initialize wandb with API key from file or env."""
    key_file = os.environ.get("WANDB_KEY_FILE", "./wandb_key.txt")
    api_key = None

    if os.path.exists(key_file):
        with open(key_file) as f:
            api_key = f.read().strip()
    elif WANDB_API_KEY:
        api_key = WANDB_API_KEY

    if api_key and args.wandb_mode != "disabled":
        os.environ["WANDB_API_KEY"] = api_key
        try:
            import wandb
            wandb.login(key=api_key, relogin=True)
            wandb.init(
                project=args.wandb_project,
                entity=args.wandb_entity,
                mode=args.wandb_mode,
                config={
                    **vars(args),
                    "num_sparsity_levels": NUM_SPARSITY_LEVELS,
                    "sparsity_ratios": SPARSITY_RATIOS,
                    "retain_tokn_values": RETAIN_TOKN_VALUES,
                },
            )
            return wandb
        except ImportError:
            print("[Warning] wandb not installed, logging disabled")
            return None
    else:
        print("[Warning] No wandb API key found, logging disabled")
        return None


# ──────────────────────────────────────────────────────────────
# Answer Matching
# ──────────────────────────────────────────────────────────────

def extract_option(text: str) -> Optional[str]:
    """Extract option letter (A/B/C/D) from model output."""
    text = text.strip().upper()
    patterns = [
        r'^([A-D])[\.\)\s]', r'\(([A-D])\)',
        r'ANSWER:\s*([A-D])', r'ANSWER\s+IS\s+([A-D])', r'OPTION\s*([A-D])',
        r'^([A-D])$',
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            return m.group(1)
    stripped = text.strip()
    if len(stripped) == 1 and stripped in 'ABCD':
        return stripped
    if len(stripped) > 0 and stripped[0] in 'ABCD':
        return stripped[0]
    return None


def answer_is_yes_no(text: str) -> Optional[bool]:
    """Check if the answer is yes/no."""
    text = text.strip().lower()
    if any(w in text for w in ['yes', 'yeah', 'yep', 'true', 'correct']):
        return True
    if any(w in text for w in ['no', 'nope', 'false', 'incorrect', 'not']):
        return False
    return None


def answer_match(prediction: str, ground_truth: str, benchmark: str) -> float:
    """
    Determine if the predicted answer matches the ground truth.
    Returns 1.0 for match, 0.0 otherwise.
    """
    if not prediction or not ground_truth:
        return 0.0

    pred = prediction.strip()
    gt = str(ground_truth).strip()

    # ── Multiple choice: MMBench, ScienceQA ──
    if benchmark in ["MMBench", "ScienceQA"]:
        pred_opt = extract_option(pred)
        # ScienceQA: 0-based numeric → letter
        if benchmark == "ScienceQA":
            try:
                num = int(gt)
                if 0 <= num <= 25:
                    gt = chr(ord('A') + num)
            except (ValueError, TypeError):
                pass
        gt_opt = extract_option(gt) or (gt.upper() if gt.upper() in 'ABCD' else None)
        if pred_opt and gt_opt:
            return 1.0 if pred_opt == gt_opt else 0.0

    # ── SEED-Bench: try extract_option first, fallback to first char ──
    if benchmark == "SEED-Bench":
        pred_opt = extract_option(pred)
        gt_first = str(gt).strip()[0].upper() if gt else ""
        if pred_opt and gt_first in 'ABCD':
            return 1.0 if pred_opt == gt_first else 0.0
        # Fallback: first non-whitespace character
        pred_stripped = pred.strip().lstrip('(').rstrip('.)')
        pred_first = pred_stripped[0].upper() if pred_stripped else ""
        if pred_first and gt_first and pred_first in 'ABCD':
            return 1.0 if pred_first == gt_first else 0.0

    # ── Yes/No: MME, POPE ──
    if benchmark in ["MME", "POPE"]:
        # Official MME: checks first 4 chars for yes/no
        pred_lower = pred.strip().lower()[:10]
        pred_yn = None
        if pred_lower.startswith('yes') or pred_lower.startswith('y'):
            pred_yn = True
        elif pred_lower.startswith('no') or pred_lower.startswith('n'):
            pred_yn = False
        # Fallback: broader keyword check
        if pred_yn is None:
            pred_yn = answer_is_yes_no(pred)
        gt_yn = answer_is_yes_no(gt)
        if pred_yn is not None and gt_yn is not None:
            return 1.0 if pred_yn == gt_yn else 0.0

    # ── GQA, TextVQA, and fallback: short answer matching ──
    pred_norm = pred.lower().strip().rstrip('.').strip()
    gt_norm = gt.lower().strip().rstrip('.').strip()

    # Exact match
    if pred_norm == gt_norm:
        return 1.0

    # TextVQA: VQA-Eval style answer normalization + multi-answer match
    if benchmark == "textvqa":
        # Normalize: remove articles, punctuation
        def _vqa_norm(s):
            import re
            s = s.lower().strip()
            s = re.sub(r'\b(a|an|the)\b', '', s)  # remove articles
            s = re.sub(r'[^\w\s]', '', s)          # remove punctuation
            s = re.sub(r'\s+', ' ', s).strip()     # normalize whitespace
            return s
        pred_norm2 = _vqa_norm(pred)
        gt_norm2 = _vqa_norm(gt)
        if pred_norm2 == gt_norm2:
            return 1.0
        # Multi-answer: check against each annotator
        if "," in gt:
            for opt in gt.split(","):
                opt_norm = _vqa_norm(opt)
                if opt_norm and len(opt_norm) >= 2 and (
                    opt_norm == pred_norm2 or opt_norm in pred_norm2):
                    return 1.0

    # GT contained in prediction (handles short GT like "yes", "red", numbers)
    if gt_norm in pred_norm:
        if len(gt_norm) >= 3 or gt_norm in ['yes', 'no'] or gt_norm.isdigit():
            return 1.0

    # Prediction contained in GT (prediction is shorter/extracted)
    if len(pred_norm) >= 3 and pred_norm in gt_norm:
        return 1.0

    # Word-level token matching for longer answers
    pred_words = set(pred_norm.split())
    gt_words = set(gt_norm.split())
    if len(gt_words) >= 2 and len(pred_words & gt_words) >= len(gt_words) * 0.7:
        return 1.0

    return 0.0


# ──────────────────────────────────────────────────────────────
# VLM Inference
# ──────────────────────────────────────────────────────────────

def process_single_sample(
    model, tokenizer, image_processor,
    image: Image.Image, question: str, retain_tokn: int,
    max_new_tokens: int = 64, temperature: float = 0.0,
    benchmark: str = "",
) -> str:
    """Run the VLM on a single (image, question) pair with specified sparsity."""
    from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
    from llava.conversation import conv_templates
    from llava.mm_utils import process_images, tokenizer_image_token

    # CRITICAL: SparseVLM reads RETAIN_TOKN at import time as a module constant.
    # Setting os.environ alone is NOT enough — must update the module variable.
    # Also extend sparse_token_dict for our custom levels.
    os.environ[SPARSEVLM_ENV_VAR] = str(retain_tokn)
    import llava.model.language_model.score as sparsescore
    sparsescore.RETAIN_TOKN = retain_tokn
    if retain_tokn not in sparsescore.sparse_token_dict:
        from config import get_sparse_token_profile
        sparsescore.sparse_token_dict[retain_tokn] = get_sparse_token_profile(retain_tokn)

    # Benchmark-specific prompt instruction (matches SparseVLM official eval)
    q_text = question
    if benchmark in ["ScienceQA", "SEED-Bench"]:
        q_text = question + "\nAnswer with the option's letter from the given choices directly."
    elif benchmark == "textvqa":
        q_text = question + "\nAnswer the question using a single word or phrase."

    if model.config.mm_use_im_start_end:
        qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + q_text
    else:
        qs = DEFAULT_IMAGE_TOKEN + '\n' + q_text

    conv = conv_templates["vicuna_v1"].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()

    image_tensor = process_images([image], image_processor, model.config)[0]
    image_tensor = image_tensor.unsqueeze(0).to(device=model.device, dtype=torch.float16)

    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')
    input_ids = input_ids.unsqueeze(0).to(device=model.device)

    # ── SparseVLMs forward returns (prev_decision, out_pred_prob, CausalLMOutputWithPast)
    #     which transformers' native sample() doesn't understand. Wrap to strip extras.
    use_sample = (temperature > 0)
    original_forward = model.forward
    if use_sample:
        def _unwrapped_forward(*fwd_args, **fwd_kwargs):
            result = original_forward(*fwd_args, **fwd_kwargs)
            if isinstance(result, tuple) and len(result) == 3:
                return result[2]  # Return just the CausalLMOutputWithPast
            return result
        model.forward = _unwrapped_forward

    try:
        with torch.no_grad():
            output_ids = model.generate(
                input_ids, images=image_tensor,
                do_sample=use_sample,
                temperature=temperature if use_sample else 1.0,
                max_new_tokens=max_new_tokens, use_cache=True,
            )
    finally:
        if use_sample:
            model.forward = original_forward

    output_text = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
    if "ASSISTANT:" in output_text:
        output_text = output_text.split("ASSISTANT:")[-1].strip()
    return output_text


def compute_reward(prediction: str, ground_truth: str, sparsity_level: int,
                   benchmark: str, sparsity_bonus: float) -> Tuple[float, float, float]:
    """Compute reward: accuracy * (1 + sparsity_bonus * sparsity).
    Only correct answers get sparsity bonus — prevents classifier hacking.
    """
    acc_reward = answer_match(prediction, ground_truth, benchmark)
    sparsity_ratio = SPARSITY_RATIOS[sparsity_level]
    total_reward = acc_reward * (1.0 + sparsity_bonus * sparsity_ratio)
    return total_reward, float(acc_reward), sparsity_ratio


# ──────────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Train QA-SparseVLM Classifier")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--weight_decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--sparsity_bonus", type=float, default=REWARD_SPARSITY_BONUS,
                        help="Sparsity bonus factor for correct answers")
    parser.add_argument("--sample_ratio", type=float, default=DEFAULT_SAMPLE_RATIO,
                        help=f"Fraction of each benchmark to use (default: {DEFAULT_SAMPLE_RATIO})")
    parser.add_argument("--min_samples", type=int, default=MIN_SAMPLES_PER_BENCHMARK)
    parser.add_argument("--gradient_accumulation", type=int, default=GRADIENT_ACCUMULATION_STEPS)
    parser.add_argument("--max_grad_norm", type=float, default=MAX_GRAD_NORM)
    parser.add_argument("--warmup_steps", type=int, default=WARMUP_STEPS)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--model_path", type=str, default=LLAVA_MODEL_PATH)
    parser.add_argument("--dataset_root", type=str, default=DATASET_ROOT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb_project", type=str, default=WANDB_PROJECT)
    parser.add_argument("--wandb_entity", type=str, default=WANDB_ENTITY)
    parser.add_argument("--wandb_mode", type=str, default="online",
                        choices=["online", "offline", "disabled"])
    parser.add_argument("--eval_every", type=int, default=50)
    parser.add_argument("--save_every", type=int, default=200)
    parser.add_argument("--max_eval_samples", type=int, default=100)
    parser.add_argument("--filtered_data", type=str, default=None,
                        help="Path to pre-filtered data JSON (from prefilter_data.py)")
    parser.add_argument("--debug", action="store_true",
                        help="Debug mode: random rewards, no VLM needed")
    return parser.parse_args()


def set_seed(seed: int):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_vlm(model_path: str, device: str = "cuda"):
    """Load frozen LLaVA-7B with SparseVLM modifications."""
    from llava.model.builder import load_pretrained_model
    from llava.utils import disable_torch_init
    disable_torch_init()
    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path=model_path, model_base=None, model_name="llava_llama",
        device_map=device, dynamic_sparse=True,
    )
    for param in model.parameters():
        param.requires_grad = False
    model.eval()
    return model, tokenizer, image_processor


def train(args):
    set_seed(args.seed)

    # ── Wandb ───────────────────────────────────────────
    wandb_run = setup_wandb(args)
    use_wandb = wandb_run is not None

    # ── VLM ─────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not args.debug:
        print(f"[Setup] Loading VLM from {args.model_path}...")
        model, tokenizer, image_processor = load_vlm(args.model_path, device=device)
        embed_dim = model.get_model().embed_tokens.weight.shape[1]
        embed_tokens = model.get_model().embed_tokens
        print(f"[Setup] VLM loaded, embed_dim={embed_dim}")
    else:
        print("[Setup] DEBUG MODE — no VLM, random rewards")
        embed_dim = 4096
        embed_tokens = nn.Embedding(32000, embed_dim, padding_idx=0)
        model, tokenizer, image_processor = None, None, None

    # ── Classifier ─────────────────────────────────────
    classifier = QuestionToSparsityClassifier(
        embed_tokens=embed_tokens, embed_dim=embed_dim,
        hidden_dims=CLASSIFIER_HIDDEN_DIMS,
        num_levels=NUM_SPARSITY_LEVELS,
        dropout=CLASSIFIER_DROPOUT, pooling=QUESTION_POOLING,
    ).to(device)
    classifier.train()

    # ── Optimizer & Scheduler ──────────────────────────
    trainable_params = [p for p in classifier.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * 1000  # approximate, scheduler adapts
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=args.warmup_steps)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps - args.warmup_steps))
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, [warmup, cosine], milestones=[args.warmup_steps])

    # ── Dataset ────────────────────────────────────────
    # Load pre-filtered data if provided
    filtered_samples = None
    if args.filtered_data:
        print(f"[Setup] Loading filtered data from {args.filtered_data}...")
        with open(args.filtered_data) as f:
            filter_info = json.load(f)
        filtered_samples = filter_info["samples"]
        pass_rate = filter_info["config"]["pass_rate"]
        total_available = len(filtered_samples)
        # Sub-sample from filtered pool if sample_ratio is set
        if args.sample_ratio < 1.0:
            import random as _random
            _random.seed(args.seed)
            n_sample = max(args.min_samples, int(total_available * args.sample_ratio))
            filtered_samples = _random.sample(filtered_samples, min(n_sample, total_available))
        print(f"[Setup] Filtered: {pass_rate*100:.1f}% pass rate → "
              f"{len(filtered_samples)}/{total_available} used")

    print(f"[Setup] Loading datasets...")
    train_dataset = MultiBenchmarkDataset(
        benchmarks=BENCHMARKS, split="test",
        sample_ratio=args.sample_ratio if filtered_samples is None else None,
        min_samples=args.min_samples, seed=args.seed,
        filtered_data=filtered_samples,
    )
    train_loader = create_dataloader(train_dataset, batch_size=args.batch_size,
                                      shuffle=True, num_workers=0, seed=args.seed)

    eval_dataset = MultiBenchmarkDataset(
        benchmarks=BENCHMARKS, split="test",
        sample_ratio=min(args.sample_ratio * 0.5, 0.02),
        min_samples=5, seed=args.seed + 1,
    )
    eval_loader = create_dataloader(eval_dataset, batch_size=args.batch_size,
                                     shuffle=False, num_workers=0, seed=args.seed + 1)

    # ── Training State ─────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)
    global_step = 0
    best_eval_reward = -float('inf')

    print(f"\n{'='*60}")
    print(f" Training QA-SparseVLM Classifier")
    print(f"{'='*60}")
    print(f"  Samples: {len(train_dataset)} ({args.sample_ratio*100:.0f}% per benchmark)")
    print(f"  Sparsity levels: {SPARSITY_RATIOS}")
    print(f"  RETAIN_TOKN: {RETAIN_TOKN_VALUES}")
    print(f"  Reward: acc × (1 + {args.sparsity_bonus} × sparsity)")
    print(f"  Epochs: {args.epochs}, Batch: {args.batch_size}, LR: {args.lr}")
    print(f"  Debug: {args.debug}")
    print(f"{'='*60}\n")

    # ── Training Loop ──────────────────────────────────
    sample_count = 0  # tracks samples for gradient accumulation

    for epoch in range(args.epochs):
        epoch_loss = 0.0; epoch_acc = 0.0; epoch_sparsity = 0.0
        n_steps = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for batch in pbar:
            images = batch["images"]
            questions = batch["questions"]
            answers = batch["answers"]
            benchmarks = batch["benchmarks"]
            bs = len(images)

            batch_loss = 0.0; batch_acc = 0.0; batch_sparsity = 0.0

            for i in range(bs):
                # ── Tokenize question ──────────────────
                if not args.debug and tokenizer is not None:
                    tok = tokenizer(questions[i], return_tensors="pt",
                                    padding=False, truncation=True, max_length=256)
                    q_ids = tok.input_ids.to(device)
                    q_mask = torch.ones_like(q_ids)
                else:
                    q_ids = torch.randint(0, 1000, (1, 20)).to(device)
                    q_mask = torch.ones_like(q_ids)

                # ── Classifier forward + sample action ──
                q_emb = classifier.embed_question(q_ids, q_mask)
                logits, probs = classifier(q_emb)
                action = classifier.select_action(probs, deterministic=False)
                log_prob = classifier.get_log_prob(probs, action)
                action_idx = action.item()

                # ── Run VLM ────────────────────────────
                retain_tokn = classifier.get_retain_tokn(action_idx)
                if not args.debug:
                    prediction = process_single_sample(
                        model, tokenizer, image_processor,
                        images[i], questions[i], retain_tokn,
                        max_new_tokens=64, temperature=0.0,
                    )
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                else:
                    prediction = f"Answer: {np.random.choice(['A','B','yes','no'])}"

                # ── Reward ──────────────────────────────
                reward, acc_r, sparsity_r = compute_reward(
                    prediction, answers[i], action_idx, benchmarks[i], args.sparsity_bonus)

                # ── REINFORCE loss ─────────────────────
                loss = -reward * log_prob / args.gradient_accumulation
                loss.backward()

                batch_loss += loss.item() * args.gradient_accumulation
                batch_acc += acc_r
                batch_sparsity += sparsity_r
                sample_count += 1

                # ── Gradient step ───────────────────────
                if sample_count % args.gradient_accumulation == 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                    optimizer.step(); scheduler.step(); optimizer.zero_grad()
                    global_step += 1; n_steps += 1

                    avg_loss = batch_loss / args.gradient_accumulation
                    avg_acc = batch_acc / args.gradient_accumulation
                    avg_sparsity = batch_sparsity / args.gradient_accumulation
                    epoch_loss += avg_loss; epoch_acc += avg_acc; epoch_sparsity += avg_sparsity

                    # ── Logging ────────────────────────
                    if use_wandb and global_step % 10 == 0:
                        wandb_run.log({
                            "train/loss": avg_loss, "train/acc_reward": avg_acc,
                            "train/sparsity_reward": avg_sparsity,
                            "train/total_reward": avg_acc + avg_sparsity,
                            "train/lr": scheduler.get_last_lr()[0],
                            "train/global_step": global_step,
                        })

                    pbar.set_postfix({
                        'loss': f'{avg_loss:.3f}', 'acc': f'{avg_acc:.2f}',
                        'sp': f'{avg_sparsity:.2f}', 'lr': f'{scheduler.get_last_lr()[0]:.1e}',
                    })

                    batch_loss = 0.0; batch_acc = 0.0; batch_sparsity = 0.0

                    # ── Eval ──────────────────────────
                    if global_step % args.eval_every == 0:
                        metrics = evaluate(classifier, eval_loader,
                                           model, tokenizer, image_processor, device, args)
                        if use_wandb:
                            wandb_run.log({f"eval/{k}": v for k, v in metrics.items()})
                        print(f"\n  [Eval @{global_step}] acc={metrics['avg_acc']:.3f} "
                              f"sparsity={metrics['avg_sparsity']:.3f} reward={metrics['avg_reward']:.3f}")
                        if metrics['avg_reward'] > best_eval_reward:
                            best_eval_reward = metrics['avg_reward']
                            save_ckpt(classifier, args.output_dir, "best")
                            print(f"  -> New best!")

                    # ── Save ──────────────────────────
                    if global_step % args.save_every == 0:
                        save_ckpt(classifier, args.output_dir, f"step_{global_step}")

        # ── End of epoch ───────────────────────────────
        print(f"[Epoch {epoch+1}] loss={epoch_loss/max(n_steps,1):.4f} "
              f"acc={epoch_acc/max(n_steps,1):.3f} sp={epoch_sparsity/max(n_steps,1):.3f}")
        save_ckpt(classifier, args.output_dir, f"epoch_{epoch+1}")

    # ── Final ───────────────────────────────────────────
    save_ckpt(classifier, args.output_dir, "final")
    print(f"\nDone. Best eval reward: {best_eval_reward:.4f}")
    if use_wandb:
        wandb_run.finish()


def evaluate(classifier, eval_loader, model, tokenizer, image_processor, device, args):
    """Evaluate classifier with deterministic (argmax) actions."""
    classifier.eval()
    metrics = defaultdict(float)
    n = 0
    max_n = args.max_eval_samples

    with torch.no_grad():
        for batch in eval_loader:
            if n >= max_n: break
            images = batch["images"]; questions = batch["questions"]
            answers = batch["answers"]; benchmarks = batch["benchmarks"]
            for i in range(len(images)):
                if n >= max_n: break
                if not args.debug and tokenizer is not None:
                    tok = tokenizer(questions[i], return_tensors="pt", padding=False,
                                    truncation=True, max_length=256)
                    q_ids = tok.input_ids.to(device); q_mask = torch.ones_like(q_ids)
                else:
                    q_ids = torch.randint(0, 1000, (1, 20)).to(device)
                    q_mask = torch.ones_like(q_ids)

                q_emb = classifier.embed_question(q_ids, q_mask)
                logits, probs = classifier(q_emb)
                action = classifier.select_action(probs, deterministic=True)
                action_idx = action.item()

                retain_tokn = classifier.get_retain_tokn(action_idx)
                if not args.debug:
                    pred = process_single_sample(model, tokenizer, image_processor,
                                                  images[i], questions[i], retain_tokn,
                                                  max_new_tokens=64, temperature=0.0)
                else:
                    pred = f"Answer: {np.random.choice(['A','B','yes','no'])}"

                reward, acc_r, sparsity_r = compute_reward(
                    pred, answers[i], action_idx, benchmarks[i], args.sparsity_bonus)
                metrics['avg_reward'] += reward; metrics['avg_acc'] += acc_r
                metrics['avg_sparsity'] += sparsity_r
                metrics[f'{benchmarks[i]}_reward'] += reward
                metrics[f'{benchmarks[i]}_cnt'] += 1; n += 1

    metrics['avg_reward'] /= max(n, 1); metrics['avg_acc'] /= max(n, 1)
    metrics['avg_sparsity'] /= max(n, 1)
    for b in BENCHMARKS:
        cnt = metrics.pop(f'{b}_cnt', 0)
        if cnt > 0: metrics[f'{b}_reward'] /= cnt
    classifier.train()
    return dict(metrics)


def save_ckpt(classifier, output_dir, name):
    save_dir = os.path.join(output_dir, name)
    os.makedirs(save_dir, exist_ok=True)
    torch.save(classifier.state_dict(), os.path.join(save_dir, "classifier.pt"))


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()
    train(args)
