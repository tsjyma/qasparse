#!/usr/bin/env python3
"""
Official SparseVLM Evaluation with QA-SparseVLM Classifier.

Uses SparseVLM's official inference pipeline (model_vqa_loader) but
replaces fixed sparsity with classifier-selected per-question sparsity.

Flow:
  1. Load SparseVLM model + QA-SparseVLM classifier
  2. For each question, classifier predicts sparsity level
  3. Run SparseVLM inference with that level
  4. Save answers in official format for scoring by SparseVLM eval scripts

Usage:
    # ScienceQA
    python eval_official_v2.py --dataset sqa
    
    # All benchmarks
    python eval_official_v2.py --dataset all
"""

import os, sys, json, argparse, time
from typing import Dict, List, Optional

import torch
import numpy as np
from tqdm import tqdm
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SPARSEVLM_PATH
if SPARSEVLM_PATH not in sys.path:
    sys.path.insert(0, SPARSEVLM_PATH)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    LLAVA_MODEL_PATH, RETAIN_TOKN_VALUES, SPARSITY_RATIOS,
    NUM_SPARSITY_LEVELS, SPARSEVLM_ENV_VAR,
)
from classifier_multimodal import MultimodalClassifier
import llava.model.language_model.score as sparsescore


# ── Paths (using SparseVLM official data) ──
OFFICIAL_DATA = {
    "sqa": {
        "name": "ScienceQA",
        "question_file": os.path.join(SPARSEVLM_PATH, "playground/data/eval/scienceqa/llava_test_CQM-A.json"),
        "image_folder": os.path.join(SPARSEVLM_PATH, "playground/data/eval/scienceqa/images/test"),
        "answer_key": "text",
    },
    "textvqa": {
        "name": "TextVQA",
        "question_file": os.path.join(SPARSEVLM_PATH, "playground/data/eval/textvqa/llava_textvqa_val_v051_ocr.jsonl"),
        "image_folder": os.path.join(SPARSEVLM_PATH, "playground/data/eval/textvqa/train_images"),
        "answer_key": "text",
    },
    "gqa": {
        "name": "GQA",
        "question_file": os.path.join(SPARSEVLM_PATH, "playground/data/eval/gqa/llava_gqa_testdev_balanced.jsonl"),
        "image_folder": os.path.join(SPARSEVLM_PATH, "playground/data/eval/gqa/data/images"),
        "answer_key": "text",
    },
    "mme": {
        "name": "MME",
        "question_file": os.path.join(SPARSEVLM_PATH, "playground/data/eval/MME/llava_mme.jsonl"),
        "image_folder": os.path.join(SPARSEVLM_PATH, "playground/data/eval/MME/MME_Benchmark_release_version"),
        "answer_key": "text",
    },
    "pope": {
        "name": "POPE",
        "question_file": os.path.join(SPARSEVLM_PATH, "playground/data/eval/pope/llava_pope_test.jsonl"),
        "image_folder": os.path.join(SPARSEVLM_PATH, "playground/data/eval/pope/val2014"),
        "answer_key": "text",
    },
    "mmbench": {
        "name": "MMBench",
        "question_file": None,  # uses TSV format, different pipeline
        "image_folder": None,
        "answer_key": "text",
    },
    "seed": {
        "name": "SEED-Bench",
        "question_file": None,  # uses different format
        "image_folder": None,
        "answer_key": "text",
    },
}

BENCHMARKS = ["sqa", "textvqa", "gqa", "mme", "pope"]

# ── Parsing ──

def get_args():
    p = argparse.ArgumentParser(description="Official SparseVLM eval with classifier")
    p.add_argument("--dataset", type=str, default="all",
                   choices=["all"] + BENCHMARKS)
    p.add_argument("--model_path", type=str, default=LLAVA_MODEL_PATH)
    p.add_argument("--classifier_path", type=str,
                   default="checkpoints/supervised_mm/best/classifier.pt")
    p.add_argument("--output_dir", type=str, default="checkpoints/eval_official")
    p.add_argument("--max_samples", type=int, default=0,
                   help="Max samples per dataset (0=all)")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


# ── Model Loading ──

def load_models(model_path, classifier_path, device):
    from llava.model.builder import load_pretrained_model
    from llava.utils import disable_torch_init
    from transformers import AutoTokenizer
    import logging
    logging.getLogger("llava.model.language_model.utils").handlers.clear()

    disable_torch_init()
    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path=model_path, model_base=None, model_name="llava_llama",
        device_map=device, dynamic_sparse=True)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()

    # Load multimodal classifier
    embed_tokens = model.get_model().embed_tokens
    vision_tower = model.get_vision_tower()
    embed_dim = embed_tokens.weight.shape[1]
    dummy = torch.randn(1, 3, 336, 336).to(device=device, dtype=torch.float16)
    with torch.no_grad():
        vis_out = vision_tower(dummy)
    vision_dim = vis_out.shape[-1]

    ckpt = torch.load(classifier_path, map_location="cpu")
    linear_shapes = {}
    for k, v in ckpt.items():
        if k.startswith("mlp.") and k.endswith(".weight"):
            idx = int(k.split(".")[1])
            linear_shapes[idx] = (v.shape[0], v.shape[1])
    sorted_idx = sorted(linear_shapes.keys())
    hidden_dims = [linear_shapes[i][0] for i in sorted_idx[:-1]]
    print(f"  Classifier hidden_dims: {hidden_dims}")

    classifier = MultimodalClassifier(
        embed_tokens=embed_tokens, vision_tower=vision_tower,
        embed_dim=embed_dim, vision_dim=vision_dim,
        hidden_dims=hidden_dims, num_levels=NUM_SPARSITY_LEVELS,
        dropout=0.0,
    ).to(device)
    classifier.load_state_dict(ckpt, strict=True)
    classifier.eval()

    std_tokenizer = AutoTokenizer.from_pretrained(model_path)
    return tokenizer, model, image_processor, classifier, std_tokenizer


def set_sparsity(retain_tokn):
    from config import get_sparse_token_profile
    os.environ[SPARSEVLM_ENV_VAR] = str(retain_tokn)
    sparsescore.RETAIN_TOKN = retain_tokn
    if retain_tokn not in sparsescore.sparse_token_dict:
        sparsescore.sparse_token_dict[retain_tokn] = get_sparse_token_profile(retain_tokn)


# ── Inference ──

def extract_text_from_result(result, dataset_name):
    """Extract text from model output (SparseVLM format)."""
    if isinstance(result, dict):
        return result.get("text", str(result))
    return str(result)


def run_classifier_inference(classifier, std_tokenizer, image_processor, 
                              question, image, device):
    """Predict sparsity level from question + image."""
    from llava.mm_utils import process_images
    tok = std_tokenizer(question, return_tensors="pt", truncation=True, max_length=256)
    q_ids = tok.input_ids.to(device)
    q_mask = torch.ones_like(q_ids)
    img_tensor = process_images([image], image_processor, classifier.vision_tower.config)[0]
    img_tensor = img_tensor.unsqueeze(0).to(device=device, dtype=torch.float16)
    with torch.no_grad():
        q_emb = classifier.embed_question(q_ids, q_mask)
        v_emb = classifier.embed_vision(img_tensor)
        logits, probs = classifier(q_emb, v_emb)
        level = probs.argmax(dim=-1).item()
    return level


def load_questions(dataset_name, max_samples=0):
    """Load official SparseVLM question file."""
    info = OFFICIAL_DATA[dataset_name]
    path = info["question_file"]
    if path is None:
        raise ValueError(f"No question file defined for {dataset_name}")

    if path.endswith(".jsonl"):
        with open(path) as f:
            questions = [json.loads(line) for line in f if line.strip()]
    elif path.endswith(".json"):
        with open(path) as f:
            questions = json.load(f)
    else:
        raise ValueError(f"Unknown format: {path}")

    if max_samples > 0:
        questions = questions[:max_samples]
    print(f"  Loaded {len(questions)} questions")
    return questions


def run_eval_official(args, dataset_name, model, tokenizer, image_processor, classifier, std_tokenizer, device):
    """Run official SparseVLM eval with classifier-based sparsity."""
    from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
    from llava.conversation import conv_templates
    from llava.mm_utils import process_images, tokenizer_image_token

    info = OFFICIAL_DATA[dataset_name]
    questions = load_questions(dataset_name, args.max_samples)
    results = []
    level_dist = {}

    for i, item in enumerate(tqdm(questions, desc=dataset_name)):
        # Extract question text and image
        if "conversations" in item:
            q_text = item["conversations"][0]["value"].replace("<image>", "").strip()
        elif "text" in item:
            q_text = item["text"]
        else:
            q_text = item.get("question", "")

        # Load image
        if "image" in item:
            img_path = os.path.join(info["image_folder"], item["image"])
            image = Image.open(img_path).convert("RGB")
        elif "image_id" in item:
            # GQA format
            img_path = os.path.join(info["image_folder"], f"{item['image_id']}.jpg")
            image = Image.open(img_path).convert("RGB")
        else:
            image = Image.new('RGB', (336, 336))

        # ── Classifier predicts sparsity level ──
        level = run_classifier_inference(classifier, std_tokenizer, image_processor,
                                          q_text, image, device)
        retain_tokn = RETAIN_TOKN_VALUES[level]
        sparsity = SPARSITY_RATIOS[level]
        level_dist[level] = level_dist.get(level, 0) + 1
        set_sparsity(retain_tokn)

        # ── Official SparseVLM inference ──
        # Add special prompt for ScienceQA
        if dataset_name == "sqa":
            q_text = q_text + "\nAnswer with the option's letter from the given choices directly."

        if model.config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + q_text
        else:
            qs = DEFAULT_IMAGE_TOKEN + '\n' + q_text

        conv = conv_templates["vicuna_v1"].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        img_tensor = process_images([image], image_processor, model.config)[0]
        img_tensor = img_tensor.unsqueeze(0).half().cuda()
        input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()

        with torch.inference_mode():
            output_ids = model.generate(
                input_ids, images=img_tensor,
                do_sample=(args.temperature > 0),
                temperature=args.temperature if args.temperature > 0 else 1.0,
                max_new_tokens=64, use_cache=True,
            )

        output_text = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        qid = item.get("question_id", item.get("id", str(i)))

        results.append({
            "question_id": qid,
            "text": output_text,
            "prompt": prompt,
            "level": level,
            "retain_tokn": retain_tokn,
            "sparsity": sparsity,
        })
        torch.cuda.empty_cache()

    # ── Save ──
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"{dataset_name}_answers.jsonl")
    with open(out_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    # Stats
    total = len(results)
    avg_sp = sum(r["sparsity"] for r in results) / max(total, 1)
    print(f"\n  [{dataset_name}] {total} questions")
    print(f"  Avg sparsity: {avg_sp:.4f}")
    print(f"  Level dist: {dict(sorted(level_dist.items()))}")
    print(f"  Saved: {out_path}")
    return out_path


# ── Main ──

def main():
    args = get_args()

    print("=" * 60)
    print(" Loading models...")
    print("=" * 60)
    tokenizer, model, image_processor, classifier, std_tokenizer = load_models(
        args.model_path, args.classifier_path, args.device)

    datasets = BENCHMARKS if args.dataset == "all" else [args.dataset]
    for ds_name in datasets:
        print(f"\n{'='*60}")
        print(f" Evaluating: {ds_name} ({OFFICIAL_DATA[ds_name]['name']})")
        print("=" * 60)
        try:
            run_eval_official(args, ds_name, model, tokenizer, image_processor,
                            classifier, std_tokenizer, args.device)
        except Exception as e:
            print(f"  SKIP {ds_name}: {e}")
            import traceback
            traceback.print_exc()

    print(f"\nResults saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
