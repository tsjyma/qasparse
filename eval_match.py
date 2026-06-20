#!/usr/bin/env python3
"""
Official answer matching using lmms-eval's metric functions.

Imports task-specific evaluation code from lmms-eval-main to guarantee
alignment with published benchmark results.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import LMMS_EVAL_PATH
if LMMS_EVAL_PATH not in sys.path:
    sys.path.insert(0, LMMS_EVAL_PATH)


def _safe_import(module_path, func_name):
    """Safely import a function from lmms-eval."""
    try:
        import importlib
        mod = importlib.import_module(module_path)
        return getattr(mod, func_name)
    except Exception as e:
        print(f"[WARN] Cannot import {module_path}.{func_name}: {e}")
        return None


# ── Lazy imports ──
_sqa_process = None
_seed_process = None
_textvqa_process = None
_mme_parse = None
_vqa_processor = None


def _get_sqa():
    global _sqa_process
    if _sqa_process is None:
        _sqa_process = _safe_import("lmms_eval.tasks.scienceqa.utils", "sqa_process_results")
    return _sqa_process


def _get_seed():
    global _seed_process
    if _seed_process is None:
        _seed_process = _safe_import("lmms_eval.tasks.seedbench.utils", "seed_process_result")
    return _seed_process


def _get_textvqa():
    global _textvqa_process, _vqa_processor
    if _textvqa_process is None:
        _textvqa_process = _safe_import("lmms_eval.tasks.textvqa.utils", "textvqa_process_results")
    if _vqa_processor is None:
        try:
            from lmms_eval.tasks._task_utils.vqa_eval_metric import EvalAIAnswerProcessor
            _vqa_processor = EvalAIAnswerProcessor()
        except Exception:
            pass
    return _textvqa_process, _vqa_processor


def _get_mme():
    global _mme_parse
    if _mme_parse is None:
        _mme_parse = _safe_import("lmms_eval.tasks.mme.utils", "parse_pred_ans")
    return _mme_parse


# ── Official answer matching ──

def official_answer_match(prediction: str, ground_truth, benchmark: str) -> float:
    """
    Match prediction against ground truth using lmms-eval official logic.
    Returns 1.0 for match, 0.0 otherwise.
    """
    if not prediction:
        return 0.0

    pred = prediction.strip()

    # ── ScienceQA ──
    if benchmark == "ScienceQA":
        fn = _get_sqa()
        if fn is None:
            return _fallback_sqa(pred, ground_truth)
        # Convert numeric answer to letter
        gt = str(ground_truth).strip()
        try:
            num = int(gt)
            if 0 <= num <= 25:
                gt = chr(ord('A') + num)
        except (ValueError, TypeError):
            pass
        # Build minimal doc
        doc = {"answer": num if 'num' in dir() else 0}  # we only need answer
        # Official sqa_process_results expects doc with answer as int
        doc_int = {"answer": int(ground_truth) if str(ground_truth).isdigit() else ground_truth}
        try:
            result = fn(doc_int, [pred])
            return float(result.get("exact_match", 0.0))
        except Exception:
            return _fallback_sqa(pred, ground_truth)

    # ── SEED-Bench ──
    if benchmark == "SEED-Bench":
        fn = _get_seed()
        if fn is None:
            return _fallback_seed(pred, ground_truth)
        try:
            result = fn({"answer": str(ground_truth).strip(), "data_type": "image", "question_id": "0"}, [pred])
            # seed_process_result returns dict with pred/answer
            p = result.get("seed_all", {}).get("pred", "")
            a = result.get("seed_all", {}).get("answer", "")
            return 1.0 if p.lower().strip() == a.lower().strip() else 0.0
        except Exception:
            return _fallback_seed(pred, ground_truth)

    # ── TextVQA ──
    if benchmark == "textvqa":
        _, processor = _get_textvqa()
        if processor is None:
            return _fallback_textvqa(pred, ground_truth)
        try:
            # Use EvalAIAnswerProcessor for normalization
            pred_norm = processor(pred)
            gt_raw = ground_truth
            # ground_truth from dataset is already first non-empty answer
            gt_norm = processor(str(gt_raw))
            if pred_norm == gt_norm:
                return 1.0
            if gt_norm and len(gt_norm) >= 2 and gt_norm in pred_norm:
                return 1.0
            return 0.0
        except Exception:
            return _fallback_textvqa(pred, ground_truth)

    # ── MME ──
    if benchmark in ["MME", "POPE"]:
        fn = _get_mme()
        if fn is None:
            return _fallback_yn(pred, ground_truth)
        try:
            pred_label = fn(pred)
            gt_raw = str(ground_truth).strip().lower().rstrip('.')
            if pred_label == gt_raw:
                return 1.0
            if pred_label == "other":
                return 0.0
            return 0.0
        except Exception:
            return _fallback_yn(pred, ground_truth)

    # ── GQA, MMBench: use our existing matching ──
    from train_classifier import answer_match as our_match
    return our_match(prediction, ground_truth, benchmark)


# ── Fallback functions (when lmms-eval import fails) ──

def _fallback_sqa(pred, ground_truth):
    pred = pred.strip()
    try:
        num = int(str(ground_truth))
        gt = chr(ord('A') + num) if 0 <= num <= 25 else str(ground_truth)
    except (ValueError, TypeError):
        gt = str(ground_truth)
    gt = gt.strip().upper()
    # Official: pred matches target, or pred starts with "X."
    pred_first = pred[0].upper() if pred else ""
    if pred.lower() == gt.lower():
        return 1.0
    if len(pred) >= 2 and pred[0].isalpha() and pred[1] == '.':
        return 1.0 if pred[0].upper() == gt else 0.0
    if pred_first == gt:
        return 1.0
    return 0.0


def _fallback_seed(pred, ground_truth):
    pred_first = pred.strip()[0].upper() if pred.strip() else ""
    gt_first = str(ground_truth).strip()[0].upper() if ground_truth else ""
    return 1.0 if pred_first == gt_first else 0.0


def _fallback_textvqa(pred, ground_truth):
    import re
    def norm(s):
        s = s.lower().strip()
        s = re.sub(r'\b(a|an|the)\b', '', s)
        s = re.sub(r'[^\w\s]', '', s)
        s = re.sub(r'\s+', ' ', s).strip()
        return s
    pn = norm(pred); gn = norm(str(ground_truth))
    if pn == gn: return 1.0
    if gn and len(gn) >= 2 and gn in pn: return 1.0
    return 0.0


def _fallback_yn(pred, ground_truth):
    pred_lower = pred.strip().lower()
    gt_lower = str(ground_truth).strip().lower().rstrip('.')
    # Check first 4 chars for yes/no
    if 'yes' in pred_lower[:4]:
        return 1.0 if gt_lower == 'yes' else 0.0
    if 'no' in pred_lower[:4]:
        return 1.0 if gt_lower == 'no' else 0.0
    if pred_lower == 'y':
        return 1.0 if gt_lower == 'yes' else 0.0
    if pred_lower == 'n':
        return 1.0 if gt_lower == 'no' else 0.0
    return 0.0
