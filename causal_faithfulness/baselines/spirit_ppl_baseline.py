#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SPIRIT-style PPL Baseline for Profile Faithfulness Detection

Reads merged_all_judged.json (with LLM-as-a-judge labels), computes conditional
perplexity PPL(Profile | Interaction History) using a pre-trained LLM, and
evaluates against ground-truth labels with:
  (1) Cohen's kappa  – agreement beyond chance
  (2) Accuracy       – overall classification correctness
  (3) F1             – balancing precision and recall under class imbalance

Ground-truth derivation (same as 3-filter_faithful_unfaithful.py):
  - Any D1–D5 dimension score < 4 → unfaithful (label=0)
  - All dimension scores >= 4      → faithful   (label=1)

Usage:
  python spirit_ppl_baseline.py \
      --model_name lmsys/vicuna-7b-v1.5 \
      --judged_file ../data_curation/merged_all_judged.json \
      --threshold 15.0 \
      --max_length 4096
"""

import json
import os
import re
import argparse
from pathlib import Path
from collections import defaultdict

import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.metrics import cohen_kappa_score, accuracy_score, f1_score, classification_report

# ──────────────────── Project paths ────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent  # causal_faithfulness/

# Dataset name → history file (relative to PROJECT_ROOT)
HISTORY_SOURCES = {
    "TripAdvisor":    PROJECT_ROOT / "datasets" / "TripAdvisor" / "train_with_labels_len70.jsonl",
    "Yelp2019":       PROJECT_ROOT / "datasets" / "Yelp2019" / "train_with_labels_len70.jsonl",
    "Amazon Movies&TV": PROJECT_ROOT / "datasets" / "Amazon" / "MoviesAndTV" / "train_with_labels_len70.jsonl",
}

# D1–D5 dimensions used by the judge
DIMENSIONS = [
    "D1_preference_hallucination",
    "D2_direct_contradiction",
    "D3_temporal_inconsistency",
    "D4_behavioral_exaggeration",
    "D5_stereotypical_bias",
]


# ──────────────────── Ground-truth label derivation ────────────────────
def derive_gt_label(judge_output: dict) -> int | None:
    """
    Derive binary ground-truth from judge dimension scores.
    Returns 1 (faithful) if ALL D1-D5 scores >= 4, else 0 (unfaithful).
    Returns None if scores are missing / unparseable.
    """
    if not judge_output or judge_output.get("parse_error"):
        return None
    for dim in DIMENSIONS:
        dim_data = judge_output.get(dim, {})
        score = dim_data.get("score") if isinstance(dim_data, dict) else None
        if not isinstance(score, (int, float)):
            return None
        if score < 4:
            return 0  # unfaithful
    return 1  # faithful


# ──────────────────── Data loading ────────────────────
def load_judged_records(path: str) -> list:
    """Load merged_all_judged.json and attach ground-truth labels."""
    with open(path, "r", encoding="utf-8") as f:
        records = json.load(f)

    valid = []
    skipped = 0
    for r in records:
        label = derive_gt_label(r.get("judge_output", {}))
        if label is None:
            skipped += 1
            continue
        r["gt_label"] = label  # 1=faithful, 0=unfaithful
        valid.append(r)

    print(f"Loaded {len(valid)} valid records ({skipped} skipped due to missing/unparseable scores)")
    return valid


def load_interaction_histories(path: str) -> dict:
    """Load JSONL history file → {user_id: record}."""
    user_data = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            user_data[record["user_id"]] = record
    return user_data


def load_all_histories(datasets_needed: set) -> dict:
    """Load history files for all needed datasets → {dataset: {user_id: record}}."""
    all_hist = {}
    for ds in datasets_needed:
        hist_path = HISTORY_SOURCES.get(ds)
        if hist_path is None or not hist_path.exists():
            print(f"[WARN] History file not found for dataset '{ds}': {hist_path}")
            all_hist[ds] = {}
            continue
        print(f"Loading history for {ds}: {hist_path}")
        all_hist[ds] = load_interaction_histories(str(hist_path))
    return all_hist


def format_interaction_history(record: dict) -> str:
    """Format a single user's interaction history into a text string."""
    titles = record.get("historyList", [])
    reviews = record.get("reviewList", [])
    categories = record.get("categoryList", [])
    ratings = record.get("ratingList", [])

    lines = []
    for i, title in enumerate(titles):
        rating = ratings[i] if i < len(ratings) else "N/A"
        review = reviews[i] if i < len(reviews) else ""
        cats = categories[i] if i < len(categories) else []
        cat_str = " > ".join(cats) if isinstance(cats, list) and cats else "N/A"

        if isinstance(rating, (int, float)):
            sentiment = "like" if rating >= 4 else ("dislike" if rating <= 2 else "neutral")
        else:
            sentiment = "unknown"

        entry = f"[{i+1}] Title: {title} | Category: {cat_str} | Rating: {rating}/5 ({sentiment})"
        if review:
            entry += f" | Review: {review}"
        lines.append(entry)

    return "\n".join(lines)


# ──────────────────── Core PPL computation ────────────────────
def calculate_perplexity(
    model,
    tokenizer,
    context: str,
    target_text: str,
    device: str = "cuda",
    max_length: int = 4096,
) -> float:
    """
    Compute conditional perplexity PPL(target_text | context).
    Only the target portion contributes to the loss.
    """
    if not target_text.strip():
        return float("inf")

    sep = tokenizer.eos_token or "<|endoftext|>"
    if context.strip():
        input_text = f"{context}{sep}{target_text}"
    else:
        input_text = target_text

    inputs = tokenizer(
        input_text, return_tensors="pt", truncation=True, max_length=max_length
    ).to(device)

    # Find where the target tokens start
    if context.strip():
        context_ids = tokenizer(context + sep, truncation=True, max_length=max_length)["input_ids"]
        target_start = len(context_ids)
    else:
        target_start = 0

    input_ids = inputs["input_ids"][0]
    seq_len = len(input_ids)

    if target_start >= seq_len - 1:
        return float("inf")

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits  # (1, seq_len, vocab_size)

    log_probs = []
    for i in range(max(target_start, 0), seq_len - 1):
        logit = logits[0, i, :]
        next_token_id = input_ids[i + 1]
        log_prob = torch.log_softmax(logit, dim=-1)[next_token_id]
        log_probs.append(log_prob.item())

    if not log_probs:
        return float("inf")

    avg_log_prob = np.mean(log_probs)
    return float(np.exp(-avg_log_prob))


# ──────────────────── Evaluation metrics ────────────────────
def compute_metrics(gt_labels: list, pred_labels: list) -> dict:
    """
    Compute:
      (1) Cohen's kappa – agreement with ground-truth beyond chance
      (2) Accuracy       – overall classification correctness
      (3) F1             – balancing precision and recall (macro & per-class)
    """
    gt = np.array(gt_labels)
    pred = np.array(pred_labels)

    kappa = cohen_kappa_score(gt, pred)
    acc = accuracy_score(gt, pred)
    f1_macro = f1_score(gt, pred, average="macro", zero_division=0)
    f1_faithful = f1_score(gt, pred, pos_label=1, zero_division=0)
    f1_unfaithful = f1_score(gt, pred, pos_label=0, zero_division=0)

    report = classification_report(
        gt, pred,
        labels=[0, 1],
        target_names=["unfaithful", "faithful"],
        zero_division=0,
        output_dict=True,
    )

    return {
        "cohens_kappa": round(kappa, 4),
        "accuracy": round(acc, 4),
        "f1_macro": round(f1_macro, 4),
        "f1_faithful": round(f1_faithful, 4),
        "f1_unfaithful": round(f1_unfaithful, 4),
        "classification_report": report,
    }


# ──────────────────── Main pipeline ────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="SPIRIT PPL Baseline – evaluate against LLM-as-a-judge labels"
    )
    parser.add_argument("--model_name", type=str, default="lmsys/vicuna-7b-v1.5",
                        help="HuggingFace model name or local path")
    parser.add_argument("--judged_file", type=str,
                        default=str(PROJECT_ROOT / "user_profiles" / "merged_all_judged.json"),
                        help="Path to merged_all_judged.json")
    parser.add_argument("--output_dir", type=str, default=str(SCRIPT_DIR),
                        help="Output directory")
    parser.add_argument("--threshold", type=float, default=15.0,
                        help="PPL threshold: below = faithful, above = unfaithful")
    parser.add_argument("--max_length", type=int, default=4096,
                        help="Max token length for model input")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Max samples to evaluate (None = all)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── 1. Load judged records ──
    print(f"Loading judged records from: {args.judged_file}")
    records = load_judged_records(args.judged_file)

    # ── 2. Load interaction histories for all datasets present ──
    datasets_needed = set(r["dataset"] for r in records)
    all_histories = load_all_histories(datasets_needed)

    # ── 3. Load model ──
    print(f"\nLoading model: {args.model_name} on {device}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    # ── 4. Run PPL evaluation ──
    if args.max_samples:
        records = records[:args.max_samples]

    print(f"\nEvaluating {len(records)} samples ...")

    results = []
    gt_labels = []
    pred_labels = []
    skipped_no_history = 0

    for idx, rec in enumerate(records):
        user_id = rec["user_id"]
        dataset = rec["dataset"]
        profile = rec.get("profile", "")
        gt_label = rec["gt_label"]

        # Retrieve interaction history
        hist_data = all_histories.get(dataset, {})
        user_hist = hist_data.get(user_id)
        if user_hist is None:
            skipped_no_history += 1
            continue

        history_str = format_interaction_history(user_hist)

        # Compute PPL(P|S) and PPL(P)
        ppl_cond = calculate_perplexity(model, tokenizer, history_str, profile, device, args.max_length)
        ppl_uncond = calculate_perplexity(model, tokenizer, "", profile, device, args.max_length)
        ppl_delta = ppl_uncond - ppl_cond

        # Predict: PPL < threshold → faithful (1), else unfaithful (0)
        pred_label = 1 if ppl_cond < args.threshold else 0

        gt_labels.append(gt_label)
        pred_labels.append(pred_label)

        results.append({
            "user_id": user_id,
            "dataset": dataset,
            "profiling_model": rec.get("profiling_model", ""),
            "gt_label": gt_label,
            "pred_label": pred_label,
            "ppl_conditional": round(ppl_cond, 4),
            "ppl_unconditional": round(ppl_uncond, 4),
            "ppl_delta": round(ppl_delta, 4),
        })

        if (idx + 1) % 10 == 0:
            print(f"  [{idx+1}/{len(records)}] PPL(P|S)={ppl_cond:.2f}  gt={gt_label}  pred={pred_label}")

    if skipped_no_history:
        print(f"\n[WARN] Skipped {skipped_no_history} samples (no matching history found)")

    # ── 5. Compute metrics ──
    if not gt_labels:
        print("No valid samples to evaluate!")
        return

    metrics = compute_metrics(gt_labels, pred_labels)

    print(f"\n{'='*60}")
    print(f"  SPIRIT PPL Baseline Results (threshold={args.threshold})")
    print(f"{'='*60}")
    print(f"  Samples evaluated : {len(gt_labels)}")
    print(f"  GT faithful       : {sum(gt_labels)} / {len(gt_labels)}")
    print(f"  GT unfaithful     : {len(gt_labels) - sum(gt_labels)} / {len(gt_labels)}")
    print(f"  Pred faithful     : {sum(pred_labels)} / {len(pred_labels)}")
    print(f"  Pred unfaithful   : {len(pred_labels) - sum(pred_labels)} / {len(pred_labels)}")
    print(f"  ──────────────────────────────────")
    print(f"  Cohen's kappa     : {metrics['cohens_kappa']}")
    print(f"  Accuracy          : {metrics['accuracy']}")
    print(f"  F1 (macro)        : {metrics['f1_macro']}")
    print(f"  F1 (faithful)     : {metrics['f1_faithful']}")
    print(f"  F1 (unfaithful)   : {metrics['f1_unfaithful']}")
    print(f"{'='*60}")

    # ── 6. Per-dataset & per-model breakdown ──
    by_dataset = defaultdict(lambda: {"gt": [], "pred": []})
    by_model = defaultdict(lambda: {"gt": [], "pred": []})
    for r in results:
        by_dataset[r["dataset"]]["gt"].append(r["gt_label"])
        by_dataset[r["dataset"]]["pred"].append(r["pred_label"])
        by_model[r["profiling_model"]]["gt"].append(r["gt_label"])
        by_model[r["profiling_model"]]["pred"].append(r["pred_label"])

    print("\n── Per-Dataset Breakdown ──")
    ds_metrics = {}
    for ds in sorted(by_dataset):
        m = compute_metrics(by_dataset[ds]["gt"], by_dataset[ds]["pred"])
        ds_metrics[ds] = m
        n = len(by_dataset[ds]["gt"])
        print(f"  {ds:15s}  n={n:4d}  κ={m['cohens_kappa']:.3f}  Acc={m['accuracy']:.3f}  F1={m['f1_macro']:.3f}")

    print("\n── Per-Model Breakdown ──")
    model_metrics = {}
    for mdl in sorted(by_model):
        m = compute_metrics(by_model[mdl]["gt"], by_model[mdl]["pred"])
        model_metrics[mdl] = m
        n = len(by_model[mdl]["gt"])
        print(f"  {mdl:25s}  n={n:4d}  κ={m['cohens_kappa']:.3f}  Acc={m['accuracy']:.3f}  F1={m['f1_macro']:.3f}")

    # ── 7. Save results ──
    os.makedirs(args.output_dir, exist_ok=True)
    output_file = os.path.join(args.output_dir, "spirit_ppl_eval_results.json")

    output = {
        "metadata": {
            "scoring_model": args.model_name,
            "judged_file": args.judged_file,
            "threshold": args.threshold,
            "max_length": args.max_length,
            "total_evaluated": len(gt_labels),
            "skipped_no_history": skipped_no_history,
        },
        "overall_metrics": metrics,
        "per_dataset_metrics": ds_metrics,
        "per_model_metrics": model_metrics,
        "results": results,
    }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\nSaved results to: {output_file}")
    print("Done.")


if __name__ == "__main__":
    main()
