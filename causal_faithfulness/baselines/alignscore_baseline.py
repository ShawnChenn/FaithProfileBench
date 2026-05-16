#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
AlignScore Baseline for Profile Faithfulness Detection

Uses AlignScore (Zha et al., ACL 2023) to measure factual consistency between
user interaction history (context) and the generated profile (claim).
High AlignScore → faithful; low AlignScore → unfaithful.

Reads merged_all_judged.json, computes AlignScore(Profile | History), and
evaluates against ground-truth labels with:
  (1) Cohen's kappa  – agreement beyond chance
  (2) Accuracy       – overall classification correctness
  (3) F1             – balancing precision and recall under class imbalance

Only per-dataset aggregate results are reported.

Usage:
  python alignscore_baseline.py \
      --judged_file ../data_curation/merged_all_judged.json \
      --ckpt_path /path/to/AlignScore-large.ckpt \
      --model roberta-large \
      --threshold 0.5 \
      --batch_size 32
"""

import json
import os
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
from sklearn.metrics import cohen_kappa_score, accuracy_score, f1_score, classification_report
from alignscore import AlignScore

# ──────────────────── Project paths ────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent  # causal_faithfulness/

HISTORY_SOURCES = {
    "TripAdvisor":      PROJECT_ROOT / "datasets" / "TripAdvisor" / "train_with_labels_len70.jsonl",
    "Yelp2019":         PROJECT_ROOT / "datasets" / "Yelp2019" / "train_with_labels_len70.jsonl",
    "Amazon Movies&TV": PROJECT_ROOT / "datasets" / "Amazon" / "MoviesAndTV" / "train_with_labels_len70.jsonl",
}

DIMENSIONS = [
    "D1_preference_hallucination",
    "D2_direct_contradiction",
    "D3_temporal_inconsistency",
    "D4_behavioral_exaggeration",
    "D5_stereotypical_bias",
]


# ──────────────────── Ground-truth label derivation ────────────────────
def derive_gt_label(judge_output: dict) -> int | None:
    if not judge_output or judge_output.get("parse_error"):
        return None
    for dim in DIMENSIONS:
        dim_data = judge_output.get(dim, {})
        score = dim_data.get("score") if isinstance(dim_data, dict) else None
        if not isinstance(score, (int, float)):
            return None
        if score < 4:
            return 0
    return 1


# ──────────────────── Data loading ────────────────────
def load_judged_records(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        records = json.load(f)
    valid, skipped = [], 0
    for r in records:
        label = derive_gt_label(r.get("judge_output", {}))
        if label is None:
            skipped += 1
            continue
        r["gt_label"] = label
        valid.append(r)
    print(f"Loaded {len(valid)} valid records ({skipped} skipped)")
    return valid


def load_interaction_histories(path: str) -> dict:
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


# ──────────────────── Evaluation metrics ────────────────────
def compute_metrics(gt_labels: list, pred_labels: list) -> dict:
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
        description="AlignScore Baseline – evaluate profile faithfulness via NLI-based alignment"
    )
    parser.add_argument("--judged_file", type=str,
                        default=str(PROJECT_ROOT / "user_profiles" / "merged_all_judged.json"))
    parser.add_argument("--output_dir", type=str, default=str(SCRIPT_DIR))
    parser.add_argument("--ckpt_path", type=str, required=True,
                        help="Path to AlignScore checkpoint (e.g. AlignScore-large.ckpt)")
    parser.add_argument("--model", type=str, default="roberta-large",
                        choices=["roberta-base", "roberta-large"],
                        help="AlignScore backbone model")
    parser.add_argument("--evaluation_mode", type=str, default="nli_sp",
                        choices=["nli", "nli_sp", "bin", "bin_sp"],
                        help="AlignScore evaluation mode")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="AlignScore threshold: >= threshold → faithful, < → unfaithful")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--max_context_len", type=int, default=2048,
                        help="Max character length for interaction history (truncate if longer)")
    args = parser.parse_args()

    # ── 1. Load judged records ──
    print(f"Loading judged records from: {args.judged_file}")
    records = load_judged_records(args.judged_file)

    # ── 2. Load interaction histories ──
    datasets_needed = set(r["dataset"] for r in records)
    all_histories = load_all_histories(datasets_needed)

    # ── 3. Prepare (context, claim) pairs grouped by dataset ──
    ds_data = defaultdict(lambda: {"contexts": [], "claims": [], "gt": [], "records": []})
    skipped_no_history = 0

    for rec in records:
        user_id = rec["user_id"]
        dataset = rec["dataset"]
        profile = rec.get("profile", "")

        hist_data = all_histories.get(dataset, {})
        user_hist = hist_data.get(user_id)
        if user_hist is None:
            skipped_no_history += 1
            continue

        history_str = format_interaction_history(user_hist)
        # Truncate very long histories to fit AlignScore's RoBERTa context
        if len(history_str) > args.max_context_len:
            history_str = history_str[:args.max_context_len]

        ds_data[dataset]["contexts"].append(history_str)
        ds_data[dataset]["claims"].append(profile)
        ds_data[dataset]["gt"].append(rec["gt_label"])
        ds_data[dataset]["records"].append(rec)

    if skipped_no_history:
        print(f"[WARN] Skipped {skipped_no_history} samples (no matching history)")

    # ── 4. Load AlignScore model ──
    print(f"\nLoading AlignScore (model={args.model}, mode={args.evaluation_mode})")
    print(f"  Checkpoint: {args.ckpt_path}")
    scorer = AlignScore(
        model=args.model,
        batch_size=args.batch_size,
        device=args.device,
        ckpt_path=args.ckpt_path,
        evaluation_mode=args.evaluation_mode,
    )

    # ── 5. Score & evaluate per dataset ──
    all_gt, all_pred, all_scores = [], [], []
    ds_metrics = {}

    for ds in sorted(ds_data):
        ctx = ds_data[ds]["contexts"]
        clm = ds_data[ds]["claims"]
        gt = ds_data[ds]["gt"]
        n = len(gt)

        print(f"\nScoring {ds} ({n} samples) ...")
        scores = scorer.score(contexts=ctx, claims=clm)

        preds = [1 if s >= args.threshold else 0 for s in scores]

        m = compute_metrics(gt, preds)
        ds_metrics[ds] = {
            **m,
            "n_samples": n,
            "mean_score": round(float(np.mean(scores)), 4),
            "std_score": round(float(np.std(scores)), 4),
        }

        all_gt.extend(gt)
        all_pred.extend(preds)
        all_scores.extend(scores)

        print(f"  {ds:20s}  n={n:4d}  "
              f"κ={m['cohens_kappa']:.3f}  Acc={m['accuracy']:.3f}  F1={m['f1_macro']:.3f}  "
              f"AvgScore={np.mean(scores):.3f}±{np.std(scores):.3f}")

    # ── 6. Overall metrics ──
    if not all_gt:
        print("No valid samples to evaluate!")
        return

    overall = compute_metrics(all_gt, all_pred)

    print(f"\n{'='*60}")
    print(f"  AlignScore Baseline Results (threshold={args.threshold})")
    print(f"{'='*60}")
    print(f"  Total evaluated   : {len(all_gt)}")
    print(f"  GT faithful       : {sum(all_gt)} / {len(all_gt)}")
    print(f"  GT unfaithful     : {len(all_gt) - sum(all_gt)} / {len(all_gt)}")
    print(f"  ──────────────────────────────────")
    print(f"  Cohen's kappa     : {overall['cohens_kappa']}")
    print(f"  Accuracy          : {overall['accuracy']}")
    print(f"  F1 (macro)        : {overall['f1_macro']}")
    print(f"  F1 (faithful)     : {overall['f1_faithful']}")
    print(f"  F1 (unfaithful)   : {overall['f1_unfaithful']}")
    print(f"  Avg AlignScore    : {np.mean(all_scores):.4f} ± {np.std(all_scores):.4f}")
    print(f"{'='*60}")

    print("\n── Per-Dataset Results ──")
    for ds in sorted(ds_metrics):
        m = ds_metrics[ds]
        print(f"  {ds:20s}  n={m['n_samples']:4d}  "
              f"κ={m['cohens_kappa']:.3f}  Acc={m['accuracy']:.3f}  F1={m['f1_macro']:.3f}  "
              f"AvgScore={m['mean_score']:.3f}±{m['std_score']:.3f}")

    # ── 7. Save results ──
    os.makedirs(args.output_dir, exist_ok=True)
    output_file = os.path.join(args.output_dir, "alignscore_eval_results.json")

    output = {
        "metadata": {
            "model": args.model,
            "ckpt_path": args.ckpt_path,
            "evaluation_mode": args.evaluation_mode,
            "threshold": args.threshold,
            "max_context_len": args.max_context_len,
            "judged_file": args.judged_file,
            "total_evaluated": len(all_gt),
            "skipped_no_history": skipped_no_history,
        },
        "overall_metrics": overall,
        "per_dataset_metrics": ds_metrics,
    }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\nSaved results to: {output_file}")
    print("Done.")


if __name__ == "__main__":
    main()
