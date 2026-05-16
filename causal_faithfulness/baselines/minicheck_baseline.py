#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MiniCheck Baseline for Profile Faithfulness Detection

Uses MiniCheck (Tang et al., EMNLP 2024) – a sentence-level fact-checking model –
to verify whether a generated user profile is grounded in the interaction history.

For each profile, we split it into sentences and check each sentence against the
interaction history. The profile-level score is the average sentence probability.
  score >= threshold → faithful (1), else → unfaithful (0)

Reads merged_all_judged.json and evaluates with:
  (1) Cohen's kappa  – agreement beyond chance
  (2) Accuracy       – overall classification correctness
  (3) F1             – balancing precision and recall under class imbalance

Only per-dataset aggregate results are reported.

Available models:
  - roberta-large, deberta-v3-large, flan-t5-large (< 1B)
  - Bespoke-MiniCheck-7B (SOTA, 7B)

Usage:
  python minicheck_baseline.py \
      --judged_file ../data_curation/merged_all_judged.json \
      --model_name flan-t5-large \
      --threshold 0.5

  # For best performance (requires pip install "minicheck[llm]"):
  python minicheck_baseline.py \
      --model_name Bespoke-MiniCheck-7B \
      --threshold 0.5
"""

import json
import os
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
from sklearn.metrics import cohen_kappa_score, accuracy_score, f1_score, classification_report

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


# ──────────────────── Sentence splitting ────────────────────
def split_into_sentences(text: str) -> list:
    """Split profile text into sentences for sentence-level fact-checking."""
    import re
    sents = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sents if s.strip()]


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
        description="MiniCheck Baseline – sentence-level fact-checking for profile faithfulness"
    )
    parser.add_argument("--judged_file", type=str,
                        default=str(PROJECT_ROOT / "user_profiles" / "merged_all_judged.json"))
    parser.add_argument("--output_dir", type=str, default=str(SCRIPT_DIR))
    parser.add_argument("--model_name", type=str, default="flan-t5-large",
                        choices=["roberta-large", "deberta-v3-large", "flan-t5-large",
                                 "Bespoke-MiniCheck-7B"],
                        help="MiniCheck model name")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Profile-level score threshold: >= threshold → faithful")
    parser.add_argument("--aggregation", type=str, default="mean",
                        choices=["mean", "min"],
                        help="How to aggregate sentence-level scores to profile-level: "
                             "'mean' = avg probability, 'min' = min probability")
    parser.add_argument("--cache_dir", type=str, default="./ckpts",
                        help="Cache directory for model checkpoints")
    parser.add_argument("--max_context_len", type=int, default=4096,
                        help="Max character length for interaction history")
    parser.add_argument("--enable_prefix_caching", action="store_true",
                        help="Enable prefix caching (for Bespoke-MiniCheck-7B)")
    args = parser.parse_args()

    # ── 1. Load judged records ──
    print(f"Loading judged records from: {args.judged_file}")
    records = load_judged_records(args.judged_file)

    # ── 2. Load interaction histories ──
    datasets_needed = set(r["dataset"] for r in records)
    all_histories = load_all_histories(datasets_needed)

    # ── 3. Prepare data grouped by dataset ──
    ds_data = defaultdict(lambda: {"docs": [], "claims": [], "sent_counts": [], "gt": []})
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
        if len(history_str) > args.max_context_len:
            history_str = history_str[:args.max_context_len]

        # Split profile into sentences for sentence-level checking
        sents = split_into_sentences(profile)
        if not sents:
            sents = [profile]

        # Expand: one (doc, claim) pair per sentence
        for sent in sents:
            ds_data[dataset]["docs"].append(history_str)
            ds_data[dataset]["claims"].append(sent)

        ds_data[dataset]["sent_counts"].append(len(sents))
        ds_data[dataset]["gt"].append(rec["gt_label"])

    if skipped_no_history:
        print(f"[WARN] Skipped {skipped_no_history} samples (no matching history)")

    # ── 4. Load MiniCheck model ──
    from minicheck.minicheck import MiniCheck

    print(f"\nLoading MiniCheck (model={args.model_name})")
    scorer = MiniCheck(
        model_name=args.model_name,
        cache_dir=args.cache_dir,
        enable_prefix_caching=args.enable_prefix_caching,
    )

    # ── 5. Score & evaluate per dataset ──
    all_gt, all_pred, all_profile_scores = [], [], []
    ds_metrics = {}

    for ds in sorted(ds_data):
        docs = ds_data[ds]["docs"]
        claims = ds_data[ds]["claims"]
        sent_counts = ds_data[ds]["sent_counts"]
        gt = ds_data[ds]["gt"]
        n = len(gt)
        total_sents = len(docs)

        print(f"\nScoring {ds} ({n} profiles, {total_sents} sentences) ...")

        # Score all sentences at once
        pred_labels_sent, raw_probs, _, _ = scorer.score(docs=docs, claims=claims)

        # Aggregate sentence scores back to profile level
        profile_scores = []
        idx = 0
        for count in sent_counts:
            sent_probs = raw_probs[idx:idx + count]
            if args.aggregation == "mean":
                profile_score = float(np.mean(sent_probs))
            else:  # min
                profile_score = float(np.min(sent_probs))
            profile_scores.append(profile_score)
            idx += count

        preds = [1 if s >= args.threshold else 0 for s in profile_scores]

        m = compute_metrics(gt, preds)
        ds_metrics[ds] = {
            **m,
            "n_samples": n,
            "n_sentences": total_sents,
            "avg_sents_per_profile": round(total_sents / n, 1),
            "mean_score": round(float(np.mean(profile_scores)), 4),
            "std_score": round(float(np.std(profile_scores)), 4),
        }

        all_gt.extend(gt)
        all_pred.extend(preds)
        all_profile_scores.extend(profile_scores)

        print(f"  {ds:20s}  n={n:4d}  "
              f"κ={m['cohens_kappa']:.3f}  Acc={m['accuracy']:.3f}  F1={m['f1_macro']:.3f}  "
              f"AvgScore={np.mean(profile_scores):.3f}±{np.std(profile_scores):.3f}")

    # ── 6. Overall metrics ──
    if not all_gt:
        print("No valid samples to evaluate!")
        return

    overall = compute_metrics(all_gt, all_pred)

    print(f"\n{'='*60}")
    print(f"  MiniCheck Baseline Results")
    print(f"  model={args.model_name}  threshold={args.threshold}  agg={args.aggregation}")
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
    print(f"  Avg Score         : {np.mean(all_profile_scores):.4f} ± {np.std(all_profile_scores):.4f}")
    print(f"{'='*60}")

    print("\n── Per-Dataset Results ──")
    for ds in sorted(ds_metrics):
        m = ds_metrics[ds]
        print(f"  {ds:20s}  n={m['n_samples']:4d} ({m['n_sentences']} sents)  "
              f"κ={m['cohens_kappa']:.3f}  Acc={m['accuracy']:.3f}  F1={m['f1_macro']:.3f}  "
              f"AvgScore={m['mean_score']:.3f}±{m['std_score']:.3f}")

    # ── 7. Save results ──
    os.makedirs(args.output_dir, exist_ok=True)
    output_file = os.path.join(args.output_dir, "minicheck_eval_results.json")

    output = {
        "metadata": {
            "model_name": args.model_name,
            "threshold": args.threshold,
            "aggregation": args.aggregation,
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
