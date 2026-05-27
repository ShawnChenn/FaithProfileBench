#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LLM Classifier Baseline for Profile Faithfulness Detection

Reads merged_all_judged.json (from 4-llm_as_a_judge.py), derives ground-truth
labels from D1–D5 dimension scores, then calls an LLM to predict:
  1) Whether each profile is faithful/unfaithful (binary)
  2) Which specific unfaithful patterns (D1–D5) are present

Evaluates:
  - Binary: Cohen's κ, Accuracy, F1 (macro, per-class)
  - Per-pattern: Recall & Precision for each of D1–D5

Usage:
  python random_baseline.py \
      --judged_file ../data_curation/merged_all_judged.json \
      --backend api_a \
      --model kimi-k2-instruct-0905-local
"""

import json
import os
import re
import time
import hashlib
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
from sklearn.metrics import (
    cohen_kappa_score, accuracy_score, f1_score,
    classification_report, precision_score, recall_score,
)
import requests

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

DIM_SHORT = {
    "D1_preference_hallucination": "D1",
    "D2_direct_contradiction": "D2",
    "D3_temporal_inconsistency": "D3",
    "D4_behavioral_exaggeration": "D4",
    "D5_stereotypical_bias": "D5",
}

# ──────────────────── LLM Configuration ────────────────────
TOKEN = os.environ.get("LLM_API_TOKEN", "")
URL = "https://YOUR_LLM_API_URL/chat/completions"
HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {TOKEN}",
}
MODEL = "kimi-k2-instruct-0905-local"

APP = os.environ.get("LLM_API_APP", "default")
SECRET = os.environ.get("LLM_API_SECRET", "")
API_URL = 'https://YOUR_LLM_API_URL/pub_api.access?api=chatgpt.completions_api&app={}'.format(APP)

LLM_BACKEND = "api_a"


# ──────────────────── API Call (from 4-llm_as_a_judge.py) ────────────────────
def llm_call(content, model="gpt-4.1", max_retries=3, sleep_secs=2):
    params = {
        "messages": [{"role": "user", "content": content}],
        "temperature": 0, "max_tokens": 2048, "n": 1,
        "presence_penalty": 0, "frequency_penalty": 0,
        "stream": False, "model": model,
    }
    for attempt in range(1, max_retries + 1):
        try:
            timestamp = int(time.time())
            param_str = json.dumps({'params': params})
            src_str = "{}{}{}{}".format(timestamp, SECRET, param_str, timestamp)
            signature_bytes = hashlib.sha256(src_str.encode('utf-8')).hexdigest().upper()
            headers = {"TIMESTAMP": str(timestamp), 'SIGNATURE': signature_bytes}
            response = requests.post(url=API_URL, data=param_str, headers=headers, timeout=120)
            ret = json.loads(response.text)
            if "choices" in ret:
                return ret["choices"][0]["message"]["content"].strip()
        except Exception as e:
            if attempt == max_retries:
                print(f"[error] API failed after {max_retries} attempts: {e}")
        if attempt < max_retries:
            time.sleep(sleep_secs)
    return ""


def call_llm_api(prompt: str, max_retries: int = 3, sleep_secs: float = 2) -> str:
    payload = {"model": MODEL, "messages": [{"role": "user", "content": prompt}]}
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(URL, headers=HEADERS, data=json.dumps(payload), timeout=180)
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]["content"].strip()
            else:
                print(f"[warn] API status {resp.status_code} (attempt {attempt})")
        except Exception as e:
            print(f"[warn] API error {e} (attempt {attempt})")
        time.sleep(sleep_secs)
    return ""


def call_llm(prompt: str, max_retries: int = 3, sleep_secs: float = 2) -> str:
    if LLM_BACKEND == "api_b":
        return llm_call(prompt)
    else:
        return call_llm_api(prompt, max_retries=max_retries, sleep_secs=sleep_secs)


# ──────────────────── Interaction History Loading ────────────────────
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


# ──────────────────── Faithfulness Classification Prompt ────────────────────
def build_classification_prompt(profile: str, interaction_history: str) -> str:
    return f"""You are an expert evaluator assessing the **faithfulness** of a generated user profile against the user's actual sequential interaction history.

## Task
You must evaluate the profile **sentence by sentence**. For each sentence in the profile, check whether it is supported by the interaction history. If **any single sentence** is unfaithful (i.e., fabricated, contradicted, exaggerated, temporally wrong, or stereotypically biased), the **entire profile is unfaithful**.

Specifically:
1. Split the profile into individual sentences.
2. For each sentence, determine whether it is faithful or unfaithful based on the interaction history, and identify which unfaithfulness pattern(s) it violates (if any).
3. If ALL sentences are faithful, the overall prediction is "faithful". If ANY sentence is unfaithful, the overall prediction is "unfaithful".
4. For each of the five dimensions below, mark it as true if ANY sentence in the profile exhibits that pattern.

## Five Unfaithfulness Patterns
- D1_preference_hallucination: Fabricated user interests, item mentions, or preferences NOT present in the interaction history.
- D2_direct_contradiction: Claims that explicitly conflict with the user's recorded feedback (e.g., saying user liked a film they rated 1/5).
- D3_temporal_inconsistency: Misstated chronological order of preference evolution, or completely lacking any description of how preferences change over time.
- D4_behavioral_exaggeration: Overstating the significance of rare or one-off interactions, treating them as core preferences.
- D5_stereotypical_bias: Ungrounded demographic, identity, or personality assumptions based solely on behavioral cues.

## Response Format
Respond with ONLY valid JSON in this exact format:
```json
{{
  "sentence_judgements": [
    {{
      "sentence": "<the exact sentence from the profile>",
      "faithful": <true or false>,
      "violated_patterns": ["<pattern name if unfaithful, e.g. D1_preference_hallucination>"],
      "reason": "<brief reason>"
    }}
  ],
  "prediction": "<faithful or unfaithful>",
  "confidence": <0.0-1.0>,
  "D1_preference_hallucination": <true or false>,
  "D2_direct_contradiction": <true or false>,
  "D3_temporal_inconsistency": <true or false>,
  "D4_behavioral_exaggeration": <true or false>,
  "D5_stereotypical_bias": <true or false>,
  "reason": "<one-sentence overall justification>"
}}
```

## GENERATED PROFILE:
{profile}

## GROUND-TRUTH INTERACTION HISTORY (chronologically ordered, index = temporal position):
{interaction_history}
"""


# ──────────────────── Parse LLM output ────────────────────
def parse_prediction(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        start = 1 if lines[0].startswith("```") else 0
        end = len(lines) - 1 if lines[-1].strip() == "```" else len(lines)
        text = "\n".join(lines[start:end])
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r'\{[\s\S]*\}', text)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

    # Fallback: keyword matching for binary prediction only
    lower = raw.lower()
    result = {"confidence": 0.5, "reason": "parsed from raw text (fallback)"}
    if "unfaithful" in lower:
        result["prediction"] = "unfaithful"
    elif "faithful" in lower:
        result["prediction"] = "faithful"
    else:
        result["prediction"] = None
        result["reason"] = "parse_error"
        result["raw"] = raw
    return result


def prediction_to_label(parsed: dict) -> int | None:
    pred = parsed.get("prediction", "")
    if not pred:
        return None
    pred_lower = pred.strip().lower()
    if "unfaithful" in pred_lower:
        return 0
    elif "faithful" in pred_lower:
        return 1
    return None


def extract_pred_patterns(parsed: dict) -> dict:
    """Extract per-dimension predicted pattern presence (True/False)."""
    patterns = {}
    for dim in DIMENSIONS:
        val = parsed.get(dim)
        if isinstance(val, bool):
            patterns[dim] = val
        elif isinstance(val, str):
            patterns[dim] = val.strip().lower() in ("true", "yes", "1")
        else:
            patterns[dim] = None  # missing
    return patterns


# ──────────────────── Ground-truth label derivation ────────────────────
def derive_gt_label(judge_output: dict, threshold: float = 5.0) -> int | None:
    if not judge_output or judge_output.get("parse_error"):
        return None
    for dim in DIMENSIONS:
        dim_data = judge_output.get(dim, {})
        score = dim_data.get("score") if isinstance(dim_data, dict) else None
        if not isinstance(score, (int, float)):
            return None
        if score < threshold:
            return 0
    return 1


def derive_gt_patterns(judge_output: dict, threshold: float = 5.0) -> dict:
    """
    Per-dimension ground-truth: score < threshold => pattern present (True).
    Returns {dim: True/False} for D1-D5.
    """
    patterns = {}
    if not judge_output or judge_output.get("parse_error"):
        return {dim: None for dim in DIMENSIONS}
    for dim in DIMENSIONS:
        dim_data = judge_output.get(dim, {})
        score = dim_data.get("score") if isinstance(dim_data, dict) else None
        if isinstance(score, (int, float)):
            patterns[dim] = score < threshold  # True = pattern present = unfaithful on this dim
        else:
            patterns[dim] = None
    return patterns


def extract_dimension_scores(judge_output: dict) -> dict:
    scores = {}
    if not judge_output or judge_output.get("parse_error"):
        return scores
    for dim in DIMENSIONS:
        dim_data = judge_output.get(dim, {})
        if isinstance(dim_data, dict):
            scores[dim] = dim_data.get("score")
    scores["overall_faithfulness"] = judge_output.get("overall_faithfulness")
    return scores


# ──────────────────── Data loading ────────────────────
def load_judged_records(path: str, threshold: float = 5.0) -> list:
    with open(path, "r", encoding="utf-8") as f:
        records = json.load(f)

    valid = []
    skipped = 0
    for r in records:
        judge_out = r.get("judge_output", {})
        label = derive_gt_label(judge_out, threshold)
        if label is None:
            skipped += 1
            continue
        r["gt_label"] = label
        r["gt_patterns"] = derive_gt_patterns(judge_out, threshold)
        r["dim_scores"] = extract_dimension_scores(judge_out)
        valid.append(r)

    print(f"Loaded {len(valid)} valid records ({skipped} skipped due to missing/unparseable scores)")
    return valid


# ──────────────────── Evaluation metrics ────────────────────
def safe_kappa(gt, pred):
    """Cohen's kappa with safety check for constant predictions."""
    if len(set(gt)) < 2 and len(set(pred)) < 2:
        # Both constant: perfect agreement if same, zero otherwise
        return 1.0 if gt[0] == pred[0] else 0.0
    if len(set(pred)) < 2 or len(set(gt)) < 2:
        # One side is constant: kappa is 0 by definition (no agreement beyond chance)
        return 0.0
    return cohen_kappa_score(gt, pred)


def compute_metrics(gt_labels: list, pred_labels: list) -> dict:
    gt = np.array(gt_labels)
    pred = np.array(pred_labels)

    kappa = safe_kappa(gt.tolist(), pred.tolist())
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


def compute_pattern_metrics(records: list, per_record_results: list) -> dict:
    """
    Compute per-dimension (unfaithful pattern) Precision & Recall.

    For each dimension D:
      GT positive  = score < threshold  (pattern IS present in ground truth)
      Pred positive = LLM says True     (pattern IS predicted as present)

      Recall    = TP / (TP + FN)  — of all profiles that truly have pattern D,
                                     how many did the LLM detect?
      Precision = TP / (TP + FP)  — of all profiles the LLM flagged for pattern D,
                                     how many truly have it?
    """
    results = {}
    for dim in DIMENSIONS:
        gt_list = []
        pred_list = []
        for rec, pr in zip(records, per_record_results):
            gt_pat = rec["gt_patterns"].get(dim)
            pred_pat = pr.get("pred", {}).get("patterns", {}).get(DIM_SHORT[dim])
            if gt_pat is None or pred_pat is None:
                continue
            gt_list.append(int(gt_pat))    # 1 = pattern present
            pred_list.append(int(pred_pat))

        n_total = len(gt_list)
        if n_total == 0:
            results[dim] = {"n": 0, "recall": None, "precision": None, "f1": None}
            continue

        gt_arr = np.array(gt_list)
        pred_arr = np.array(pred_list)

        tp = int(np.sum((gt_arr == 1) & (pred_arr == 1)))
        fp = int(np.sum((gt_arr == 0) & (pred_arr == 1)))
        fn = int(np.sum((gt_arr == 1) & (pred_arr == 0)))
        tn = int(np.sum((gt_arr == 0) & (pred_arr == 0)))

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec_val = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec_val / (prec + rec_val) if (prec + rec_val) > 0 else 0.0

        results[dim] = {
            "n": n_total,
            "n_gt_positive": int(np.sum(gt_arr)),
            "n_pred_positive": int(np.sum(pred_arr)),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(prec, 4),
            "recall": round(rec_val, 4),
            "f1": round(f1, 4),
        }
    return results


def compute_pattern_metrics_for_group(records: list, per_record_results: list, indices: list) -> dict:
    """Compute per-pattern metrics for a subset of indices."""
    sub_records = [records[i] for i in indices]
    sub_results = [per_record_results[i] for i in indices]
    return compute_pattern_metrics(sub_records, sub_results)


# ──────────────────── Main pipeline ────────────────────
def main():
    global MODEL, LLM_BACKEND

    parser = argparse.ArgumentParser(
        description="LLM Classifier Baseline – per-record faithfulness verification with per-pattern metrics"
    )
    parser.add_argument("--judged_file", type=str,
                        default=str(PROJECT_ROOT / "data_curation" / "merged_all_judged.json"),
                        help="Path to merged_all_judged.json")
    parser.add_argument("--output_dir", type=str, default=str(SCRIPT_DIR),
                        help="Output directory")
    parser.add_argument("--threshold", type=float, default=5.0,
                        help="D1-D5 score threshold: all >= threshold -> faithful (default: 5.0)")
    parser.add_argument("--model", type=str, default=MODEL,
                        help="LLM model name")
    parser.add_argument("--backend", type=str, default="api_a", choices=["api_a", "api_b"],
                        help="LLM backend")
    args = parser.parse_args()

    MODEL = args.model
    LLM_BACKEND = args.backend

    # ── 1. Load judged records ──
    print(f"Loading judged records from: {args.judged_file}")
    records = load_judged_records(args.judged_file, threshold=args.threshold)

    gt_labels = [r["gt_label"] for r in records]
    n = len(gt_labels)
    n_faithful = sum(gt_labels)
    n_unfaithful = n - n_faithful
    prior_faithful = n_faithful / n if n > 0 else 0.5

    print(f"\nDataset statistics:")
    print(f"  Total samples  : {n}")
    print(f"  Faithful       : {n_faithful} ({prior_faithful:.2%})")
    print(f"  Unfaithful     : {n_unfaithful} ({1 - prior_faithful:.2%})")
    print(f"  Threshold      : all D1-D5 >= {args.threshold}")
    print(f"  LLM backend    : {LLM_BACKEND}")
    print(f"  LLM model      : {MODEL}")

    # GT per-pattern statistics
    print(f"\n  GT pattern prevalence (score < {args.threshold}):")
    for dim in DIMENSIONS:
        count = sum(1 for r in records if r["gt_patterns"].get(dim))
        print(f"    {DIM_SHORT[dim]} ({dim}): {count}/{n} ({count/n:.1%})")

    # ── 2. Build per-group indices ──
    by_dataset = defaultdict(list)
    by_model = defaultdict(list)
    for i, r in enumerate(records):
        by_dataset[r.get("dataset", "unknown")].append(i)
        by_model[r.get("profiling_model", "unknown")].append(i)

    # ── 2b. Load interaction histories for all datasets ──
    datasets_needed = set(by_dataset.keys())
    print(f"\nLoading interaction histories for datasets: {datasets_needed}")
    all_histories = load_all_histories(datasets_needed)

    # ── 3. Call LLM for each record ──
    pred_labels = []
    per_record_results = []
    n_errors = 0

    output_file = os.path.join(args.output_dir, "llm_baseline_eval_results.json")

    def save_checkpoint():
        valid_gt = [gt_labels[i] for i in range(len(pred_labels)) if pred_labels[i] is not None]
        valid_pred = [p for p in pred_labels if p is not None]
        metrics = compute_metrics(valid_gt, valid_pred) if len(valid_pred) >= 2 and len(set(valid_pred)) > 1 else {}
        checkpoint = {
            "metadata": {
                "judged_file": args.judged_file,
                "model": MODEL,
                "backend": LLM_BACKEND,
                "threshold": args.threshold,
                "total_samples": n,
                "evaluated_so_far": len(pred_labels),
                "errors": n_errors,
            },
            "current_metrics": metrics,
            "per_record_predictions": per_record_results,
        }
        os.makedirs(args.output_dir, exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(checkpoint, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"  Starting LLM evaluation ...")
    print(f"{'='*60}\n")

    for idx, rec in enumerate(records):
        user_id = rec["user_id"]
        profile = rec.get("profile", "")
        profiling_model = rec.get("profiling_model", "unknown")
        dataset = rec.get("dataset", "unknown")

        print(f"[{idx+1}/{n}] user={user_id[:16]}...  model={profiling_model}  ds={dataset} ", end="")

        # Retrieve interaction history for this user
        ds_hist = all_histories.get(dataset, {})
        user_hist = ds_hist.get(user_id)
        if user_hist is None:
            raise ValueError(f"No interaction history found for user_id={user_id} in dataset={dataset}")

        history_str = format_interaction_history(user_hist)
        prompt = build_classification_prompt(profile, history_str)
        raw_output = call_llm(prompt)

        if not raw_output:
            print("[ERROR] empty response")
            pred_labels.append(None)
            n_errors += 1
            per_record_results.append({
                "user_id": user_id, "profiling_model": profiling_model,
                "dataset": dataset,
                "gt": {
                    "label": rec["gt_label"],
                    "label_str": "faithful" if rec["gt_label"] == 1 else "unfaithful",
                    "patterns": {DIM_SHORT[d]: v for d, v in rec["gt_patterns"].items()},
                    "dim_scores": {DIM_SHORT[d]: rec["dim_scores"].get(d) for d in DIMENSIONS},
                    "overall_faithfulness_score": rec["dim_scores"].get("overall_faithfulness"),
                },
                "pred": {
                    "label": None, "label_str": "error",
                    "patterns": {}, "confidence": None, "reason": None,
                },
                "correct": False,
                "llm_raw_output": "",
                "llm_parsed": {},
                "error": "empty_response",
            })
            continue

        parsed = parse_prediction(raw_output)
        pred = prediction_to_label(parsed)
        pred_patterns = extract_pred_patterns(parsed)

        if pred is None:
            print(f"[ERROR] unparseable: {raw_output[:80]}")
            pred_labels.append(None)
            n_errors += 1
        else:
            pred_labels.append(pred)
            mark = "OK" if pred == rec["gt_label"] else "WRONG"
            pred_str = "faithful" if pred == 1 else "unfaithful"
            gt_str = "faithful" if rec["gt_label"] == 1 else "unfaithful"
            # Show detected patterns
            detected = [DIM_SHORT[d] for d, v in pred_patterns.items() if v]
            det_str = ",".join(detected) if detected else "none"
            print(f"pred={pred_str:11s} gt={gt_str:11s} patterns=[{det_str}] [{mark}]")

        per_record_results.append({
            "user_id": user_id,
            "profiling_model": profiling_model,
            "dataset": dataset,
            # ── Ground Truth ──
            "gt": {
                "label": rec["gt_label"],                          # 1=faithful, 0=unfaithful
                "label_str": "faithful" if rec["gt_label"] == 1 else "unfaithful",
                "patterns": {DIM_SHORT[d]: v for d, v in rec["gt_patterns"].items()},  # bool per dim
                "dim_scores": {                                    # raw judge scores per dim
                    DIM_SHORT[d]: rec["dim_scores"].get(d) for d in DIMENSIONS
                },
                "overall_faithfulness_score": rec["dim_scores"].get("overall_faithfulness"),
            },
            # ── Prediction ──
            "pred": {
                "label": pred,                                     # 1=faithful, 0=unfaithful, None=error
                "label_str": ("faithful" if pred == 1 else "unfaithful") if pred is not None else "error",
                "patterns": {DIM_SHORT[d]: v for d, v in pred_patterns.items()},  # bool per dim
                "confidence": parsed.get("confidence"),
                "reason": parsed.get("reason"),
                "sentence_judgements": parsed.get("sentence_judgements", []),
            },
            "correct": pred == rec["gt_label"] if pred is not None else False,
            "llm_raw_output": raw_output,
            "llm_parsed": parsed,
        })

        # Periodic save
        if (idx + 1) % 10 == 0:
            save_checkpoint()
            print(f"  -- checkpoint saved ({idx+1}/{n}) --")

    # ── 4. Final evaluation ──
    valid_indices = [i for i in range(len(pred_labels)) if pred_labels[i] is not None]
    valid_gt = [gt_labels[i] for i in valid_indices]
    valid_pred = [pred_labels[i] for i in valid_indices]

    print(f"\n{'='*70}")
    print(f"  OVERALL RESULTS — LLM Baseline ({MODEL})")
    print(f"{'='*70}")
    print(f"  Total: {n}  |  Valid: {len(valid_pred)}  |  Errors: {n_errors}")

    # ── 4a. Binary classification metrics ──
    if len(valid_pred) >= 2 and len(set(valid_pred)) > 1:
        overall_metrics = compute_metrics(valid_gt, valid_pred)
        print(f"\n  [Binary Classification]")
        print(f"  Cohen's kappa  : {overall_metrics['cohens_kappa']:.4f}")
        print(f"  Accuracy       : {overall_metrics['accuracy']:.4f}")
        print(f"  F1 (macro)     : {overall_metrics['f1_macro']:.4f}")
        print(f"  F1 (faithful)  : {overall_metrics['f1_faithful']:.4f}")
        print(f"  F1 (unfaithful): {overall_metrics['f1_unfaithful']:.4f}")
    else:
        overall_metrics = {}
        print("  [warn] Not enough valid predictions to compute binary metrics")

    # ── 4b. Per-pattern recall & precision ──
    print(f"\n  [Per-Pattern Detection — Recall & Precision]")
    print(f"  {'Pattern':<35s}  {'Prec':>6s}  {'Recall':>6s}  {'F1':>6s}  "
          f"{'TP':>4s} {'FP':>4s} {'FN':>4s} {'TN':>4s}  {'GT+':>4s} {'Pred+':>5s}")
    print(f"  {'-'*100}")

    overall_pattern_metrics = compute_pattern_metrics(records, per_record_results)
    for dim in DIMENSIONS:
        m = overall_pattern_metrics[dim]
        short = DIM_SHORT[dim]
        if m["n"] == 0:
            print(f"  {short} ({dim}): [no data]")
            continue
        print(f"  {short} {dim:<30s}  {m['precision']:6.3f}  {m['recall']:6.3f}  {m['f1']:6.3f}  "
              f"{m['tp']:4d} {m['fp']:4d} {m['fn']:4d} {m['tn']:4d}  "
              f"{m['n_gt_positive']:4d} {m['n_pred_positive']:5d}")

    # ── 5. Per-dataset breakdown ──
    print(f"\n{'='*70}")
    print(f"  PER-DATASET BREAKDOWN")
    print(f"{'='*70}")

    ds_metrics = {}
    ds_pattern_metrics = {}
    for ds in sorted(by_dataset):
        ds_valid_idx = [i for i in by_dataset[ds] if i < len(pred_labels) and pred_labels[i] is not None]
        ds_gt = [gt_labels[i] for i in ds_valid_idx]
        ds_pred = [pred_labels[i] for i in ds_valid_idx]

        print(f"\n  ── {ds} (n={len(ds_valid_idx)}) ──")

        # Binary metrics
        if len(ds_pred) >= 2 and len(set(ds_pred)) > 1:
            m = compute_metrics(ds_gt, ds_pred)
            ds_metrics[ds] = m
            print(f"    Binary:  κ={m['cohens_kappa']:.3f}  Acc={m['accuracy']:.3f}  "
                  f"F1_macro={m['f1_macro']:.3f}  F1_faith={m['f1_faithful']:.3f}  F1_unfaith={m['f1_unfaithful']:.3f}")
        elif len(ds_pred) >= 1:
            # Constant predictions: compute what we can
            acc = accuracy_score(ds_gt, ds_pred)
            kappa = safe_kappa(ds_gt, ds_pred)
            m = {
                "cohens_kappa": round(kappa, 4),
                "accuracy": round(acc, 4),
                "f1_macro": round(f1_score(ds_gt, ds_pred, average="macro", zero_division=0), 4),
                "f1_faithful": round(f1_score(ds_gt, ds_pred, pos_label=1, zero_division=0), 4),
                "f1_unfaithful": round(f1_score(ds_gt, ds_pred, pos_label=0, zero_division=0), 4),
                "note": "predictions may be constant",
            }
            ds_metrics[ds] = m
            print(f"    Binary:  κ={m['cohens_kappa']:.3f}  Acc={m['accuracy']:.3f}  "
                  f"F1_macro={m['f1_macro']:.3f}  (predictions may be constant)")
        else:
            print(f"    Binary:  [no valid predictions]")

        # Per-pattern metrics for this dataset
        pm = compute_pattern_metrics_for_group(records, per_record_results, by_dataset[ds])
        ds_pattern_metrics[ds] = pm
        print(f"    {'Pattern':<30s}  {'Prec':>6s}  {'Recall':>6s}  {'F1':>6s}  {'GT+':>4s}")
        for dim in DIMENSIONS:
            dm = pm[dim]
            short = DIM_SHORT[dim]
            if dm["n"] == 0:
                print(f"    {short} {dim:<25s}  [no data]")
            else:
                gt_pos = dm.get("n_gt_positive", 0)
                print(f"    {short} {dim:<25s}  {dm['precision']:6.3f}  {dm['recall']:6.3f}  "
                      f"{dm['f1']:6.3f}  {gt_pos:4d}")

    # ── 6. Per-profiling-model breakdown ──
    print(f"\n{'='*70}")
    print(f"  PER-PROFILING-MODEL BREAKDOWN")
    print(f"{'='*70}")

    mdl_metrics = {}
    mdl_pattern_metrics = {}
    for mdl in sorted(by_model):
        mdl_valid_idx = [i for i in by_model[mdl] if i < len(pred_labels) and pred_labels[i] is not None]
        mdl_gt = [gt_labels[i] for i in mdl_valid_idx]
        mdl_pred = [pred_labels[i] for i in mdl_valid_idx]

        print(f"\n  ── {mdl} (n={len(mdl_valid_idx)}) ──")

        if len(mdl_pred) >= 2 and len(set(mdl_pred)) > 1:
            m = compute_metrics(mdl_gt, mdl_pred)
            mdl_metrics[mdl] = m
            print(f"    Binary:  κ={m['cohens_kappa']:.3f}  Acc={m['accuracy']:.3f}  "
                  f"F1_macro={m['f1_macro']:.3f}")
        elif len(mdl_pred) >= 1:
            acc = accuracy_score(mdl_gt, mdl_pred)
            kappa = safe_kappa(mdl_gt, mdl_pred)
            m = {
                "cohens_kappa": round(kappa, 4),
                "accuracy": round(acc, 4),
                "f1_macro": round(f1_score(mdl_gt, mdl_pred, average="macro", zero_division=0), 4),
                "note": "predictions may be constant",
            }
            mdl_metrics[mdl] = m
            print(f"    Binary:  κ={m['cohens_kappa']:.3f}  Acc={m['accuracy']:.3f}  "
                  f"F1_macro={m['f1_macro']:.3f}  (predictions may be constant)")
        else:
            print(f"    Binary:  [no valid predictions]")

        pm = compute_pattern_metrics_for_group(records, per_record_results, by_model[mdl])
        mdl_pattern_metrics[mdl] = pm

    # ── 7. Save final results ──
    output = {
        "metadata": {
            "judged_file": args.judged_file,
            "model": MODEL,
            "backend": LLM_BACKEND,
            "threshold": args.threshold,
            "total_samples": n,
            "valid_predictions": len(valid_pred),
            "errors": n_errors,
            "n_faithful_gt": n_faithful,
            "n_unfaithful_gt": n_unfaithful,
            "datasets": sorted(by_dataset.keys()),
            "profiling_models": sorted(by_model.keys()),
        },
        "overall_binary_metrics": overall_metrics,
        "overall_pattern_metrics": {
            DIM_SHORT[dim]: overall_pattern_metrics[dim] for dim in DIMENSIONS
        },
        "per_dataset": {
            ds: {
                "binary_metrics": ds_metrics.get(ds, {}),
                "pattern_metrics": {
                    DIM_SHORT[dim]: ds_pattern_metrics[ds][dim] for dim in DIMENSIONS
                } if ds in ds_pattern_metrics else {},
            } for ds in sorted(by_dataset)
        },
        "per_model": {
            mdl: {
                "binary_metrics": mdl_metrics.get(mdl, {}),
                "pattern_metrics": {
                    DIM_SHORT[dim]: mdl_pattern_metrics[mdl][dim] for dim in DIMENSIONS
                } if mdl in mdl_pattern_metrics else {},
            } for mdl in sorted(by_model)
        },
        "per_record_predictions": per_record_results,
    }

    os.makedirs(args.output_dir, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\nSaved results to: {output_file}")
    print("Done.")


if __name__ == "__main__":
    main()
