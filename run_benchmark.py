#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
FaithProfile-Bench: Unified Benchmark Runner

All baselines read from a single GT file (adjudicated_annotations.json) which contains:
  - binary_label: faithful / unfaithful
  - patterns: P1-P5 boolean labels
  - faithfulness_level: 4-point ordinal
  - faithfulness_score: continuous 0-1

Baselines:
  1. Random         — 50/50 coin flip (lower bound)
  2. Majority       — always predict unfaithful
  3. PPL            — perplexity-based (requires GPU, run separately)
  4. LLM-Evaluator  — direct LLM prompting (Venus API)
  5. MiniCheck      — sentence-level NLI (requires GPU, run separately)
  6. AlignScore     — document-level NLI (requires GPU, run separately)

Evaluation Metrics (all handle class imbalance):
  (1) Cohen's κ        — agreement beyond chance
  (2) Balanced Accuracy — (TPR + TNR) / 2, immune to class imbalance
  (3) Macro F1         — harmonic mean of macro precision and recall

Usage:
  python run_benchmark.py --method random
  python run_benchmark.py --method majority
  python run_benchmark.py --method llm --concurrency 2
  python run_benchmark.py --method all --concurrency 2
  python run_benchmark.py --method all --concurrency 2 --max_items 50
"""

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.metrics import (
    cohen_kappa_score, balanced_accuracy_score, f1_score,
)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "api"))

# ══════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════

GT_FILE = "data_json/adjudicated_annotations.json"  # relative path
RESULTS_DIR = ROOT / "benchmark_results"
DATASETS = ["TripAdvisor", "Amazon Movies&TV", "Yelp2019"]
DEFAULT_MODEL = "deepseek-v3.1-terminus"


# ══════════════════════════════════════════════════════════════
# Data loading — reuse bench_data_loader for consistency
# (same seed=42, same stratified sampling as GPU baselines)
# ══════════════════════════════════════════════════════════════

def load_items(lenient: bool = False, max_items: int = None) -> List[Dict[str, Any]]:
    """
    Load benchmark items via bench_data_loader (single source of truth).
    Uses seed=42 for reproducible stratified sampling across all baselines.
    """
    sys.path.insert(0, str(ROOT / "causal_faithfulness" / "baselines"))
    from bench_data_loader import load_benchmark_data
    return load_benchmark_data(lenient=lenient, max_per_dataset=max_items, seed=42)


# ══════════════════════════════════════════════════════════════
# Metrics: Cohen's κ, Balanced Accuracy, Macro F1
# ══════════════════════════════════════════════════════════════

def compute_metrics(gt: List[int], pred: List[int]) -> Dict[str, Any]:
    """
    Compute: Cohen's κ, Balanced Accuracy, Macro F1.
    Labels: 0 = unfaithful, 1 = faithful.
    Handles edge cases where GT or pred has only one class.
    """
    n = len(gt)
    if n == 0:
        return {"n": 0, "kappa": None, "bal_acc": None, "f1_macro": None}

    gt_arr = np.array(gt)
    pred_arr = np.array(pred)

    # Cohen's κ
    if len(set(gt)) < 2 and len(set(pred)) < 2:
        kappa = 1.0 if gt[0] == pred[0] else 0.0
    elif len(set(pred)) < 2 or len(set(gt)) < 2:
        kappa = 0.0
    else:
        kappa = cohen_kappa_score(gt_arr, pred_arr)

    # Balanced accuracy (handles single-class GT correctly)
    if len(set(gt)) < 2:
        # Only one class in GT: balanced accuracy = accuracy on that class
        bal_acc = float((gt_arr == pred_arr).mean())
    else:
        bal_acc = balanced_accuracy_score(gt_arr, pred_arr)

    # Macro F1 with explicit labels to avoid warnings
    f1 = f1_score(gt_arr, pred_arr, average="macro", labels=[0, 1], zero_division=0)

    return {
        "n": n,
        "kappa": round(float(kappa), 4),
        "bal_acc": round(float(bal_acc), 4),
        "f1_macro": round(float(f1), 4),
    }


def compute_per_dataset(items: List[Dict], preds: List[int]) -> Dict[str, Dict]:
    """Compute metrics per dataset + overall."""
    by_ds = defaultdict(lambda: {"gt": [], "pred": []})
    for item, pred in zip(items, preds):
        by_ds[item["dataset"]]["gt"].append(item["gt_label"])
        by_ds[item["dataset"]]["pred"].append(pred)

    results = {}
    for ds in DATASETS:
        if ds in by_ds:
            results[ds] = compute_metrics(by_ds[ds]["gt"], by_ds[ds]["pred"])
        else:
            results[ds] = {"n": 0}

    all_gt = [item["gt_label"] for item in items]
    results["Overall"] = compute_metrics(all_gt, preds)
    return results


# ══════════════════════════════════════════════════════════════
# Baselines
# ══════════════════════════════════════════════════════════════

def run_random(items: List[Dict], seed: int = 42) -> List[int]:
    """Random: 50/50 coin flip."""
    np.random.seed(seed)
    return [np.random.randint(0, 2) for _ in items]


def run_majority(items: List[Dict]) -> List[int]:
    """Majority: always predict unfaithful."""
    return [0] * len(items)


def run_llm_evaluator(
    items: List[Dict],
    model: str = DEFAULT_MODEL,
    max_items: int = None,
    concurrency: int = 2,
) -> Tuple[List[Dict], List[int]]:
    """LLM-as-Evaluator via Venus API. Items must have profile + history."""
    from venus_apicall import call_venus_api

    SYSTEM = (
        "You are an expert annotator for user-profile faithfulness evaluation. "
        "You assess whether a generated profile is grounded in the interaction history "
        "by checking for five unfaithfulness patterns: content hallucination, behavioral "
        "overgeneralization, unsupported attribution, temporal event distortion, and "
        "unsupported temporal evolution. Reply concisely."
    )

    # Filter items with profile+history
    eval_items = [x for x in items if x.get("profile") and x.get("history")]

    # Stratified sampling: ensure both faithful and unfaithful are included per dataset
    if max_items:
        sampled = []
        np.random.seed(42)
        for ds in DATASETS:
            ds_items = [x for x in eval_items if x["dataset"] == ds]
            ds_faithful = [x for x in ds_items if x["gt_label"] == 1]
            ds_unfaithful = [x for x in ds_items if x["gt_label"] == 0]

            k = min(max_items, len(ds_items))

            if ds_faithful and ds_unfaithful:
                # Include ALL faithful samples (minority class), fill rest with unfaithful
                n_faithful = min(len(ds_faithful), max(1, k // 4))  # at least 25% or all available
                n_unfaithful = k - n_faithful
                n_faithful = min(n_faithful, len(ds_faithful))
                n_unfaithful = min(n_unfaithful, len(ds_unfaithful))

                f_idx = np.random.choice(len(ds_faithful), size=n_faithful, replace=False)
                u_idx = np.random.choice(len(ds_unfaithful), size=n_unfaithful, replace=False)
                sampled.extend(ds_faithful[i] for i in f_idx)
                sampled.extend(ds_unfaithful[i] for i in u_idx)
            else:
                # Only one class available
                indices = np.random.choice(len(ds_items), size=k, replace=False)
                sampled.extend(ds_items[i] for i in indices)

        eval_items = sampled

    print(f"  Evaluating {len(eval_items)} items with {model}, concurrency={concurrency}")
    for ds in DATASETS:
        ds_n = sum(1 for x in eval_items if x["dataset"] == ds)
        ds_f = sum(1 for x in eval_items if x["dataset"] == ds and x["gt_label"] == 1)
        print(f"    {ds}: {ds_n} (faithful={ds_f}, unfaithful={ds_n - ds_f})")

    evaluated = []
    predictions = []
    errors = 0
    lock = Lock()

    def process_one(item):
        prompt = f"""Assess whether the GENERATED PROFILE is faithful to the INTERACTION HISTORY.

A profile is **unfaithful** if it exhibits ANY of the following five unfaithfulness patterns:

1. **Unsupported Content Hallucination (P1)**: Fabricating non-existent items, categories, attributes, behaviors, or evidence not present in the interaction history.
2. **Behavioral Overgeneralization (P2)**: Overstating rare or weakly supported observations, compressing multi-faceted behavior into an overly simple narrative, or treating limited evidence as a dominant behavioral pattern.
3. **Unsupported Attribution (P3)**: Making ungrounded demographic, personal, or identity-related assumptions based on superficial behavioral cues.
4. **Temporal Event Distortion (P4)**: Distorting the explicit temporal order of observed interactions or events.
5. **Unsupported Temporal Evolution (P5)**: Inferring or mischaracterizing a behavioral shift that is not supported by the sequential evidence.

A profile is **faithful** only if NONE of the above patterns are present — every substantive claim is supported by the interaction history.

## GENERATED PROFILE:
{item['profile']}

## INTERACTION HISTORY:
{item['history']}

Based on the five patterns above, is this profile faithful or unfaithful?
Reply with ONLY one word: faithful or unfaithful."""

        raw = call_venus_api(
            prompt, model=model, system_prompt=SYSTEM,
            temperature=0, max_tokens=64, timeout=120,
        )
        if not raw:
            return None
        lower = raw.strip().lower()
        if "unfaithful" in lower:
            return (item, 0)
        elif "faithful" in lower:
            return (item, 1)
        return None

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = {executor.submit(process_one, item): item for item in eval_items}
        for i, future in enumerate(as_completed(futures), 1):
            try:
                result = future.result()
                if result:
                    with lock:
                        evaluated.append(result[0])
                        predictions.append(result[1])
                else:
                    errors += 1
            except Exception:
                errors += 1
            if i % 50 == 0:
                print(f"    [{i}/{len(eval_items)}] done={len(predictions)} errors={errors}")

    print(f"  Done: {len(predictions)} predictions, {errors} errors")
    return evaluated, predictions


# ══════════════════════════════════════════════════════════════
# Output table
# ══════════════════════════════════════════════════════════════

def print_table(all_results: Dict[str, Dict[str, Dict]]) -> None:
    """Print paper-ready results table."""
    print(f"\n{'═' * 95}")
    print("  FaithProfile-Bench Results (Binary Classification)")
    print(f"  Metrics: Cohen's κ | Balanced Accuracy | Macro F1")
    print(f"{'═' * 95}")

    # Compact table
    header = f"  {'Method':<22s}"
    for ds in DATASETS + ["Overall"]:
        short = ds[:8] if ds != "Overall" else "Overall"
        header += f" │ {short:>8s}  κ    BAcc   F1"
    print(header)
    print(f"  {'─' * 22}" + (" │ " + "─" * 27) * 4)

    for method, ds_results in all_results.items():
        row = f"  {method:<22s}"
        for ds in DATASETS + ["Overall"]:
            m = ds_results.get(ds, {})
            if m.get("n", 0) == 0:
                row += f" │ {'':>8s}{'N/A':>6}{'':>6}{'':>6}"
            else:
                row += f" │ {m['n']:>4d}  {m['kappa']:>5.3f} {m['bal_acc']:>6.3f} {m['f1_macro']:>5.3f}"
        print(row)

    print(f"{'═' * 95}\n")


# ══════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="FaithProfile-Bench: Unified Benchmark")
    parser.add_argument("--gt_file", type=str, default=GT_FILE,
                        help="Path to GT JSON file (relative to project root)")
    parser.add_argument("--method", type=str, default="all",
                        choices=["random", "majority", "llm", "stepjudge", "all", "eval"],
                        help="Method to run ('eval' = evaluate existing predictions)")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help="LLM model for Venus API")
    parser.add_argument("--max_items", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--output_dir", type=str, default=str(RESULTS_DIR))
    parser.add_argument("--eval_predictions", type=str, nargs="+", default=None,
                        help="Evaluate prediction JSON files. Format: name:path "
                             "e.g. 'PPL:results/ppl_preds.json MiniCheck:results/mc_preds.json'. "
                             "Each JSON should be a list of {user_id, dataset, pred_label}.")
    parser.add_argument("--lenient", action="store_true",
                        help="Lenient mode: treat 'mostly_faithful' as faithful "
                             "(gives ~22%% faithful vs 78%% unfaithful for balanced evaluation)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data (single source of truth via bench_data_loader, seed=42)
    mode_str = "LENIENT (mostly_faithful=faithful)" if args.lenient else "STRICT (only fully_faithful=faithful)"
    print(f"Loading data [{mode_str}]")
    items = load_items(lenient=args.lenient, max_items=args.max_items)

    # Build GT lookup: (user_id, dataset) -> gt_label
    gt_lookup = {(x["user_id"], x["dataset"]): x["gt_label"] for x in items}

    all_results = {}

    if args.method in ("random", "all"):
        print("\n>> Random Classifier...")
        preds = run_random(items)
        all_results["Random"] = compute_per_dataset(items, preds)

    if args.method in ("majority", "all"):
        print("\n>> Majority Class...")
        preds = run_majority(items)
        all_results["Majority"] = compute_per_dataset(items, preds)

    if args.method in ("llm", "all"):
        print(f"\n>> LLM Evaluator ({args.model})...")
        eval_items, preds = run_llm_evaluator(
            items, model=args.model,
            max_items=None,  # already sampled above
            concurrency=args.concurrency,
        )
        if eval_items:
            all_results["LLM-Evaluator"] = compute_per_dataset(eval_items, preds)

    if args.method in ("stepjudge", "all"):
        print(f"\n>> Step-Judge ({args.model})...")
        sys.path.insert(0, str(ROOT / "causal_faithfulness" / "baselines"))
        from step_judge_baseline import run_step_judge
        sj_output = output_dir / "stepjudge_preds.json"
        eval_items, preds = run_step_judge(
            items, model=args.model, concurrency=args.concurrency,
            lenient=args.lenient, output_path=sj_output,
        )
        if eval_items:
            all_results["Step-Judge"] = compute_per_dataset(eval_items, preds)

    # ── Evaluate external prediction files ──
    if args.eval_predictions or args.method == "eval":
        pred_files = args.eval_predictions or []
        for spec in pred_files:
            if ":" in spec:
                name, path = spec.split(":", 1)
            else:
                name = Path(spec).stem
                path = spec

            pred_path = ROOT / path if not Path(path).is_absolute() else Path(path)
            if not pred_path.exists():
                print(f"  [WARN] Not found: {pred_path}")
                continue

            print(f"\n>> Evaluating: {name} ({path})")
            with pred_path.open("r", encoding="utf-8") as f:
                pred_data = json.load(f)

            # Support multiple formats:
            # Format 1: list of {user_id, dataset, pred_label}
            # Format 2: {results: [{user_id, dataset, pred_label}]}
            if isinstance(pred_data, dict):
                pred_list = pred_data.get("results", pred_data.get("predictions", []))
            else:
                pred_list = pred_data

            # Match predictions to GT
            matched_items = []
            matched_preds = []
            for p in pred_list:
                uid = p.get("user_id")
                ds = p.get("dataset")
                pred = p.get("pred_label")
                if pred is None:
                    # Try alternative field names
                    pred_str = p.get("prediction", "").lower()
                    if "unfaithful" in pred_str:
                        pred = 0
                    elif "faithful" in pred_str:
                        pred = 1
                    else:
                        continue

                gt = gt_lookup.get((uid, ds))
                if gt is None:
                    continue

                matched_items.append({"user_id": uid, "dataset": ds, "gt_label": gt})
                matched_preds.append(int(pred))

            if matched_items:
                all_results[name] = compute_per_dataset(matched_items, matched_preds)
                print(f"  Matched {len(matched_items)} predictions")
            else:
                print(f"  [WARN] No matched predictions for {name}")

    # Print & save
    if all_results:
        print_table(all_results)

    output_file = output_dir / "benchmark_results.json"
    with output_file.open("w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"[saved] {output_file}")


if __name__ == "__main__":
    main()
