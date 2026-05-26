#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Evaluate Step-Judge Predictions (supports mid-run evaluation)

Reads stepjudge_preds.json at any point during or after a run, and computes:
  1. Binary classification: Cohen's κ, Balanced Accuracy, Macro F1
  2. Per-pattern F1: P1-P5 Precision/Recall/F1
  3. Per-dataset breakdown
  4. Confusion matrix details

The script loads GT pattern labels from adjudicated_annotations.json to compare
with Step-Judge's predicted pattern_labels.

Usage:
  python eval_stepjudge.py
  python eval_stepjudge.py --predictions path/to/stepjudge_preds.json
  python eval_stepjudge.py --watch  # Auto re-evaluate every 30s
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_recall_fscore_support,
    classification_report,
)

# ── Paths ──
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
DEFAULT_PRED_PATH = PROJECT_ROOT / "benchmark_results" / "stepjudge_preds.json"
GT_FILE = PROJECT_ROOT / "data_json" / "adjudicated_annotations.json"
DATASETS = ["TripAdvisor", "Amazon Movies&TV", "Yelp2019"]
PATTERNS = ["P1", "P2", "P3", "P4", "P5"]
PATTERN_NAMES = {
    "P1": "Unsupported Content Hallucination",
    "P2": "Behavioral Overgeneralization",
    "P3": "Unsupported Attribution",
    "P4": "Temporal Event Distortion",
    "P5": "Unsupported Temporal Evolution",
}


def load_gt_patterns() -> Dict[str, Dict[str, bool]]:
    """Load GT pattern labels from adjudicated_annotations.json.
    
    Returns: {(user_id, profiling_model): {P1: bool, P2: bool, ..., P5: bool}}
    Also returns a fallback {user_id: {P1: bool, ...}} using OR across models.
    """
    if not GT_FILE.exists():
        print(f"[ERROR] GT file not found: {GT_FILE}")
        sys.exit(1)

    with GT_FILE.open("r", encoding="utf-8") as f:
        data = json.load(f)

    gt_patterns = {}        # (user_id, model) -> patterns
    gt_patterns_uid = {}    # user_id -> patterns (OR across all models)
    
    for r in data.get("results", []):
        uid = r.get("user_id")
        model = r.get("profiling_model", "")
        ann = r.get("adjudicated_annotation", {})
        patterns = ann.get("patterns", {})

        entry = {
            "P1": patterns.get("pattern_1_unsupported_content_hallucination", False),
            "P2": patterns.get("pattern_2_behavioral_overgeneralization", False),
            "P3": patterns.get("pattern_3_unsupported_attribution", False),
            "P4": patterns.get("pattern_4_temporal_event_distortion", False),
            "P5": patterns.get("pattern_5_unsupported_temporal_evolution", False),
        }
        
        gt_patterns[(uid, model)] = entry
        
        # OR merge for uid-only fallback
        if uid not in gt_patterns_uid:
            gt_patterns_uid[uid] = dict(entry)
        else:
            for p in PATTERNS:
                if entry[p]:
                    gt_patterns_uid[uid][p] = True

    return gt_patterns, gt_patterns_uid
    return gt_patterns


def load_predictions(pred_path: Path) -> List[Dict[str, Any]]:
    """Load Step-Judge predictions from output JSON."""
    if not pred_path.exists():
        print(f"[ERROR] Predictions file not found: {pred_path}")
        return []

    with pred_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    results = data.get("results", [])
    metadata = data.get("metadata", {})
    print(f"  Loaded {len(results)} predictions (model={metadata.get('model', '?')})")
    return results



def recompute_pred_label(claim_stats: Dict, threshold: float = 0.1,
                         allow_contradicted: bool = False,
                         count_weak_as_error: bool = False,
                         use_severity_score: bool = False) -> int:
    """
    Recompute binary pred_label from claim_stats using a custom threshold.
    
    Two modes:
    1. error_ratio mode (default): faithful if error_ratio <= threshold
    2. severity_score mode (use_severity_score=True): uses hybrid score aligned with GT
    
    Args:
        claim_stats: {total, supported, weakly_supported, unsupported, contradicted, [faithfulness_score]}
        threshold: For error_ratio mode: max error_ratio to count as faithful (default: 0.1)
                   For severity_score mode: min score to count as faithful (default: 0.80)
        allow_contradicted: If True, contradicted claims don't auto-trigger unfaithful
        count_weak_as_error: If True, weakly_supported also counts toward error_ratio
        use_severity_score: If True, use severity-aware hybrid scoring (aligned with GT)
    """
    total = claim_stats.get("total", 0)
    if total == 0:
        return 1  # no claims → faithful

    # If faithfulness_score is already computed (new format), use it directly
    if use_severity_score:
        score = claim_stats.get("faithfulness_score")
        if score is not None:
            return 1 if score >= threshold else 0
        
        # Estimate from claim counts (old format without per-claim severity)
        # Assume: supported=0, weak=0.25 (mild P2), unsupported=0.75 (moderate P1), contradicted=1.0
        n_sup = claim_stats.get("supported", 0)
        n_weak = claim_stats.get("weakly_supported", 0)
        n_unsup = claim_stats.get("unsupported", 0)
        n_contra = claim_stats.get("contradicted", 0)
        
        penalties = [0.0] * n_sup + [0.25] * n_weak + [0.75] * n_unsup + [1.0] * n_contra
        if not penalties:
            return 1
        
        mean_penalty = sum(penalties) / len(penalties)
        max_penalty = max(penalties)
        hybrid_raw = 0.7 * mean_penalty + 0.3 * max_penalty
        score = max(0.0, min(1.0, 1.0 - hybrid_raw))
        
        return 1 if score >= threshold else 0

    # Original error_ratio mode
    n_unsupported = claim_stats.get("unsupported", 0)
    n_contradicted = claim_stats.get("contradicted", 0)
    n_weak = claim_stats.get("weakly_supported", 0) if count_weak_as_error else 0

    n_errors = n_unsupported + n_contradicted + n_weak

    if n_errors == 0:
        return 1  # all clean → faithful

    error_ratio = n_errors / total

    if not allow_contradicted and n_contradicted > 0:
        return 0  # any contradiction → unfaithful

    if error_ratio <= threshold:
        return 1  # within tolerance → faithful

    return 0  # unfaithful


def evaluate(predictions: List[Dict], gt_patterns: Dict, gt_patterns_uid: Dict,
             threshold: float = None, allow_contradicted: bool = False,
             count_weak_as_error: bool = False) -> None:
    """Evaluate predictions and print results.
    
    Args:
        gt_patterns: {(user_id, model): {P1: bool, ...}} - precise match
        gt_patterns_uid: {user_id: {P1: bool, ...}} - OR fallback
        threshold: If set, recompute pred_label from claim_stats using this threshold.
                   If None, use the pred_label stored in the file.
        count_weak_as_error: If True, weakly_supported counts toward error_ratio.
    """
    if not predictions:
        print("[WARN] No predictions to evaluate.")
        return

    # ════════════════════════════════════════
    # 0. Optionally recompute pred_labels with new threshold
    # ════════════════════════════════════════
    if threshold is not None:
        recomputed = 0
        for r in predictions:
            cs = r.get("claim_stats")
            if cs and cs.get("total", 0) > 0:
                r["pred_label"] = recompute_pred_label(
                    cs, threshold, allow_contradicted, count_weak_as_error)
                recomputed += 1
        print(f"  [threshold={threshold:.2f}] Recomputed {recomputed}/{len(predictions)} pred_labels")

    # ════════════════════════════════════════
    # 1. Per-Dataset + Overall (primary output)
    # ════════════════════════════════════════
    gt_labels = []
    pred_labels = []
    for r in predictions:
        gt_labels.append(r["gt_label"])
        pred_labels.append(r["pred_label"])

    n = len(gt_labels)
    print(f"\n  Step-Judge Eval (N={n})")

    # Header
    print(f"  {'Dataset':<22s} {'N':>4s}  {'κ':>5s}  {'BAcc':>5s}  {'F1':>5s}  {'F_P/R/F1':>14s}  {'UF_P/R/F1':>14s}")
    print(f"  {'─'*80}")

    for ds in DATASETS + ["Overall"]:
        if ds == "Overall":
            ds_gt = gt_labels
            ds_pred = pred_labels
        else:
            ds_pairs = [(r["gt_label"], r["pred_label"]) for r in predictions if r.get("dataset") == ds]
            if not ds_pairs:
                continue
            ds_gt = [x[0] for x in ds_pairs]
            ds_pred = [x[1] for x in ds_pairs]

        ds_n = len(ds_gt)
        ds_gt_a = np.array(ds_gt)
        ds_pred_a = np.array(ds_pred)

        # Metrics
        if len(set(ds_gt)) >= 2 and len(set(ds_pred)) >= 2:
            ds_k = cohen_kappa_score(ds_gt, ds_pred)
        else:
            ds_k = 1.0 if ds_n > 0 and ds_gt[0] == ds_pred[0] else 0.0
        ds_ba = balanced_accuracy_score(ds_gt, ds_pred) if len(set(ds_gt)) >= 2 else float((ds_gt_a == ds_pred_a).mean())
        ds_f1 = f1_score(ds_gt, ds_pred, average="macro", labels=[0, 1], zero_division=0)

        # Per-class
        ds_tp = int(((ds_gt_a == 1) & (ds_pred_a == 1)).sum())
        ds_fp = int(((ds_gt_a == 0) & (ds_pred_a == 1)).sum())
        ds_fn = int(((ds_gt_a == 1) & (ds_pred_a == 0)).sum())
        ds_tn = int(((ds_gt_a == 0) & (ds_pred_a == 0)).sum())
        p_f = ds_tp / (ds_tp + ds_fp) if (ds_tp + ds_fp) > 0 else 0
        r_f = ds_tp / (ds_tp + ds_fn) if (ds_tp + ds_fn) > 0 else 0
        f1_f = 2 * p_f * r_f / (p_f + r_f) if (p_f + r_f) > 0 else 0
        p_uf = ds_tn / (ds_tn + ds_fn) if (ds_tn + ds_fn) > 0 else 0
        r_uf = ds_tn / (ds_tn + ds_fp) if (ds_tn + ds_fp) > 0 else 0
        f1_uf = 2 * p_uf * r_uf / (p_uf + r_uf) if (p_uf + r_uf) > 0 else 0
        n_f = ds_tp + ds_fn
        n_uf = ds_tn + ds_fp

        label = ds if ds != "Overall" else "Overall"
        print(f"  {label:<22s} {ds_n:>4d}  {ds_k:>+5.3f}  {ds_ba:>5.3f}  {ds_f1:>5.3f}  {p_f:.2f}/{r_f:.2f}/{f1_f:.2f}({n_f:>2d})  {p_uf:.2f}/{r_uf:.2f}/{f1_uf:.2f}({n_uf:>2d})")

    # Confusion (overall, compact)
    gt_arr = np.array(gt_labels)
    pred_arr = np.array(pred_labels)
    tp = int(((gt_arr == 1) & (pred_arr == 1)).sum())
    fp = int(((gt_arr == 0) & (pred_arr == 1)).sum())
    fn = int(((gt_arr == 1) & (pred_arr == 0)).sum())
    tn = int(((gt_arr == 0) & (pred_arr == 0)).sum())
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0
    print(f"\n  Confusion: TP={tp} FP={fp} FN={fn} TN={tn}  |  TPR={tpr:.3f} TNR={tnr:.3f}")

    # ════════════════════════════════════════
    # 3. Per-Pattern F1
    # ════════════════════════════════════════
    # Only evaluate patterns for items that have pattern_labels in predictions
    has_patterns = [r for r in predictions if r.get("pattern_labels")]
    if not has_patterns:
        print(f"\n  [INFO] No pattern_labels in predictions — skipping per-pattern evaluation.")
        print(f"         (Old format predictions or run not yet producing pattern labels.)")
        return

    print(f"\n  Pattern F1:")
    print(f"  {'Pattern':<6s} {'P':>5s} {'R':>5s} {'F1':>5s}  {'GT+':>4s} {'Pred+':>5s}")
    print(f"  {'─'*36}")

    pattern_results = {}
    for p in PATTERNS:
        gt_p = []
        pred_p = []
        for r in has_patterns:
            uid = r["user_id"]
            model = r.get("profiling_model", "")
            # Try precise (uid, model) match first, fall back to uid-only
            gt_entry = gt_patterns.get((uid, model)) or gt_patterns_uid.get(uid, {})
            gt_pat = gt_entry.get(p, False)
            pred_pat = r.get("pattern_labels", {}).get(p, False)
            gt_p.append(int(gt_pat))
            pred_p.append(int(pred_pat))

        gt_p_arr = np.array(gt_p)
        pred_p_arr = np.array(pred_p)

        if sum(gt_p) == 0 and sum(pred_p) == 0:
            prec, rec, f1_p = 0.0, 0.0, 0.0
        elif sum(gt_p) == 0:
            prec, rec, f1_p = 0.0, 0.0, 0.0
        elif sum(pred_p) == 0:
            prec, rec, f1_p = 0.0, 0.0, 0.0
        else:
            prec_arr, rec_arr, f1_arr, _ = precision_recall_fscore_support(
                gt_p_arr, pred_p_arr, labels=[1], zero_division=0
            )
            prec, rec, f1_p = float(prec_arr[0]), float(rec_arr[0]), float(f1_arr[0])

        pattern_results[p] = {"precision": prec, "recall": rec, "f1": f1_p,
                              "gt_positive": sum(gt_p), "pred_positive": sum(pred_p)}
        print(f"  {p:<6s} {prec:>5.3f} {rec:>5.3f} {f1_p:>5.3f}  {sum(gt_p):>4d} {sum(pred_p):>5d}")

    avg_f1 = np.mean([v["f1"] for v in pattern_results.values()])
    print(f"  {'Macro':<6s} {'':>5s} {'':>5s} {avg_f1:>5.3f}")

    # ════════════════════════════════════════
    # 3b. Per-Dataset Pattern Precision
    # ════════════════════════════════════════
    print(f"\n  Per-Dataset Pattern Precision:")
    print(f"  {'Dataset':<22s} {'P1':>5s} {'P2':>5s} {'P3':>5s} {'P4':>5s} {'P5':>5s} {'Macro':>6s}")
    print(f"  {'─'*64}")

    for ds in DATASETS + ["Overall"]:
        if ds == "Overall":
            ds_items = has_patterns
        else:
            ds_items = [r for r in has_patterns if r.get("dataset") == ds]
        if not ds_items:
            continue

        ds_pattern_prec = []
        row_vals = []
        for p in PATTERNS:
            gt_p = []
            pred_p = []
            for r in ds_items:
                uid = r["user_id"]
                model = r.get("profiling_model", "")
                gt_entry = gt_patterns.get((uid, model)) or gt_patterns_uid.get(uid, {})
                gt_pat = gt_entry.get(p, False)
                pred_pat = r.get("pattern_labels", {}).get(p, False)
                gt_p.append(int(gt_pat))
                pred_p.append(int(pred_pat))

            if sum(gt_p) == 0 or sum(pred_p) == 0:
                prec_p = 0.0
            else:
                prec_arr, _, _, _ = precision_recall_fscore_support(
                    np.array(gt_p), np.array(pred_p), labels=[1], zero_division=0
                )
                prec_p = float(prec_arr[0])

            ds_pattern_prec.append(prec_p)
            row_vals.append(f"{prec_p:>5.3f}")

        macro = np.mean(ds_pattern_prec)
        label = ds if ds != "Overall" else "Overall"
        print(f"  {label:<22s} {' '.join(row_vals)} {macro:>6.3f}")

    # ════════════════════════════════════════
    # 3c. Per-Dataset Pattern F1
    # ════════════════════════════════════════
    print(f"\n  Per-Dataset Pattern F1:")
    print(f"  {'Dataset':<22s} {'P1':>5s} {'P2':>5s} {'P3':>5s} {'P4':>5s} {'P5':>5s} {'Macro':>6s}")
    print(f"  {'─'*64}")

    for ds in DATASETS + ["Overall"]:
        if ds == "Overall":
            ds_items = has_patterns
        else:
            ds_items = [r for r in has_patterns if r.get("dataset") == ds]
        if not ds_items:
            continue

        ds_pattern_f1 = []
        row_vals = []
        for p in PATTERNS:
            gt_p = []
            pred_p = []
            for r in ds_items:
                uid = r["user_id"]
                model = r.get("profiling_model", "")
                gt_entry = gt_patterns.get((uid, model)) or gt_patterns_uid.get(uid, {})
                gt_pat = gt_entry.get(p, False)
                pred_pat = r.get("pattern_labels", {}).get(p, False)
                gt_p.append(int(gt_pat))
                pred_p.append(int(pred_pat))

            if sum(gt_p) == 0 or sum(pred_p) == 0:
                f1_p = 0.0
            else:
                _, _, f1_arr, _ = precision_recall_fscore_support(
                    np.array(gt_p), np.array(pred_p), labels=[1], zero_division=0
                )
                f1_p = float(f1_arr[0])

            ds_pattern_f1.append(f1_p)
            row_vals.append(f"{f1_p:>5.3f}")

        macro = np.mean(ds_pattern_f1)
        label = ds if ds != "Overall" else "Overall"
        print(f"  {label:<22s} {' '.join(row_vals)} {macro:>6.3f}")

    # ════════════════════════════════════════
    # 3. Claim Statistics (one line)
    # ════════════════════════════════════════
    has_claims = [r for r in predictions if r.get("claim_stats")]
    if has_claims:
        total = sum(r["claim_stats"]["total"] for r in has_claims)
        sup = sum(r["claim_stats"]["supported"] for r in has_claims)
        weak = sum(r["claim_stats"]["weakly_supported"] for r in has_claims)
        unsup = sum(r["claim_stats"]["unsupported"] for r in has_claims)
        con = sum(r["claim_stats"]["contradicted"] for r in has_claims)
        avg_c = total / len(has_claims)
        print(f"\n  Claims: avg={avg_c:.1f}/profile | sup={100*sup/total:.0f}% weak={100*weak/total:.0f}% unsup={100*unsup/total:.0f}% contra={100*con/total:.0f}%")

    print(f"\n{'═'*70}\n")


def watch_mode(pred_path: Path, gt_patterns: Dict, gt_patterns_uid: Dict,
               interval: int = 30,
               threshold: float = None, allow_contradicted: bool = False,
               count_weak_as_error: bool = False):
    """Watch predictions file and re-evaluate periodically."""
    print(f"[watch] Monitoring {pred_path} every {interval}s. Press Ctrl+C to stop.\n")
    last_n = 0
    while True:
        try:
            predictions = load_predictions(pred_path)
            current_n = len(predictions)
            if current_n > last_n:
                print(f"\n{'─'*70}")
                print(f"  [watch] New items: {last_n} → {current_n} (+{current_n - last_n})")
                evaluate(predictions, gt_patterns, gt_patterns_uid,
                         threshold=threshold,
                         allow_contradicted=allow_contradicted,
                         count_weak_as_error=count_weak_as_error)
                last_n = current_n
            else:
                print(f"  [watch] No new items ({current_n} total). Waiting...")
            time.sleep(interval)
        except KeyboardInterrupt:
            print("\n[watch] Stopped.")
            break
        except Exception as e:
            print(f"  [watch error] {e}")
            time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Step-Judge predictions")
    parser.add_argument("--predictions", type=str, default=None,
                        help="Path to stepjudge_preds.json")
    parser.add_argument("--watch", action="store_true",
                        help="Watch mode: re-evaluate every N seconds")
    parser.add_argument("--interval", type=int, default=30,
                        help="Watch interval in seconds (default: 30)")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Override error_ratio threshold for binary classification. "
                             "E.g. --threshold 0.15 means ≤15%% unsupported = faithful. "
                             "If not set, uses the pred_label already computed during the run.")
    parser.add_argument("--allow_contradicted", action="store_true",
                        help="If set, contradictions don't auto-trigger unfaithful "
                             "(only count toward error_ratio)")
    parser.add_argument("--count_weak", action="store_true",
                        help="If set, weakly_supported claims also count as errors "
                             "(stricter: catches overgeneralization)")
    args = parser.parse_args()

    pred_path = Path(args.predictions) if args.predictions else DEFAULT_PRED_PATH

    print(f"Loading GT patterns from {GT_FILE.name}...")
    gt_patterns, gt_patterns_uid = load_gt_patterns()
    print(f"  GT patterns loaded for {len(gt_patterns)} profiles ({len(gt_patterns_uid)} unique user_ids)")

    if args.threshold is not None:
        print(f"  [custom threshold] error_ratio ≤ {args.threshold:.2f} → faithful")
        if args.allow_contradicted:
            print(f"  [allow_contradicted] contradictions count toward ratio, not auto-unfaithful")
        if args.count_weak:
            print(f"  [count_weak] weakly_supported also counts as error")

    if args.watch:
        watch_mode(pred_path, gt_patterns, gt_patterns_uid,
                   interval=args.interval,
                   threshold=args.threshold, allow_contradicted=args.allow_contradicted,
                   count_weak_as_error=args.count_weak)
    else:
        predictions = load_predictions(pred_path)
        evaluate(predictions, gt_patterns, gt_patterns_uid,
                 threshold=args.threshold,
                 allow_contradicted=args.allow_contradicted,
                 count_weak_as_error=args.count_weak)


if __name__ == "__main__":
    main()
