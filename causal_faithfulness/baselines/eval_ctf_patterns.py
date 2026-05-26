#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Evaluate CTF Framework on P4/P5 Pattern Detection

Computes P4/P5 Precision, Recall, F1 from CTF scores and compares with
StepJudge baseline. Supports ablation experiments.

Usage:
    # Full CTF evaluation
    python eval_ctf_patterns.py --ctf_results benchmark_results/ctf_scores.json

    # Compare with StepJudge baseline
    python eval_ctf_patterns.py --ctf_results benchmark_results/ctf_scores.json \
        --stepjudge benchmark_results/stepjudge_preds_v4.json

    # Ablation: validity-only (no sensitivity)
    python eval_ctf_patterns.py --ctf_results benchmark_results/ctf_scores.json \
        --ablation validity_only

    # Ablation: sensitivity-only (no validity check)
    python eval_ctf_patterns.py --ctf_results benchmark_results/ctf_scores.json \
        --ablation sensitivity_only

    # Sweep thresholds for optimal F1
    python eval_ctf_patterns.py --ctf_results benchmark_results/ctf_scores.json --sweep
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import (
    precision_recall_fscore_support,
    precision_recall_curve,
    average_precision_score,
)

# ── Paths ──
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
GT_FILE = PROJECT_ROOT / "data_json" / "adjudicated_annotations.json"

PATTERN_MAP = {
    "P4": "pattern_4_temporal_event_distortion",
    "P5": "pattern_5_unsupported_temporal_evolution",
}


# ──────────────────── Data Loading ────────────────────
def load_gt_patterns() -> Dict[Tuple[str, str], Dict[str, bool]]:
    """Load GT P4/P5 labels from adjudicated_annotations.json."""
    with GT_FILE.open("r", encoding="utf-8") as f:
        data = json.load(f)

    gt = {}
    for r in data.get("results", []):
        uid = r["user_id"]
        model = r.get("profiling_model", "")
        patterns = r.get("adjudicated_annotation", {}).get("patterns", {})
        gt[(uid, model)] = {
            "P4": patterns.get("pattern_4_temporal_event_distortion", False),
            "P5": patterns.get("pattern_5_unsupported_temporal_evolution", False),
        }
    return gt


def load_gt_from_ctf_results(ctf_results: List[Dict]) -> Dict[Tuple[str, str], Dict[str, bool]]:
    """Load GT P4/P5 labels from CTF results' active_patterns field."""
    gt = {}
    for r in ctf_results:
        uid = r.get("user_id", "")
        model = r.get("profiling_model", r.get("original_profiling_model", ""))
        active = r.get("active_patterns", [])
        gt[(uid, model)] = {
            "P4": "P4" in active,
            "P5": "P5" in active,
        }
    return gt


def load_ctf_results(path: Path) -> List[Dict]:
    """Load CTF evaluation results."""
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    # Handle both list and dict-with-results format
    if isinstance(data, list):
        return data
    return data.get("results", data.get("data", []))


def load_stepjudge_predictions(path: Path) -> Dict[Tuple[str, str], Dict]:
    """Load StepJudge predictions for comparison."""
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    preds = {}
    for r in data.get("results", []):
        uid = r["user_id"]
        model = r.get("profiling_model", "")
        # Support both P4_pred/P5_pred and pattern_labels.P4/P5 formats
        p4 = r.get("P4_pred", r.get("pattern_labels", {}).get("P4", False))
        p5 = r.get("P5_pred", r.get("pattern_labels", {}).get("P5", False))
        preds[(uid, model)] = {"P4": p4, "P5": p5}
    return preds


# ──────────────────── CTF → Pattern Prediction ────────────────────
def ctf_to_pattern_predictions(
    ctf_results: List[Dict],
    threshold_p4: float = 0.5,
    threshold_p5: float = 0.5,
    ablation: str = None,
) -> Dict[Tuple[str, str], Dict[str, bool]]:
    """
    Convert CTF scores to binary P4/P5 predictions.

    Detection logic (v2 — uses per-pattern continuous scores p4_score / p5_score
    emitted by 3_temporal_disorder_detector.py):
      - P4 (Temporal Event Distortion):
          pred_P4 = p4_score > threshold_p4
          (p4_score combines per-claim P4 verdicts and ORI-vs-CF grounding asymmetry.)
      - P5 (Unsupported Temporal Evolution):
          pred_P5 = p5_score > threshold_p5
          (p5_score combines per-claim P5 verdicts, low S_sens, and trend-only profile signal.)

    Backward-compat fallback: if p4_score / p5_score are absent, derive from
      pred_P4 = (1 - S_valid) > threshold_p4
      pred_P5 = (1 - S_sens) > threshold_p5

    Ablation modes:
      - "validity_only": Only use S_valid for both patterns (no counterfactual)
      - "sensitivity_only": Only use S_sens for both patterns (no grounding)
      - "no_counterfactual": S_sens disabled, use only S_valid
      - "hybrid_p4valid":  P4 uses (1-S_valid) as the strong-precision signal,
                           P5 uses p5_score (full CTF). Best of both worlds.
      - None: Full CTF method
    """
    preds = {}
    for r in ctf_results:
        uid = r.get("user_id", "")
        # profile_id may be stored as model or original_profiling_model in different places
        model = r.get("profiling_model", r.get("original_profiling_model", r.get("model", "")))
        scores = r.get("ctf_scores", {})

        if scores.get("abstain", False):
            preds[(uid, model)] = {"P4": False, "P5": False}
            continue

        s_valid = scores.get("S_valid", 1.0)
        s_sens = scores.get("S_sens", 1.0)
        p4_score = scores.get("p4_score")
        p5_score = scores.get("p5_score")

        if ablation == "validity_only":
            pred_p4 = (1.0 - s_valid) > threshold_p4
            pred_p5 = (1.0 - s_valid) > threshold_p5
        elif ablation == "sensitivity_only":
            pred_p4 = (1.0 - s_sens) > threshold_p4
            pred_p5 = (1.0 - s_sens) > threshold_p5
        elif ablation == "no_counterfactual":
            ori_rate = r.get("original", {}).get("grounding_rate", 1.0)
            pred_p4 = (1.0 - ori_rate) > threshold_p4
            pred_p5 = (1.0 - ori_rate) > threshold_p5
        elif ablation == "hybrid_p4valid":
            # P4: use (1 - S_valid) — high-precision validity signal
            pred_p4 = (1.0 - s_valid) > threshold_p4
            # P5: keep full CTF p5_score
            if p5_score is not None:
                pred_p5 = p5_score > threshold_p5
            else:
                pred_p5 = (1.0 - s_sens) > threshold_p5
        else:
            # Full CTF v2: prefer per-pattern scores when available
            if p4_score is not None:
                pred_p4 = p4_score > threshold_p4
            else:
                pred_p4 = (1.0 - s_valid) > threshold_p4
            if p5_score is not None:
                pred_p5 = p5_score > threshold_p5
            else:
                pred_p5 = (1.0 - s_sens) > threshold_p5

        preds[(uid, model)] = {"P4": bool(pred_p4), "P5": bool(pred_p5)}

    return preds


# ──────────────────── Evaluation ────────────────────
def evaluate_pattern(
    gt: Dict[Tuple, Dict], preds: Dict[Tuple, Dict], pattern: str
) -> Dict[str, float]:
    """Evaluate a single pattern (P4 or P5) or combined (P4|P5)."""
    common_keys = set(gt.keys()) & set(preds.keys())
    if not common_keys:
        return {"precision": 0, "recall": 0, "f1": 0, "n_gt": 0, "n_pred": 0, "n": 0}

    if pattern == "P4|P5":
        # Combined: GT positive if P4 OR P5, Pred positive if P4 OR P5
        gt_labels = [int(gt[k]["P4"] or gt[k]["P5"]) for k in common_keys]
        pred_labels = [int(preds[k]["P4"] or preds[k]["P5"]) for k in common_keys]
    else:
        gt_labels = [int(gt[k][pattern]) for k in common_keys]
        pred_labels = [int(preds[k][pattern]) for k in common_keys]

    gt_pos = sum(gt_labels)
    pred_pos = sum(pred_labels)

    if gt_pos == 0 and pred_pos == 0:
        return {"precision": 0, "recall": 0, "f1": 0, "n_gt": 0, "n_pred": 0, "n": len(common_keys)}

    prec_arr, rec_arr, f1_arr, _ = precision_recall_fscore_support(
        gt_labels, pred_labels, labels=[1], zero_division=0
    )

    return {
        "precision": float(prec_arr[0]),
        "recall": float(rec_arr[0]),
        "f1": float(f1_arr[0]),
        "n_gt": gt_pos,
        "n_pred": pred_pos,
        "n": len(common_keys),
    }


def sweep_thresholds(
    ctf_results: List[Dict],
    gt: Dict[Tuple, Dict],
    pattern: str,
    ablation: str = None,
    n_points: int = 50,
) -> Tuple[float, Dict]:
    """Sweep threshold to find optimal F1 for a pattern."""
    best_f1 = 0
    best_threshold = 0.5
    best_metrics = {}

    for t in np.linspace(0.01, 0.99, n_points):
        if pattern == "P4":
            preds = ctf_to_pattern_predictions(ctf_results, threshold_p4=t, threshold_p5=0.5, ablation=ablation)
        else:
            preds = ctf_to_pattern_predictions(ctf_results, threshold_p4=0.5, threshold_p5=t, ablation=ablation)

        metrics = evaluate_pattern(gt, preds, pattern)
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_threshold = t
            best_metrics = metrics

    return best_threshold, best_metrics


def print_comparison_table(results: Dict[str, Dict[str, Dict]]):
    """Print a comparison table across methods."""
    print(f"\n{'='*85}")
    print(f"  {'Method':<30s} | {'Pattern':<8s} | {'Prec':>6s} | {'Rec':>6s} | {'F1':>6s} | {'GT+':>4s} | {'Pred+':>5s} | {'N':>4s}")
    print(f"  {'─'*85}")

    for method, patterns in results.items():
        for pat in ["P4", "P5", "P4|P5"]:
            if pat not in patterns:
                continue
            m = patterns[pat]
            print(f"  {method:<30s} | {pat:<8s} | {m['precision']:>6.4f} | {m['recall']:>6.4f} | {m['f1']:>6.4f} | {m['n_gt']:>4d} | {m['n_pred']:>5d} | {m['n']:>4d}")
        print(f"  {'─'*85}")

    print(f"{'='*85}\n")


# ──────────────────── Main ────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Evaluate CTF P4/P5 detection and compare with StepJudge"
    )
    parser.add_argument("--ctf_results", type=str, required=True,
                        help="Path to CTF evaluation results (step3_ctf_scores.json)")
    parser.add_argument("--stepjudge", type=str, default=None,
                        help="Path to StepJudge predictions for comparison")
    parser.add_argument("--ablation", type=str, default=None,
                        choices=["validity_only", "sensitivity_only", "no_counterfactual", "hybrid_p4valid"],
                        help="Ablation mode")
    parser.add_argument("--threshold_p4", type=float, default=0.5,
                        help="Threshold for P4 detection (default: 0.5)")
    parser.add_argument("--threshold_p5", type=float, default=0.5,
                        help="Threshold for P5 detection (default: 0.5)")
    parser.add_argument("--sweep", action="store_true",
                        help="Sweep thresholds to find optimal F1")
    parser.add_argument("--gt_from_ctf", action="store_true",
                        help="Use active_patterns from CTF results as GT (instead of adjudicated_annotations.json)")
    args = parser.parse_args()

    # Load CTF results first (needed if --gt_from_ctf)
    ctf_path = Path(args.ctf_results)
    print(f"Loading CTF results from: {ctf_path}")
    ctf_results = load_ctf_results(ctf_path)
    print(f"  Loaded {len(ctf_results)} CTF results")

    # Load GT
    if args.gt_from_ctf:
        print("Loading GT from CTF results (active_patterns)...")
        gt = load_gt_from_ctf_results(ctf_results)
    else:
        print("Loading GT from adjudicated_annotations.json...")
        gt = load_gt_patterns()
    n_p4 = sum(1 for v in gt.values() if v["P4"])
    n_p5 = sum(1 for v in gt.values() if v["P5"])
    print(f"  GT: {len(gt)} profiles, P4={n_p4}, P5={n_p5}")

    all_results = {}

    # ─── CTF Full (or with ablation) ───
    if args.sweep:
        print("\n[SWEEP] Finding optimal thresholds...")
        method_name = f"CTF ({args.ablation or 'full'}) sweep"
        all_results[method_name] = {}
        # Use best thresholds for P4 and P5 separately, then compute combined
        best_thresholds = {}
        for pat in ["P4", "P5"]:
            best_t, best_m = sweep_thresholds(ctf_results, gt, pat, ablation=args.ablation)
            all_results[method_name][pat] = best_m
            all_results[method_name][f"{pat}_threshold"] = best_t
            best_thresholds[pat] = best_t
            print(f"  {pat}: best_threshold={best_t:.3f}, F1={best_m['f1']:.3f}")
        # Compute P4|P5 Combined using the best thresholds
        ctf_preds_best = ctf_to_pattern_predictions(
            ctf_results, best_thresholds["P4"], best_thresholds["P5"], args.ablation
        )
        all_results[method_name]["P4|P5"] = evaluate_pattern(gt, ctf_preds_best, "P4|P5")
    else:
        method_name = f"CTF ({args.ablation or 'full'})"
        ctf_preds = ctf_to_pattern_predictions(
            ctf_results, args.threshold_p4, args.threshold_p5, args.ablation
        )
        all_results[method_name] = {
            "P4": evaluate_pattern(gt, ctf_preds, "P4"),
            "P5": evaluate_pattern(gt, ctf_preds, "P5"),
            "P4|P5": evaluate_pattern(gt, ctf_preds, "P4|P5"),
        }

    # ─── StepJudge Baseline ───
    if args.stepjudge:
        sj_path = Path(args.stepjudge)
        print(f"Loading StepJudge predictions from: {sj_path}")
        sj_preds = load_stepjudge_predictions(sj_path)
        print(f"  Loaded {len(sj_preds)} predictions")
        all_results["StepJudge Baseline"] = {
            "P4": evaluate_pattern(gt, sj_preds, "P4"),
            "P5": evaluate_pattern(gt, sj_preds, "P5"),
            "P4|P5": evaluate_pattern(gt, sj_preds, "P4|P5"),
        }

    # ─── Print Results ───
    print_comparison_table(all_results)

    # ─── Summary ───
    for method, patterns in all_results.items():
        p4_f1 = patterns["P4"]["f1"]
        p5_f1 = patterns["P5"]["f1"]
        combined_f1 = patterns.get("P4|P5", {}).get("f1", 0)
        macro_f1 = (p4_f1 + p5_f1) / 2
        print(f"  {method}: P4_F1={p4_f1:.3f}, P5_F1={p5_f1:.3f}, P4|P5_F1={combined_f1:.3f}, Macro_F1={macro_f1:.3f}")


if __name__ == "__main__":
    main()
