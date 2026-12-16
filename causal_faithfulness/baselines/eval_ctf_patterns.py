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
from sklearn.metrics import precision_recall_fscore_support

# ── Paths ──
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
from bench_data_loader import GT_FILE, read_rows

PATTERN_MAP = {
    "P4": "pattern_4_temporal_event_distortion",
    "P5": "pattern_5_unsupported_temporal_evolution",
}


# ──────────────────── Data Loading ────────────────────
def profile_key(row):
    if "source_index" in row:
        return int(row["source_index"])
    return row["user_id"], row.get("profiling_model", row.get("original_profiling_model", ""))


def load_gt_patterns():
    return {r["source_index"]: {p: bool(r[p]) for p in ("P4", "P5")} for r in read_rows(GT_FILE)}


def load_gt_from_ctf_results(ctf_results: List[Dict]) -> Dict[object, Dict[str, bool]]:
    """Load GT P4/P5 labels from CTF results' active_patterns field."""
    gt = {}
    for r in ctf_results:
        active = r["active_patterns"]
        gt[profile_key(r)] = {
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


def load_stepjudge_predictions(path: Path) -> Dict[object, Dict]:
    """Load StepJudge predictions for comparison."""
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    preds = {}
    for r in data.get("results", []):
        # Support both P4_pred/P5_pred and pattern_labels.P4/P5 formats
        p4 = r.get("P4_pred", r.get("pattern_labels", {}).get("P4", False))
        p5 = r.get("P5_pred", r.get("pattern_labels", {}).get("P5", False))
        preds[profile_key(r)] = {"P4": p4, "P5": p5}
    return preds


# ──────────────────── CTF → Pattern Prediction ────────────────────
# Thresholds of the gated rule (the default). Each threshold pair was selected by
# 5-fold cross-validation on the 241 short-history evaluation profiles and should be
# re-selected once on a validation set before it is applied to other test data.
GATED_TAU = {"P4": 0.05, "P5": 0.15}     # r_k > tau_k
GATED_BETA = {"P4": 0.35, "P5": 0.70}    # counterfactual verdicts count only if 1 - S_sens > beta_k


def _gated_predictions(ctf_results, tau, beta):
    """Default rule: the share of claims labelled k on the original profile, raised to the
    larger of the two conditions only when the profile is insensitive to reversal."""
    preds = {}
    for r in ctf_results:
        scores = r.get("ctf_scores", {})
        if scores.get("abstain", False):
            preds[profile_key(r)] = {"P4": False, "P5": False}
            continue
        insensitive = 1.0 - scores.get("S_sens", 1.0)
        out = {}
        for k in ("P4", "P5"):
            rate = "p4_rate" if k == "P4" else "p5_rate"
            original = r.get("original", {}).get(rate, 0.0)
            counterfactual = r.get("counterfactual", {}).get(rate, 0.0)
            aggregated = max(original, counterfactual) if insensitive > beta[k] else original
            out[k] = bool(aggregated > tau[k])
        preds[profile_key(r)] = out
    return preds


def ctf_to_pattern_predictions(
    ctf_results: List[Dict],
    threshold_p4: float = 0.5,
    threshold_p5: float = 0.5,
    ablation: str = None,
    gated_tau: Dict[str, float] = None,
    gated_beta: Dict[str, float] = None,
) -> Dict[object, Dict[str, bool]]:
    """
    Convert CTF scores to binary P4/P5 predictions.

    Default (ablation=None), the gated rule: r_k^c is the share of condition c's
    temporal claims labelled k by the grounder; r_k = max(r_k^ori, r_k^cf) when
    1 - S_sens > beta_k and r_k^ori otherwise; a profile is predicted k when r_k > tau_k.

    Ablation modes (legacy scores, each compared with threshold_p4 / threshold_p5):
      - "validity_only": Only use S_valid for both patterns (no counterfactual)
      - "sensitivity_only": Only use S_sens for both patterns (no grounding)
      - "no_counterfactual": S_sens disabled, use only the original grounding rate
      - "hybrid_p4valid":  P4 uses (1-S_valid), P5 uses the share of claims labelled P5
    """
    if ablation is None:
        return _gated_predictions(ctf_results, gated_tau or GATED_TAU, gated_beta or GATED_BETA)
    preds = {}
    for r in ctf_results:
        scores = r.get("ctf_scores", {})

        if scores.get("abstain", False):
            preds[profile_key(r)] = {"P4": False, "P5": False}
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

        preds[profile_key(r)] = {"P4": bool(pred_p4), "P5": bool(pred_p5)}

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
    parser.add_argument("--gated_threshold_p4", type=float, default=GATED_TAU["P4"],
                        help="Default rule: r_P4 > this value predicts P4")
    parser.add_argument("--gated_threshold_p5", type=float, default=GATED_TAU["P5"],
                        help="Default rule: r_P5 > this value predicts P5")
    parser.add_argument("--gated_beta_p4", type=float, default=GATED_BETA["P4"],
                        help="Default rule: counterfactual P4 verdicts count only if 1 - S_sens exceeds this value")
    parser.add_argument("--gated_beta_p5", type=float, default=GATED_BETA["P5"],
                        help="Default rule: counterfactual P5 verdicts count only if 1 - S_sens exceeds this value")
    parser.add_argument("--sweep", action="store_true",
                        help="Sweep the thresholds of the selected rule to find the best F1 (use on validation data only)")
    parser.add_argument("--gt_from_ctf", action="store_true",
                        help="Use active_patterns from CTF results as GT (instead of faithprofile_1021.jsonl)")
    args = parser.parse_args()

    # Load CTF results first (needed if --gt_from_ctf)
    ctf_path = Path(args.ctf_results)
    print(f"Loading CTF results from: {ctf_path}")
    ctf_results = load_ctf_results(ctf_path)
    print(f"  Loaded {len(ctf_results)} CTF results")

    keys = set(map(profile_key, ctf_results))
    if not keys or len(keys) != len(ctf_results):
        raise ValueError("Empty CTF file or duplicate profile IDs")
    # Load GT
    if args.gt_from_ctf:
        print("Loading GT from CTF results (active_patterns)...")
        gt = load_gt_from_ctf_results(ctf_results)
    else:
        print("Loading GT from faithprofile_1021.jsonl...")
        gt = load_gt_patterns()
        if not keys.issubset(gt):
            raise ValueError("Missing source_index in release. For legacy pairs use --gt_from_ctf.")
        gt = {k: gt[k] for k in keys}
    n_p4 = sum(1 for v in gt.values() if v["P4"])
    n_p5 = sum(1 for v in gt.values() if v["P5"])
    print(f"  GT: {len(gt)} profiles, P4={n_p4}, P5={n_p5}")

    all_results = {}

    gated_tau = {"P4": args.gated_threshold_p4, "P5": args.gated_threshold_p5}
    gated_beta = {"P4": args.gated_beta_p4, "P5": args.gated_beta_p5}

    def predict(t4, t5):
        if args.ablation is None:
            return ctf_to_pattern_predictions(ctf_results, gated_tau={"P4": t4, "P5": t5}, gated_beta=gated_beta)
        return ctf_to_pattern_predictions(ctf_results, t4, t5, args.ablation)

    # ─── CTF (default rule, or with a legacy ablation) ───
    if args.sweep:
        print("\n[SWEEP] Finding optimal thresholds...")
        method_name = f"CTF ({args.ablation or 'default'} rule) sweep"
        all_results[method_name] = {}
        # Use best thresholds for P4 and P5 separately, then compute combined
        best_thresholds = {}
        for pat in ["P4", "P5"]:
            best_t, best_m = -1.0, None
            for t in np.linspace(0.01, 0.99, 50):
                m = evaluate_pattern(gt, predict(t, 0.5) if pat == "P4" else predict(0.5, t), pat)
                if best_m is None or m["f1"] > best_m["f1"]:
                    best_t, best_m = t, m
            all_results[method_name][pat] = best_m
            all_results[method_name][f"{pat}_threshold"] = best_t
            best_thresholds[pat] = best_t
            print(f"  {pat}: best_threshold={best_t:.3f}, F1={best_m['f1']:.3f}")
        # Compute P4|P5 Combined using the best thresholds
        ctf_preds_best = predict(best_thresholds["P4"], best_thresholds["P5"])
        all_results[method_name]["P4|P5"] = evaluate_pattern(gt, ctf_preds_best, "P4|P5")
    else:
        method_name = f"CTF ({args.ablation or 'default'} rule)"
        ctf_preds = predict(args.gated_threshold_p4 if args.ablation is None else args.threshold_p4,
                            args.gated_threshold_p5 if args.ablation is None else args.threshold_p5)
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
