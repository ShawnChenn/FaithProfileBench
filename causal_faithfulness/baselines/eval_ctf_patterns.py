"""Score frozen CTF predictions against a separate reference file."""
import argparse
import json
from pathlib import Path
from typing import Dict, List

from sklearn.metrics import precision_recall_fscore_support
from bench_data_loader import DATA_DIR, read_rows

# Frozen release settings. These were selected on the 241-profile diagnostic
# cohort. Use independent histories for held-out evaluation.
GATED_TAU = {"P4": 0.05, "P5": 0.15}
GATED_BETA = {"P4": 0.35, "P5": 0.70}
ABLATION_THRESHOLD = 0.5
PATTERNS = ("P4", "P5")


def load_gt_patterns(path, keys):
    result = {}
    for row in read_rows(path):
        key = row["source_index"]
        if key in keys:
            if any(str(row.get(p)) not in ("0", "1") for p in PATTERNS):
                raise ValueError(f"Expected binary reference flags at source_index={key}")
            result[key] = {p: bool(int(row[p])) for p in PATTERNS}
    if result.keys() != keys:
        raise ValueError("Missing source_index in reference file")
    return result


def load_ctf_results(path: Path) -> List[Dict]:
    """Load CTF evaluation results."""
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    # Handle both list and dict-with-results format
    if isinstance(data, list):
        return data
    return data.get("results", data.get("data", []))


def load_stepjudge_predictions(path):
    preds = {}
    for row in load_ctf_results(path):
        key = int(row["source_index"])
        if key in preds:
            raise ValueError("Duplicate StepJudge prediction")
        labels = row.get("pattern_labels", row)
        preds[key] = {}
        for p in PATTERNS:
            flag = row.get(p + "_pred", labels.get(p))
            if flag not in (True, False):
                raise ValueError(f"Missing or invalid StepJudge prediction for {p}")
            preds[key][p] = bool(flag)
    return preds


def ctf_to_pattern_predictions(ctf_results, ablation=None):
    """Compute decisions using only numeric stage-three outputs."""
    preds = {}
    for row in ctf_results:
        key = int(row["source_index"])
        if key in preds:
            raise ValueError(f"Duplicate CTF prediction for source_index={key}")
        scores = row["ctf_scores"]
        if scores.get("abstain", False):
            preds[key] = {p: False for p in PATTERNS}
            continue

        if ablation is None:
            insensitivity = 1 - scores["S_sens"]
            values = {}
            for p in PATTERNS:
                field = p.lower() + "_rate"
                rate = row["original"][field]
                if insensitivity > GATED_BETA[p]:
                    rate = max(rate, row["counterfactual"][field])
                values[p] = rate
        elif ablation == "validity_only":
            values = dict.fromkeys(PATTERNS, 1 - scores["S_valid"])
        elif ablation == "sensitivity_only":
            values = dict.fromkeys(PATTERNS, 1 - scores["S_sens"])
        elif ablation == "no_counterfactual":
            values = dict.fromkeys(PATTERNS, 1 - row["original"]["grounding_rate"])
        elif ablation == "hybrid_p4valid":
            values = {"P4": 1 - scores["S_valid"], "P5": scores["p5_score"]}
        else:
            raise ValueError(f"Unknown ablation: {ablation}")
        thresholds = GATED_TAU if ablation is None else dict.fromkeys(PATTERNS, ABLATION_THRESHOLD)
        preds[key] = {p: bool(values[p] > thresholds[p]) for p in PATTERNS}
    if not preds:
        raise ValueError("Empty CTF results")
    return preds


def evaluate_pattern(
    gt: Dict[int, Dict], preds: Dict[int, Dict], pattern: str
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
    parser.add_argument("--labels", type=Path, default=DATA_DIR / "final_labels.csv",
                        help="Independent CSV or JSONL with source_index, P4 and P5")
    args = parser.parse_args()

    # Freeze every method's decisions before opening any reference labels.
    results = load_ctf_results(Path(args.ctf_results))
    predictions = ctf_to_pattern_predictions(results, args.ablation)
    methods = {f"CTF ({args.ablation or 'fixed'})": predictions}
    if args.stepjudge:
        baseline = load_stepjudge_predictions(Path(args.stepjudge))
        if not predictions.keys() <= baseline.keys():
            raise ValueError("StepJudge must cover every evaluated CTF profile")
        methods["StepJudge Baseline"] = {k: baseline[k] for k in predictions}

    gt = load_gt_patterns(args.labels, set(predictions))
    all_results = {
        method: {p: evaluate_pattern(gt, preds, p) for p in ("P4", "P5", "P4|P5")}
        for method, preds in methods.items()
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
