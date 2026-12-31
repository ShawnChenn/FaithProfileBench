"""Evaluate alignscore on FaithProfile release JSONL. Use --dry_run for a data-only check."""

import json
import os
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
from sklearn.metrics import cohen_kappa_score, accuracy_score, f1_score, classification_report

# ──────────────────── Project paths ────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent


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
    from bench_data_loader import GT_FILE, load_benchmark_data
    parser.add_argument("--gt_file", "--judged_file", default=str(GT_FILE), help="FaithProfile release JSONL")
    parser.add_argument("--output_dir", type=str, default=str(SCRIPT_DIR))
    parser.add_argument("--ckpt_path", type=str, required=True,
                        help="Path to AlignScore checkpoint (e.g. AlignScore-large.ckpt)")
    parser.add_argument("--model", type=str, default="roberta-large",
                        choices=["roberta-base", "roberta-large"],
                        help="AlignScore backbone model")
    parser.add_argument("--evaluation_mode", type=str, default="nli_sp",
                        choices=["nli", "nli_sp", "bin", "bin_sp"],
                        help="AlignScore evaluation mode")
    parser.add_argument("--threshold", type=float, default=0.60,
                        help="AlignScore threshold: >= threshold → faithful, < → unfaithful")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--max_context_len", type=int, default=2048,
                        help="Max character length for interaction history (truncate if longer)")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Max samples per dataset (stratified sampling with seed=42)")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    # ── 1. Load data (profile + history + GT from release JSONL) ──
    records = load_benchmark_data(gt_file=args.gt_file, lenient=not args.strict, max_per_dataset=args.max_samples)
    if args.dry_run:
        return

    # ── 2. Prepare (context, claim) pairs grouped by dataset ──
    predictions = []
    ds_data = defaultdict(lambda: {"contexts": [], "claims": [], "gt": [], "records": []})
    skipped_no_history = 0

    for rec in records:
        user_id = rec["user_id"]
        dataset = rec["dataset"]
        profile = rec.get("profile", "")
        history_str = rec.get("history", "")

        if not profile or not history_str:
            skipped_no_history += 1
            continue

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
    from alignscore import AlignScore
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
        predictions.extend({"source_index": row["source_index"], "pred_label": int(pred)}
                           for row, pred in zip(ds_data[ds]["records"], preds, strict=True))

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
        "results": predictions,
        "metadata": {
            "model": args.model,
            "ckpt_path": args.ckpt_path,
            "evaluation_mode": args.evaluation_mode,
            "threshold": args.threshold,
            "max_context_len": args.max_context_len,
            "gt_file": args.gt_file,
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
