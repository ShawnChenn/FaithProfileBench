"""Evaluate spirit on FaithProfile release JSONL. Use --dry_run for a data-only check."""

import json
import os
import re
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
from sklearn.metrics import cohen_kappa_score, accuracy_score, f1_score, classification_report

# ──────────────────── Project paths ────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent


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

    import torch
    # Reserve space for the profile before clipping the oldest history tokens.
    target = tokenizer(target_text, add_special_tokens=False)["input_ids"]
    if not target or len(target) >= max_length:
        raise ValueError("Increase --max_length to fit the profile and its context")
    if context.strip():
        prefix = tokenizer(context + (tokenizer.eos_token or "\n"))["input_ids"]
    else:
        prefix = [] if tokenizer.bos_token_id is None else [tokenizer.bos_token_id]
    prefix = prefix[-(max_length - len(target)):]
    target_start = len(prefix)
    input_ids = torch.tensor(prefix + target, device=device)
    inputs = {"input_ids": input_ids.unsqueeze(0)}
    seq_len = len(input_ids)

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits  # (1, seq_len, vocab_size)

    log_probs = []
    for i in range(max(target_start - 1, 0), seq_len - 1):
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
    from bench_data_loader import GT_FILE, load_benchmark_data
    parser.add_argument("--gt_file", "--judged_file", default=str(GT_FILE), help="FaithProfile release JSONL")
    parser.add_argument("--output_dir", type=str, default=str(SCRIPT_DIR),
                        help="Output directory")
    parser.add_argument("--threshold", type=float, default=15.0,
                        help="PPL threshold: below = faithful, above = unfaithful")
    parser.add_argument("--max_length", type=int, default=4096,
                        help="Max token length for model input")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Max samples per dataset (stratified sampling with seed=42)")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()



    # ── 1. Load data (profile + history + GT from release JSONL) ──
    records = load_benchmark_data(gt_file=args.gt_file, lenient=not args.strict, max_per_dataset=args.max_samples)
    if args.dry_run:
        return
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── 2. Load model ──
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
        history_str = rec.get("history", "")

        if not profile or not history_str:
            skipped_no_history += 1
            continue

        # Compute PPL(P|S) and PPL(P)
        ppl_cond = calculate_perplexity(model, tokenizer, history_str, profile, device, args.max_length)
        ppl_uncond = calculate_perplexity(model, tokenizer, "", profile, device, args.max_length)
        ppl_delta = ppl_uncond - ppl_cond

        # Predict: PPL < threshold → faithful (1), else unfaithful (0)
        pred_label = 1 if ppl_cond < args.threshold else 0

        gt_labels.append(gt_label)
        pred_labels.append(pred_label)

        results.append({
            "source_index": rec["source_index"],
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
            "gt_file": args.gt_file,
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
