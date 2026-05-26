#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step-Judge Incremental Runner

Runs Step-Judge ONLY on new items not yet predicted, then merges with existing results.

Usage:
  python step_judge_incremental.py --input stepjudge_preds_v3.json --concurrency 5

This will:
  1. Load existing predictions from --input
  2. Sample new data (without model restriction) and find items not yet predicted
  3. Run Step-Judge only on new items
  4. Merge and save to the same file (or --output if specified)
"""

import json
import sys
import argparse
from pathlib import Path
from collections import Counter

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(SCRIPT_DIR))

from bench_data_loader import load_benchmark_data
from step_judge_baseline import run_step_judge, DEFAULT_MODEL


def main():
    parser = argparse.ArgumentParser(description="Step-Judge Incremental Runner")
    parser.add_argument("--input", type=str, required=True,
                        help="Existing predictions JSON to merge with")
    parser.add_argument("--output", type=str, default=None,
                        help="Output path (default: same as input)")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--datasets", type=str, nargs="+", default=["TripAdvisor", "Yelp2019"])
    parser.add_argument("--total_samples", type=int, default=200)
    parser.add_argument("--pattern_balanced", action="store_true", default=True)
    parser.add_argument("--profiling_models", type=str, nargs="+", default=None,
                        help="Filter to specific profiling models (None = all models)")
    parser.add_argument("--dry_run", action="store_true",
                        help="Show what would be done without running")
    args = parser.parse_args()

    # Resolve paths
    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = (PROJECT_ROOT / input_path).resolve()
    
    output_path = Path(args.output) if args.output else input_path
    if not output_path.is_absolute():
        output_path = (PROJECT_ROOT / output_path).resolve()

    # 1. Load existing predictions
    print(f"[1] Loading existing predictions from: {input_path}")
    if not input_path.exists():
        print(f"    ERROR: File not found: {input_path}")
        return
    
    with input_path.open("r", encoding="utf-8") as f:
        existing_data = json.load(f)
    
    existing_results = existing_data.get("results", [])
    existing_keys = set((r["user_id"], r["profiling_model"]) for r in existing_results)
    print(f"    Existing predictions: {len(existing_results)}")
    existing_models = Counter(r["profiling_model"] for r in existing_results)
    print(f"    Models: {dict(existing_models)}")

    # 2. Load new sample (potentially with more models)
    print(f"\n[2] Loading new sample (total_samples={args.total_samples}, pattern_balanced={args.pattern_balanced})")
    records = load_benchmark_data(
        lenient=True, max_per_dataset=None, seed=42,
        datasets=args.datasets,
        total_samples=args.total_samples,
        pattern_balanced=args.pattern_balanced,
        profiling_models=args.profiling_models,
    )
    
    new_sample_keys = set((r["user_id"], r["profiling_model"]) for r in records)
    print(f"    New sample size: {len(records)}")

    # 3. Find items to add (in new sample but not in existing)
    new_records = [r for r in records if (r["user_id"], r["profiling_model"]) not in existing_keys]
    print(f"\n[3] Items to add (new, need StepJudge): {len(new_records)}")
    
    if new_records:
        new_models = Counter(r["profiling_model"] for r in new_records)
        print(f"    New models: {dict(new_models)}")
        print("    Pattern coverage in new items:")
        for p in ["P1", "P2", "P3", "P4", "P5"]:
            cnt = sum(1 for r in new_records if r.get("gt_patterns", {}).get(p))
            print(f"      {p}: {cnt}")

    # 4. Find items to keep (in existing AND in new sample)
    keep_results = [r for r in existing_results if (r["user_id"], r["profiling_model"]) in new_sample_keys]
    drop_count = len(existing_results) - len(keep_results)
    print(f"\n[4] Items to keep from existing: {len(keep_results)}")
    print(f"    Items to drop (not in new sample): {drop_count}")

    if args.dry_run:
        print("\n[DRY RUN] Would run StepJudge on new items and merge. Exiting.")
        return

    # Check for existing temp file (resume support)
    temp_output = output_path.parent / f"_temp_{output_path.name}"
    if temp_output.exists():
        print(f"\n[RESUME] Found temp file: {temp_output}")
        with temp_output.open("r", encoding="utf-8") as f:
            temp_data = json.load(f)
        temp_results = temp_data.get("results", [])
        temp_keys = set((r["user_id"], r["profiling_model"]) for r in temp_results)
        print(f"    Already completed: {len(temp_results)}")
        
        # Filter out already-completed items from new_records
        new_records = [r for r in new_records if (r["user_id"], r["profiling_model"]) not in temp_keys]
        print(f"    Remaining to process: {len(new_records)}")
    else:
        temp_results = []

    if not new_records:
        print("\n[INFO] No new items to process. Saving merged results...")
        # Just save the filtered existing results
        merged_data = {
            "metadata": {
                "model": args.model,
                "method": "step_judge",
                "lenient_aggregation": True,
                "n_completed": len(keep_results),
            },
            "results": keep_results,
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(merged_data, f, ensure_ascii=False, indent=2)
        print(f"    Saved: {output_path}")
        return

    # 5. Run Step-Judge on new items only
    print(f"\n[5] Running Step-Judge on {len(new_records)} new items...")
    
    evaluated, predictions = run_step_judge(
        new_records, model=args.model, concurrency=args.concurrency,
        lenient=True, output_path=temp_output, oneshot=True,
    )

    # 6. Load temp results and merge (temp file now contains ONLY items from this run)
    print(f"\n[6] Merging results...")
    if temp_output.exists():
        with temp_output.open("r", encoding="utf-8") as f:
            new_data = json.load(f)
        just_run_results = new_data.get("results", [])
        # Clean up temp file
        temp_output.unlink()
    else:
        just_run_results = []
        print("    WARNING: Temp output file not found, using empty just_run_results")
    
    # Combine: temp_results (from resume) + just_run_results (from this run)
    new_results = temp_results + just_run_results

    # Merge: keep_results + new_results
    merged_results = keep_results + new_results
    print(f"    Merged total: {len(merged_results)} ({len(keep_results)} kept + {len(temp_results)} resumed + {len(just_run_results)} new)")

    # 7. Save merged results
    merged_data = {
        "metadata": {
            "model": args.model,
            "method": "step_judge",
            "lenient_aggregation": True,
            "n_completed": len(merged_results),
            "merge_info": {
                "kept_from_existing": len(keep_results),
                "newly_predicted": len(new_results),
            }
        },
        "results": merged_results,
    }
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(merged_data, f, ensure_ascii=False, indent=2)
    print(f"\n[DONE] Saved: {output_path}")

    # Quick stats on merged data
    print(f"\n{'='*60}")
    print(f"  Merged Results Summary (N={len(merged_results)})")
    print(f"{'='*60}")
    merged_models = Counter(r["profiling_model"] for r in merged_results)
    print(f"  Models: {dict(merged_models)}")
    
    # Pattern stats
    print("  Pattern coverage:")
    for p in ["P1", "P2", "P3", "P4", "P5"]:
        # pattern_labels is pred, we want gt
        # For kept items, we have gt stored during original run
        # For new items, it's in gt_patterns (but not saved in results)
        # Actually results don't store GT patterns directly, need to re-check
        cnt = sum(1 for r in merged_results if r.get("pattern_labels", {}).get(p))
        print(f"    {p}: {cnt} (predicted)")


if __name__ == "__main__":
    main()
