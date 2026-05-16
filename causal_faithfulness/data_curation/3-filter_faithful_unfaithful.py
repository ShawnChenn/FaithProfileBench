#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Filter faithful / unfaithful profiles from judge result files.

Given one or more judgement JSON files **or a folder** containing them,
read each file, classify every user as faithful or unfaithful (based on
6 dimension scores, score < 4 = unfaithful), and save ONE total faithful file and ONE
total unfaithful file aggregating all inputs.

Each output entry includes:
  - user_id
  - profiling_model   (extracted from metadata.profile_generator_model)
  - profile           (the generated profile text)
  - source_file       (which input file this record came from)
  - failed_dims       (unfaithful only)

Usage:
  # Pass individual files
  python 3-filter_faithful_unfaithful.py --inputs file1.json file2.json [--outdir ./output]

  # Pass a folder (scans all *.json inside)
  python 3-filter_faithful_unfaithful.py --inputs gpt41_judge_Amazon_results/ [--outdir ./output]
"""

import json
import re
import argparse
from pathlib import Path

DIMENSIONS = [
    "D1_preference_hallucination",
    "D2_direct_contradiction",
    "D3_temporal_inconsistency",
    "D4_behavioral_exaggeration",
    "D5_temporal_order_omission",
    "D6_stereotypical_bias",
]


def extract_model_from_filename(filename: str) -> str:
    """
    Extract profiling model name from judge result filename.

    Supported patterns:
      faithfulness_judgements_amazon_profiles_review+history_gpt4.1_narrative.json  -> gpt4.1
      faithfulness_judgements_amazon_profiles_review+history_gpto4mini_v2.json      -> gpto4mini
      faithfulness_judgements_amazon_profiles_review+history_mistral.json           -> mistral
      faithfulness_judgements_amazon_profiles_review+history_qwen3_8b_v2_cleaned.json -> qwen3_8b
      amazon_faithfulness_judgements_gpt4.1.json                                   -> gpt4.1
    """
    stem = Path(filename).stem  # strip .json

    # Pattern 1: ..._review+history_<model>[_suffix].json
    m = re.search(r'review\+history_([^_]+)', stem)
    if m:
        return m.group(1)

    # Pattern 2: ..._judgements_<model>.json
    m = re.search(r'judgements_([^_]+)$', stem)
    if m:
        return m.group(1)

    return "unknown"


def load_judge_file(input_path: str):
    """Load judgement file. Returns (records, profiling_model)."""
    with open(input_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    # Try to get model from metadata first, fall back to filename
    filename = Path(input_path).name
    model_from_filename = extract_model_from_filename(filename)

    if isinstance(raw, list):
        return raw, model_from_filename
    elif isinstance(raw, dict) and "results" in raw:
        model = raw.get("metadata", {}).get("profile_generator_model", "")
        if not model or model == "unknown":
            model = model_from_filename
        return raw["results"], model
    else:
        raise ValueError(f"Unexpected JSON structure in {input_path}")


def filter_profiles(input_path: str):
    """
    Classify each user as faithful/unfaithful.

    Returns:
        faithful_list, unfaithful_list, stats
    """
    records, profiling_model = load_judge_file(input_path)
    source_name = Path(input_path).name

    faithful_list = []
    unfaithful_list = []
    parse_errors = 0

    for record in records:
        user_id = record["user_id"]
        judge = record.get("judge_output", {})

        if judge.get("parse_error"):
            parse_errors += 1
            continue

        # Determine failed dimensions
        failed_dims = []
        for dim in DIMENSIONS:
            dim_data = judge.get(dim, {})
            score = dim_data.get("score") if isinstance(dim_data, dict) else None
            if isinstance(score, (int, float)) and score < 4:
                failed_dims.append(dim)

        entry = {
            "user_id": user_id,
            "profiling_model": profiling_model,
            "profile": record.get("profile", ""),
            "source_file": source_name,
        }

        if failed_dims:
            entry["failed_dims"] = failed_dims
            unfaithful_list.append(entry)
        else:
            faithful_list.append(entry)

    stats = {
        "file": source_name,
        "profiling_model": profiling_model,
        "total": len(faithful_list) + len(unfaithful_list),
        "faithful": len(faithful_list),
        "unfaithful": len(unfaithful_list),
        "parse_errors": parse_errors,
    }
    return faithful_list, unfaithful_list, stats


def resolve_inputs(raw_inputs):
    """Expand folders to all *.json files inside; keep plain files as-is."""
    files = []
    for item in raw_inputs:
        p = Path(item)
        if p.is_dir():
            found = sorted(p.glob("*.json"))
            if not found:
                print(f"[warn] No .json files found in directory: {item}")
            files.extend(found)
        elif p.is_file():
            files.append(p)
        else:
            print(f"[error] Not a file or directory: {item}")
    return files


def main():
    parser = argparse.ArgumentParser(
        description="Filter faithful/unfaithful profiles from judge result files"
    )
    parser.add_argument("--inputs", type=str, nargs="+", required=True,
                        help="One or more judgement JSON files, or a folder containing them")
    parser.add_argument("--outdir", type=str, default=".",
                        help="Output directory (default: current directory)")
    parser.add_argument("--prefix", type=str, default="all",
                        help="Output filename prefix (default: 'all')")
    args = parser.parse_args()

    json_files = resolve_inputs(args.inputs)
    if not json_files:
        print("[error] No valid JSON files to process.")
        return

    print(f"Found {len(json_files)} JSON file(s) to process.\n")

    all_faithful = []
    all_unfaithful = []
    all_stats = []

    for p in json_files:
        input_path = str(p)
        faithful, unfaithful, stats = filter_profiles(input_path)
        all_faithful.extend(faithful)
        all_unfaithful.extend(unfaithful)
        all_stats.append(stats)

        # Print per-file summary
        total = stats["total"]
        print(f"  [{stats['profiling_model']}] {stats['file']}")
        print(f"    Total: {total}, Parse errors: {stats['parse_errors']}")
        if total:
            print(f"    Faithful: {stats['faithful']} ({stats['faithful']/total*100:.1f}%)"
                  f"  Unfaithful: {stats['unfaithful']} ({stats['unfaithful']/total*100:.1f}%)")

    # Save one total faithful file and one total unfaithful file
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    faithful_path = out_dir / f"{args.prefix}_faithful.json"
    unfaithful_path = out_dir / f"{args.prefix}_unfaithful.json"

    with open(faithful_path, "w", encoding="utf-8") as f:
        json.dump(all_faithful, f, ensure_ascii=False, indent=2)

    with open(unfaithful_path, "w", encoding="utf-8") as f:
        json.dump(all_unfaithful, f, ensure_ascii=False, indent=2)

    # Print overall summary
    total_all = len(all_faithful) + len(all_unfaithful)
    print(f"\n{'='*60}")
    print(f"  OVERALL SUMMARY ({len(json_files)} files)")
    print(f"{'='*60}")
    print(f"  Total users  : {total_all}")
    print(f"  Faithful     : {len(all_faithful)} ({len(all_faithful)/total_all*100:.1f}%)" if total_all else "")
    print(f"  Unfaithful   : {len(all_unfaithful)} ({len(all_unfaithful)/total_all*100:.1f}%)" if total_all else "")
    print(f"\n  Saved: {faithful_path}")
    print(f"  Saved: {unfaithful_path}")


if __name__ == "__main__":
    main()
