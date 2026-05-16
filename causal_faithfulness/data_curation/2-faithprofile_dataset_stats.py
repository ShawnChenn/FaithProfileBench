#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Parse LLM-as-a-Judge faithfulness results.
"""

import json
import argparse
from pathlib import Path
from collections import Counter, defaultdict

DIMENSIONS = [
    "D1_preference_hallucination",
    "D2_direct_contradiction",
    "D3_temporal_inconsistency",
    "D4_behavioral_exaggeration",
    "D5_stereotypical_bias",
]


def parse_judgements(input_path: str):
    with open(input_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    # Support both formats: plain list or {"metadata": ..., "results": [...]}
    if isinstance(raw, list):
        data = raw
    elif isinstance(raw, dict) and "results" in raw:
        data = raw["results"]
    else:
        raise ValueError(f"Unexpected JSON structure in {input_path}")

    active_dims = DIMENSIONS

    stats = {
        "total": 0,
        "faithful": 0,
        "unfaithful": 0,
        "borderline": 0,
        "parse_error": 0,
    }
    dim_fail_counts = Counter()  # how many unfaithful users fail each dimension
    user_labels = []
    unfaithful_records = []  # full original records labelled unfaithful
    faithful_records = []    # full original records labelled faithful

    for record in data:
        user_id = record["user_id"]
        judge = record.get("judge_output", {})

        if judge.get("parse_error"):
            stats["parse_error"] += 1
            continue

        stats["total"] += 1

        failed_dims = []
        all_ge_4 = True
        for dim in active_dims:
            dim_data = judge.get(dim, {})
            score = dim_data.get("score") if isinstance(dim_data, dict) else None
            if isinstance(score, (int, float)) and score < 4:
                failed_dims.append(dim)
            if not (isinstance(score, (int, float)) and score >= 4):
                all_ge_4 = False

        if len(failed_dims) >= 2:
            label = "unfaithful"
            stats["unfaithful"] += 1
            unfaithful_records.append(record)
            for dim in failed_dims:
                dim_fail_counts[dim] += 1
        elif all_ge_4:
            label = "faithful"
            stats["faithful"] += 1
            faithful_records.append(record)
        else:
            label = "borderline"
            stats["borderline"] += 1

        user_labels.append({
            "user_id": user_id,
            "label": label,
            "fine_grained_labels": failed_dims,
        })

    return stats, dim_fail_counts, user_labels, active_dims, unfaithful_records, faithful_records


def print_report(input_path: str, stats: dict, dim_fail_counts: Counter, active_dims: list):
    name = Path(input_path).stem
    total = stats["total"]

    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")
    print(f"  Total users evaluated : {total}")
    print(f"  Parse errors (skipped): {stats['parse_error']}")
    print(f"  Unfaithful             : {stats['unfaithful']}  ({stats['unfaithful']/total*100:.1f}%)" if total else "")
    print(f"  Faithful               : {stats['faithful']}  ({stats['faithful']/total*100:.1f}%)" if total else "")
    print(f"  Borderline             : {stats['borderline']}  ({stats['borderline']/total*100:.1f}%)" if total else "")

    print(f"\n  Per-dimension failure breakdown among unfaithful (score < 4):")
    uf = stats["unfaithful"]
    for dim in active_dims:
        cnt = dim_fail_counts.get(dim, 0)
        pct = cnt / uf * 100 if uf else 0
        print(f"    {dim}: {cnt}  ({pct:.1f}% of unfaithful)")


def compare_two_files(path_a: str, path_b: str):
    """Compare binary & fine-grained labels between two judge result files."""
    stats_a, dim_a, labels_a, active_dims, _, _ = parse_judgements(path_a)
    stats_b, dim_b, labels_b, _, _, _ = parse_judgements(path_b)

    # Print individual reports first
    print_report(path_a, stats_a, dim_a, active_dims)
    print_report(path_b, stats_b, dim_b, active_dims)

    # Build user_id -> label dict
    map_a = {r["user_id"]: r for r in labels_a}
    map_b = {r["user_id"]: r for r in labels_b}

    common_ids = sorted(set(map_a.keys()) & set(map_b.keys()))
    only_a = set(map_a.keys()) - set(map_b.keys())
    only_b = set(map_b.keys()) - set(map_a.keys())

    # Counters
    both_unfaithful = 0
    both_faithful = 0
    disagree_binary = 0  # one says faithful, other says unfaithful
    fine_exact_match = 0  # among both-unfaithful, fine-grained dims exactly match
    fine_mismatch = 0

    # Per-dimension agreement stats (among common users)
    dim_both_fail = Counter()    # both flag this dim
    dim_only_a_fail = Counter()  # only file A flags
    dim_only_b_fail = Counter()  # only file B flags

    disagree_details = []

    for uid in common_ids:
        la = map_a[uid]["label"]
        lb = map_b[uid]["label"]
        fa = set(map_a[uid]["fine_grained_labels"])
        fb = set(map_b[uid]["fine_grained_labels"])

        if la == "unfaithful" and lb == "unfaithful":
            both_unfaithful += 1
            if fa == fb:
                fine_exact_match += 1
            else:
                fine_mismatch += 1
        elif la == "faithful" and lb == "faithful":
            both_faithful += 1
        else:
            disagree_binary += 1
            disagree_details.append({
                "user_id": uid,
                "file_a": la, "dims_a": sorted(fa),
                "file_b": lb, "dims_b": sorted(fb),
            })

        # Per-dimension
        for dim in active_dims:
            in_a = dim in fa
            in_b = dim in fb
            if in_a and in_b:
                dim_both_fail[dim] += 1
            elif in_a and not in_b:
                dim_only_a_fail[dim] += 1
            elif not in_a and in_b:
                dim_only_b_fail[dim] += 1

    n = len(common_ids)
    name_a = Path(path_a).stem
    name_b = Path(path_b).stem

    print(f"\n{'='*60}")
    print(f"  COMPARISON")
    print(f"{'='*60}")
    print(f"  File A: {name_a}")
    print(f"  File B: {name_b}")
    print(f"  Common users: {n}  |  Only in A: {len(only_a)}  |  Only in B: {len(only_b)}")

    print(f"\n  --- Binary label agreement ---")
    print(f"  Both unfaithful : {both_unfaithful}  ({both_unfaithful/n*100:.1f}%)" if n else "")
    print(f"  Both faithful   : {both_faithful}  ({both_faithful/n*100:.1f}%)" if n else "")
    print(f"  Disagree        : {disagree_binary}  ({disagree_binary/n*100:.1f}%)" if n else "")
    agreement = (both_unfaithful + both_faithful) / n * 100 if n else 0
    print(f"  Binary agreement: {agreement:.1f}%")

    print(f"\n  --- Fine-grained consistency (among {both_unfaithful} both-unfaithful) ---")
    if both_unfaithful:
        print(f"  Exact dim match : {fine_exact_match}  ({fine_exact_match/both_unfaithful*100:.1f}%)")
        print(f"  Dim mismatch    : {fine_mismatch}  ({fine_mismatch/both_unfaithful*100:.1f}%)")

    print(f"\n  --- Per-dimension agreement (all {n} common users) ---")
    print(f"  {'Dimension':<35s} {'Both':>5s}  {'OnlyA':>5s}  {'OnlyB':>5s}  {'Agree%':>7s}")
    for dim in active_dims:
        b = dim_both_fail[dim]
        a_only = dim_only_a_fail[dim]
        b_only = dim_only_b_fail[dim]
        # agreement = both_fail + both_pass
        both_pass = n - b - a_only - b_only
        agree_pct = (b + both_pass) / n * 100 if n else 0
        print(f"    {dim:<33s} {b:>5d}  {a_only:>5d}  {b_only:>5d}  {agree_pct:>6.1f}%")

    if disagree_details and len(disagree_details) <= 20:
        print(f"\n  --- Disagreement details (first 20) ---")
        for d in disagree_details[:20]:
            print(f"    user {d['user_id']}: A={d['file_a']} {d['dims_a']}  B={d['file_b']} {d['dims_b']}")


def main():
    parser = argparse.ArgumentParser(description="Compare faithfulness judgements from two judge files")
    parser.add_argument("--inputs", type=str, nargs="+", required=True,
                        help="One or two judgement JSON files (2 for comparison mode)")
    parser.add_argument("--save", action="store_true",
                        help="Save per-user labels/comparison to JSON")
    args = parser.parse_args()

    for p in args.inputs:
        if not Path(p).exists():
            print(f"[error] File not found: {p}")
            return

    if len(args.inputs) == 2:
        path_a, path_b = args.inputs
        compare_two_files(path_a, path_b)

        if args.save:
            _, _, labels_a, _, _, _ = parse_judgements(path_a)
            _, _, labels_b, _, _, _ = parse_judgements(path_b)
            map_a = {r["user_id"]: r for r in labels_a}
            map_b = {r["user_id"]: r for r in labels_b}
            common_ids = sorted(set(map_a.keys()) & set(map_b.keys()))
            comparison = []
            for uid in common_ids:
                ra, rb = map_a[uid], map_b[uid]
                comparison.append({
                    "user_id": uid,
                    "label_a": ra["label"],
                    "label_b": rb["label"],
                    "binary_agree": ra["label"] == rb["label"],
                    "dims_a": ra["fine_grained_labels"],
                    "dims_b": rb["fine_grained_labels"],
                    "dims_agree": set(ra["fine_grained_labels"]) == set(rb["fine_grained_labels"]),
                })
            out_path = "faithfulness_comparison.json"
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(comparison, f, ensure_ascii=False, indent=2, default=str)
            print(f"\n  Comparison saved to: {out_path}")
    else:
        for input_path in args.inputs:
            stats, dim_fail_counts, user_labels, active_dims, unfaithful_records, faithful_records = parse_judgements(input_path)
            print_report(input_path, stats, dim_fail_counts, active_dims)

            if args.save:
                stem = Path(input_path).stem
                parent = Path(input_path).parent

                # Save per-user labels
                labels_path = str(parent / f"{stem}_labels.json")
                with open(labels_path, "w", encoding="utf-8") as f:
                    json.dump(user_labels, f, ensure_ascii=False, indent=2)
                print(f"\n  Labels saved to: {labels_path}")

                # Save unfaithful records
                unfaithful_path = str(parent / f"{stem}_unfaithful.json")
                with open(unfaithful_path, "w", encoding="utf-8") as f:
                    json.dump(unfaithful_records, f, ensure_ascii=False, indent=2)
                print(f"  Unfaithful records ({len(unfaithful_records)}) saved to: {unfaithful_path}")

                # Save faithful records
                faithful_path = str(parent / f"{stem}_faithful.json")
                with open(faithful_path, "w", encoding="utf-8") as f:
                    json.dump(faithful_records, f, ensure_ascii=False, indent=2)
                print(f"  Faithful records ({len(faithful_records)}) saved to: {faithful_path}")


if __name__ == "__main__":
    main()
