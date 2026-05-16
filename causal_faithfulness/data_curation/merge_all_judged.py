#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Merge all judged JSON files (unfaithful + faithful) across datasets,
and add a "dataset" field to each record.
"""

import json
import os

# ── File → dataset mapping ───────────────────────────────────────────────────
FILE_DATASET_MAP = {
    # TripAdvisor
    "trip_round1_all_faithful_judged_unfaithful.json":   "TripAdvisor",
    "trip_round1_all_faithful_judged_faithful.json":     "TripAdvisor",
    "trip_round1_all_unfaithful_judged_unfaithful.json": "TripAdvisor",
    # Yelp
    "Yelp_round1_all_faithful_judged_unfaithful.json":   "Yelp2019",
    "Yelp_round1_all_faithful_judged_faithful.json":     "Yelp2019",
    "Yelp_round1_all_unfaithful_judged_unfaithful.json": "Yelp2019",
    # Amazon
    "Amazon_round1_faithful_judged_unfaithful.json":     "Amazon Movies&TV",
    "Amazon_round1_faithful_judged_faithful.json":       "Amazon Movies&TV",
    "Amazon_round1_unfaithful_judged_unfaithful.json":   "Amazon Movies&TV",
}

DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT = os.path.join(DIR, "merged_all_judged.json")


def main():
    merged = []
    for fname, dataset in FILE_DATASET_MAP.items():
        fpath = os.path.join(DIR, fname)
        if not os.path.exists(fpath):
            print(f"[SKIP] Not found: {fname}")
            continue
        with open(fpath, "r", encoding="utf-8") as f:
            records = json.load(f)
        if isinstance(records, dict):
            records = [records]
        for rec in records:
            rec["dataset"] = dataset
        merged.extend(records)
        print(f"[OK]   {fname}: {len(records)} records  → dataset={dataset}")

    with open(OUTPUT, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    print(f"\nTotal merged: {len(merged)} records")
    print(f"Saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
