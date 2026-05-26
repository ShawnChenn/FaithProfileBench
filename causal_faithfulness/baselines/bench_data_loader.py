#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Shared data loader for all FaithProfile-Bench baselines.

Loads from adjudicated_annotations.json + annotated source files.
Supports lenient mode (mostly_faithful = faithful) and stratified sampling.

Usage:
    from bench_data_loader import load_benchmark_data
    records = load_benchmark_data(lenient=True, max_per_dataset=100)
"""

import json
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Auto-detect project root
_THIS = Path(__file__).resolve().parent
if _THIS.name == "baselines":
    PROJECT_ROOT = _THIS.parent.parent
elif _THIS.name == "causal_faithfulness":
    PROJECT_ROOT = _THIS.parent
else:
    PROJECT_ROOT = _THIS

DATA_DIR = PROJECT_ROOT / "data_json"
GT_FILE = DATA_DIR / "adjudicated_annotations.json"
SHORT_P = ["P1", "P2", "P3", "P4", "P5"]


def _pattern_balanced_sample(items: List[Dict], total: int, seed: int = 42) -> List[Dict]:
    """
    Pattern-balanced sampling: ensures all 5 patterns (especially rare P3/P4/P5)
    are well represented in the sample.

    Strategy:
    1. Mandatory: include ALL items with P4=True (rarest)
    2. Include all P3=True items (also rare)
    3. Include a proportional sample of P5=True items
    4. Fill remaining budget with items stratified by pattern diversity,
       prioritizing items with more diverse patterns
    """
    rng = np.random.RandomState(seed)
    selected = []
    selected_keys = set()  # (user_id, profiling_model) to avoid duplicates

    def item_key(x):
        return (x["user_id"], x["profiling_model"])

    # Tier 1: ALL P4=True (rarest, only ~9 total)
    p4_items = [x for x in items if x.get("gt_patterns", {}).get("P4")]
    for x in p4_items:
        k = item_key(x)
        if k not in selected_keys:
            selected.append(x)
            selected_keys.add(k)

    # Tier 2: ALL P3=True not already selected
    p3_items = [x for x in items if x.get("gt_patterns", {}).get("P3")
                and item_key(x) not in selected_keys]
    for x in p3_items:
        k = item_key(x)
        if k not in selected_keys:
            selected.append(x)
            selected_keys.add(k)

    # Tier 3: P5=True samples (enough to cover, but don't take all)
    p5_items = [x for x in items if x.get("gt_patterns", {}).get("P5")
                and item_key(x) not in selected_keys]
    # Target: ~30% of remaining budget for P5
    remaining_budget = total - len(selected)
    n_p5 = min(len(p5_items), max(20, remaining_budget // 3))
    p5_sample_idx = rng.choice(len(p5_items), size=n_p5, replace=False)
    for i in p5_sample_idx:
        x = p5_items[i]
        k = item_key(x)
        if k not in selected_keys:
            selected.append(x)
            selected_keys.add(k)

    # Tier 4: Faithful items (ensure some faithful representation)
    f_items = [x for x in items if x["gt_label"] == 1
               and item_key(x) not in selected_keys]
    n_f = min(len(f_items), max(5, total // 5))  # ~20% faithful
    if f_items:
        f_idx = rng.choice(len(f_items), size=n_f, replace=False)
        for i in f_idx:
            x = f_items[i]
            k = item_key(x)
            if k not in selected_keys:
                selected.append(x)
                selected_keys.add(k)

    # Tier 5: Fill remaining with diverse-pattern items
    remaining_budget = total - len(selected)
    if remaining_budget > 0:
        rest = [x for x in items if item_key(x) not in selected_keys]
        # Score by pattern diversity (more patterns = higher priority)
        for x in rest:
            gp = x.get("gt_patterns", {})
            x["_diversity"] = sum(1 for p in SHORT_P if gp.get(p))
        # Sort by diversity descending, then shuffle within same diversity
        rest.sort(key=lambda x: -x["_diversity"])
        # Take top remaining_budget, with some randomization
        if len(rest) > remaining_budget:
            # Take all high-diversity first, then random from lower
            diverse = [x for x in rest if x["_diversity"] >= 2]
            less_diverse = [x for x in rest if x["_diversity"] < 2]
            n_diverse = min(len(diverse), remaining_budget)
            # Shuffle diverse and take
            rng.shuffle(diverse)
            fill = diverse[:n_diverse]
            if len(fill) < remaining_budget and less_diverse:
                n_more = min(remaining_budget - len(fill), len(less_diverse))
                rng.shuffle(less_diverse)
                fill.extend(less_diverse[:n_more])
            rest = fill
        for x in rest[:remaining_budget]:
            selected.append(x)
            if "_diversity" in x:
                del x["_diversity"]

    # Clean up temp field
    for x in selected:
        x.pop("_diversity", None)

    return selected[:total]





def load_benchmark_data(
    lenient: bool = True,
    max_per_dataset: int = None,
    seed: int = 42,
    datasets: List[str] = None,
    total_samples: int = None,
    pattern_balanced: bool = False,
    profiling_models: List[str] = None,
) -> List[Dict[str, Any]]:
    """
    Load benchmark items with profile text, history, and GT label.

    Args:
        lenient: If True, 'mostly_faithful' counts as faithful (score >= 0.8).
                 Gives ~22% faithful / 78% unfaithful.
                 If False, only 'fully_faithful' is faithful (3/1060).
        max_per_dataset: If set, stratified sample N items per dataset,
                         ensuring both faithful and unfaithful are represented.
        seed: Random seed for reproducible sampling.
        datasets: If set, only load these datasets (e.g. ["TripAdvisor", "Yelp2019"]).
        total_samples: If set, sample exactly N items total across filtered datasets
                       (overrides max_per_dataset).
        pattern_balanced: If True, prioritize sampling to cover all 5 patterns,
                          especially rare ones (P3, P4, P5).
        profiling_models: If set, only include profiles generated by these models.

    Returns list of dicts with:
        user_id, dataset, profiling_model, profile, history,
        gt_label (0/1), gt_binary ("faithful"/"unfaithful"), faithfulness_level
    """
    if not GT_FILE.exists():
        raise FileNotFoundError(f"GT file not found: {GT_FILE}")

    # Step 1: Load GT from adjudicated_annotations.json
    with GT_FILE.open("r", encoding="utf-8") as f:
        gt_data = json.load(f)

    gt_info = {}  # (user_id, dataset, model) -> {gt_label, level}
    for r in gt_data.get("results", []):
        ann = r.get("adjudicated_annotation", {})
        level = ann.get("faithfulness_level", "partially_faithful")

        if lenient:
            gt_label = 1 if level in ("fully_faithful", "mostly_faithful") else 0
        else:
            binary = ann.get("binary_label", "unfaithful").lower().strip()
            gt_label = 1 if binary == "faithful" else 0

        key = (r.get("user_id"), r.get("dataset"), r.get("profiling_model"))
        gt_info[key] = {"gt_label": gt_label, "level": level}

    # Step 2: Load profile + history text from annotated source files
    text_data = {}  # (user_id, dataset) -> {profile, history}

    gold_path = DATA_DIR / "annotated_gold_standard" / "annotated_gold_standard.json"
    if gold_path.exists():
        with gold_path.open("r", encoding="utf-8") as f:
            gold = json.load(f)
        for item in gold.get("results", []):
            profile = item.get("profile") or item.get("generated_profile") or ""
            history = item.get("interaction_history_text") or ""
            if profile and history:
                text_data[(item.get("user_id"), item.get("dataset"))] = {
                    "profile": profile, "history": history
                }

    new_dir = DATA_DIR / "annotated_new_profiles"
    if new_dir.exists():
        for fpath in sorted(new_dir.glob("annotated_new_profiles_*.json")):
            with fpath.open("r", encoding="utf-8") as f:
                new_data = json.load(f)
            for item in new_data.get("results", []):
                profile = item.get("generated_profile") or item.get("profile") or ""
                history = item.get("interaction_history_text") or ""
                if profile and history:
                    text_data[(item.get("user_id"), item.get("dataset"))] = {
                        "profile": profile, "history": history
                    }

    # Build pattern lookup: (uid, model) -> {P1: bool, ...} using OR merge
    PATTERN_KEYS_LONG = [
        "pattern_1_unsupported_content_hallucination",
        "pattern_2_behavioral_overgeneralization",
        "pattern_3_unsupported_attribution",
        "pattern_4_temporal_event_distortion",
        "pattern_5_unsupported_temporal_evolution",
    ]
    SHORT_P = ["P1", "P2", "P3", "P4", "P5"]
    gt_patterns = {}  # (uid, model) -> {P1: bool, ...}
    for r in gt_data.get("results", []):
        ann = r.get("adjudicated_annotation", {})
        pats = ann.get("patterns", {})
        entry = {}
        for pk, sp in zip(PATTERN_KEYS_LONG, SHORT_P):
            val = pats.get(pk, False)
            if isinstance(val, dict):
                val = val.get("label", False)
                if isinstance(val, str):
                    val = val.lower() == "true"
            entry[sp] = bool(val)
        key = (r.get("user_id"), r.get("profiling_model"))
        if key in gt_patterns:
            # OR merge: True wins
            for sp in SHORT_P:
                if entry[sp]:
                    gt_patterns[key][sp] = True
        else:
            gt_patterns[key] = entry

    # Step 3: Join
    active_datasets = datasets if datasets else DATASETS
    items = []
    for (uid, ds, model), info in gt_info.items():
        if ds not in active_datasets:
            continue
        if profiling_models and model not in profiling_models:
            continue
        text_key = (uid, ds)
        if text_key not in text_data:
            continue
        items.append({
            "user_id": uid,
            "dataset": ds,
            "profiling_model": model,
            "profile": text_data[text_key]["profile"],
            "history": text_data[text_key]["history"],
            "gt_label": info["gt_label"],
            "gt_binary": "faithful" if info["gt_label"] == 1 else "unfaithful",
            "faithfulness_level": info["level"],
            "gt_patterns": gt_patterns.get((uid, model), {}),
        })

    # Step 4: Sampling
    np.random.seed(seed)
    if total_samples:
        # ── Pattern-balanced total sampling ──
        if pattern_balanced:
            items = _pattern_balanced_sample(items, total_samples, seed)
        else:
            # Simple stratified: proportional across datasets
            k = min(total_samples, len(items))
            f_items = [x for x in items if x["gt_label"] == 1]
            uf_items = [x for x in items if x["gt_label"] == 0]
            n_f = min(len(f_items), max(1, k // 4))
            n_uf = min(k - n_f, len(uf_items))
            f_idx = np.random.choice(len(f_items), size=n_f, replace=False)
            uf_idx = np.random.choice(len(uf_items), size=n_uf, replace=False)
            items = [f_items[i] for i in f_idx] + [uf_items[i] for i in uf_idx]
    elif max_per_dataset:
        sampled = []
        for ds in active_datasets:
            ds_items = [x for x in items if x["dataset"] == ds]
            ds_faithful = [x for x in ds_items if x["gt_label"] == 1]
            ds_unfaithful = [x for x in ds_items if x["gt_label"] == 0]

            k = min(max_per_dataset, len(ds_items))

            if ds_faithful and ds_unfaithful:
                n_faithful = min(len(ds_faithful), max(1, k // 4))
                n_unfaithful = min(k - n_faithful, len(ds_unfaithful))

                # Priority: rare patterns (P4, P3, P5)
                rare_uid_model = set()
                for x in ds_unfaithful:
                    gp = x.get("gt_patterns", {})
                    if gp.get("P3") or gp.get("P4") or gp.get("P5"):
                        rare_uid_model.add((x["user_id"], x["profiling_model"]))

                rare_uf = [x for x in ds_unfaithful
                           if (x["user_id"], x["profiling_model"]) in rare_uid_model]
                other_uf = [x for x in ds_unfaithful
                            if (x["user_id"], x["profiling_model"]) not in rare_uid_model]

                n_rare = min(len(rare_uf), n_unfaithful)
                selected_uf = rare_uf[:n_rare]

                n_remaining = n_unfaithful - n_rare
                if n_remaining > 0 and other_uf:
                    u_idx = np.random.choice(len(other_uf), size=min(n_remaining, len(other_uf)), replace=False)
                    selected_uf.extend(other_uf[i] for i in u_idx)

                f_idx = np.random.choice(len(ds_faithful), size=n_faithful, replace=False)
                sampled.extend(ds_faithful[i] for i in f_idx)
                sampled.extend(selected_uf)
            else:
                indices = np.random.choice(len(ds_items), size=k, replace=False)
                sampled.extend(ds_items[i] for i in indices)
        items = sampled

    # Print stats
    mode = "LENIENT" if lenient else "STRICT"
    n_f = sum(x["gt_label"] for x in items)
    print(f"[bench_data_loader] {mode} mode | {len(items)} items (F={n_f}, UF={len(items)-n_f})")
    # Pattern coverage
    from collections import Counter
    pat_counts = Counter()
    for x in items:
        for p in SHORT_P:
            if x.get("gt_patterns", {}).get(p):
                pat_counts[p] += 1
    pat_str = " | ".join(f"{p}={pat_counts.get(p,0)}" for p in SHORT_P)
    print(f"  Patterns: {pat_str}")
    for ds in active_datasets:
        ds_items = [x for x in items if x["dataset"] == ds]
        ds_f = sum(x["gt_label"] for x in ds_items)
        print(f"  {ds}: {len(ds_items)} (F={ds_f}, UF={len(ds_items)-ds_f})")

    return items


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--lenient", action="store_true", default=True)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--max_per_dataset", type=int, default=None)
    args = parser.parse_args()

    lenient = not args.strict
    records = load_benchmark_data(lenient=lenient, max_per_dataset=args.max_per_dataset)
    print(f"\nSample: {records[0]['user_id'][:16]}... label={records[0]['gt_binary']}")
