"""Load FaithProfile release rows without collapsing profiles from the same user."""
import argparse
import re
import csv
import json
from pathlib import Path
from typing import Dict, List
import numpy as np

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
GT_FILE = DATA_DIR / "faithprofile_1021.jsonl"
SHORT_P = ["P1", "P2", "P3", "P4", "P5"]


def read_rows(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Download the release files into data/ (see README).")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f) if path.suffix == ".csv" else (json.loads(line) for line in f if line.strip())
        seen = set()
        for row in rows:
            key = str(row["source_index"])
            if not key.isdigit() or int(key) in seen:
                raise ValueError(f"{path}: invalid or duplicate source_index {key}")
            row["source_index"] = int(key)
            seen.add(int(key))
            yield row
        if not seen:
            raise ValueError(f"Empty dataset: {path}")


def inference_fields(row):
    """Allow only identifiers, profile text and interaction history into temporal inference."""
    fields = ("source_index", "user_id", "dataset", "history_id", "profiling_model",
              "original_profiling_model", "generation_model", "profile", "interaction_history_text")
    return {key: row[key] for key in fields if key in row}


def split_history(text):
    """Keep continuation lines with their review, including embedded blank lines."""
    parts = re.split(r"(?m)^\[(\d+)\] (?=(?:Hotel|Business|Title):)", text)
    events = [part.rstrip("\r\n") for part in parts[2::2]]
    if not events or parts[0].strip() or list(map(int, parts[1::2])) != list(range(1, len(events) + 1)):
        raise ValueError("Expected consecutive numbered entries in interaction_history_text")
    return events


def render_history(events):
    return "\n".join(f"[{n}] {event}" for n, event in enumerate(events, 1))


def check_release(path=GT_FILE):
    path = Path(path)
    labels = {r["source_index"]: r for r in read_rows(path.with_name("final_labels.csv"))}
    evidence = {r["source_index"]: {p["pattern"]: p["label"] for p in r["patterns"]}
                for r in read_rows(path.with_name("evidence.jsonl"))}
    for row in read_rows(path):
        split_history(row["interaction_history_text"])
        i = row["source_index"]
        label = labels.pop(i, {})
        patterns = evidence.pop(i, {})
        if (row["binary_label"] != label.get("binary_label") or
                any(str(row[p]) != label.get(p) or row[p] != patterns.get(p) for p in SHORT_P)):
            raise ValueError(f"Inconsistent or missing labels at source_index={i}")
    if labels or evidence:
        raise ValueError("Extra source_index in labels or evidence")


def _pattern_balanced_sample(items: List[Dict], total: int, seed: int = 42) -> List[Dict]:
    """Prioritize P4, P3 and P5 profiles before filling the requested budget."""
    rng = np.random.RandomState(seed)
    selected = []
    selected_keys = set()

    def item_key(x):
        return x["source_index"]

    # Tier 1: P4 positives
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





def load_benchmark_data(lenient=True, max_per_dataset=None, seed=42, datasets=None,
                        total_samples=None, pattern_balanced=False, profiling_models=None,
                        gt_file=GT_FILE):
    items = []
    for row in read_rows(gt_file):
        if datasets and row["dataset"] not in datasets:
            continue
        if profiling_models and row["profiling_model"] not in profiling_models:
            continue
        if (not row["profile"].strip() or not row["interaction_history_text"].strip()
                or row["binary_label"] not in ("faithful", "unfaithful")
                or any(row[p] not in (0, 1) for p in SHORT_P)):
            raise ValueError(f"Invalid profile, history or label at source_index={row['source_index']}")
        level = row["graded_level"]
        faithful = level in ("fully_faithful", "mostly_faithful") if lenient else row["binary_label"] == "faithful"
        items.append(dict(row, history=row["interaction_history_text"], gt_label=int(faithful),
                          gt_binary="faithful" if faithful else "unfaithful", faithfulness_level=level,
                          gt_patterns={p: bool(row[p]) for p in SHORT_P}))
    if not items:
        raise ValueError("No profiles matched the dataset/model filters")
    active_datasets = sorted({x["dataset"] for x in items})
    rng = np.random.RandomState(seed)

    def sample(rows, limit):
        if limit <= 0:
            raise ValueError("Sample size must be positive")
        if len(rows) <= limit:
            return rows
        pos = [r for r in rows if r["gt_label"]]
        neg = [r for r in rows if not r["gt_label"]]
        n = min(len(pos), max(1, limit // 4, limit - len(neg)))
        return [pos[i] for i in rng.choice(len(pos), n, replace=False)] + [
            neg[i] for i in rng.choice(len(neg), limit - n, replace=False)]

    if total_samples is not None:
        if total_samples <= 0:
            raise ValueError("total_samples must be positive")
        items = (_pattern_balanced_sample(items, total_samples, seed) if pattern_balanced
                 else sample(items, total_samples))
    elif max_per_dataset is not None:
        items = [x for ds in active_datasets
                 for x in sample([r for r in items if r["dataset"] == ds], max_per_dataset)]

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
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt_file", type=Path, default=GT_FILE)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--lenient", action="store_true")
    parser.add_argument("--max_per_dataset", type=int)
    parser.add_argument("--export_reversed", type=Path)
    args = parser.parse_args()
    if args.export_reversed:
        with args.export_reversed.open("x", encoding="utf-8") as out:
            for row in read_rows(args.gt_file):
                events = split_history(row["interaction_history_text"])
                prompt_input = dict(source_index=row["source_index"], dataset=row["dataset"],
                                    profiling_model=row["profiling_model"],
                                    interaction_history_text=render_history(reversed(events)))
                print(json.dumps(prompt_input, ensure_ascii=False), file=out)
    if args.check:
        check_release(args.gt_file)
        print("Labels and evidence match the profiles by source_index.")
    load_benchmark_data(args.lenient, args.max_per_dataset, gt_file=args.gt_file)
