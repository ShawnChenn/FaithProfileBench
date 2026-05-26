"""Stratified sub-sample of 30 records from step1_extracted_claims.json
covering both P4+ and P5+ cases plus negatives, for the no-perturbation control."""
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SRC = ROOT / "benchmark_results" / "step1_extracted_claims.json"
OUT = ROOT / "benchmark_results" / "step1_subset30_for_perturb_control.json"

records = json.load(open(SRC, encoding="utf-8"))

p4_pos, p5_pos, neg = [], [], []
for r in records:
    pats = r.get("active_patterns") or []
    if "P4" in pats:
        p4_pos.append(r)
    elif "P5" in pats:
        p5_pos.append(r)
    else:
        neg.append(r)

print(f"available — P4+: {len(p4_pos)}, P5+: {len(p5_pos)}, neg: {len(neg)}")

random.seed(0)
# include all 6 P4+, 14 P5+ stratified by model, 10 random negatives
take_p4 = p4_pos
by_model = defaultdict(list)
for r in p5_pos:
    by_model[r.get("original_profiling_model", "")].append(r)
take_p5 = []
quota_per_model = max(1, 14 // max(1, len(by_model)))
for m, lst in by_model.items():
    random.shuffle(lst)
    take_p5.extend(lst[:quota_per_model])
# top up to 14
remaining = [r for r in p5_pos if r not in take_p5]
random.shuffle(remaining)
take_p5.extend(remaining[: max(0, 14 - len(take_p5))])
take_p5 = take_p5[:14]

random.shuffle(neg)
take_neg = neg[:10]

subset = take_p4 + take_p5 + take_neg
print(f"subset size: {len(subset)} (P4+={len(take_p4)}, P5+={len(take_p5)}, neg={len(take_neg)})")
json.dump(subset, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"wrote {OUT}")
