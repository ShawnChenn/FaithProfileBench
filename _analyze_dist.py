import json
from collections import Counter, defaultdict

INPUT = r"e:\userprofile-bench\data_json\gold_standard.json"

with open(INPUT, 'r', encoding='utf-8') as f:
    data = json.load(f)

results = data['results']
print(f"Total samples: {len(results)}")

# Dataset distribution
ds_dist = Counter(r['dataset'] for r in results)
print(f"\n=== Dataset Distribution ===")
for d, c in ds_dist.most_common():
    print(f"  {d}: {c} ({c/len(results)*100:.1f}%)")

# Per-pattern distribution (True = unfaithful for that pattern)
PATTERNS = [
    'pattern_1_preference_hallucination',
    'pattern_2_behavioral_exaggeration',
    'pattern_3_stereotypical_bias',
    'pattern_4_temporal_disorder',
    'pattern_5_hallucinated_temporal_evolution',
]

SHORT_NAMES = {
    'pattern_1_preference_hallucination': 'P1: Content Hallucination',
    'pattern_2_behavioral_exaggeration': 'P2: Behavioral Overgeneralization',
    'pattern_3_stereotypical_bias': 'P3: Unsupported Attribution',
    'pattern_4_temporal_disorder': 'P4: Temporal Distortion',
    'pattern_5_hallucinated_temporal_evolution': 'P5: Temporal Evolution',
}

print(f"\n=== Per-Pattern Unfaithfulness Rate (True=unfaithful) ===")
for p in PATTERNS:
    t = sum(1 for r in results if r['gt_patterns'].get(p, {}).get('label') == True)
    print(f"  {SHORT_NAMES[p]}: {t} ({t/len(results)*100:.1f}%)")

# Per dataset x per pattern breakdown
print(f"\n=== Per Dataset x Pattern (unfaithful counts) ===")
ds_pattern = defaultdict(lambda: defaultdict(int))
ds_total = defaultdict(int)

for r in results:
    ds = r['dataset']
    ds_total[ds] += 1
    for p in PATTERNS:
        if r['gt_patterns'].get(p, {}).get('label') == True:
            ds_pattern[ds][p] += 1

for ds in sorted(ds_pattern.keys()):
    print(f"\n  [{ds}] (total={ds_total[ds]})")
    for p in PATTERNS:
        c = ds_pattern[ds][p]
        print(f"    {SHORT_NAMES[p]}: {c} ({c/ds_total[ds]*100:.1f}%)")

# Overall faithful vs unfaithful
faithful = sum(1 for r in results if r['gt_is_faithful'] == True)
unfaithful = sum(1 for r in results if r['gt_is_faithful'] == False)
print(f"\n=== Overall ===")
print(f"  Faithful: {faithful} ({faithful/len(results)*100:.1f}%)")
print(f"  Unfaithful: {unfaithful} ({unfaithful/len(results)*100:.1f}%)")

# Profiling model distribution
model_dist = Counter(r['profiling_model'] for r in results)
print(f"\n=== Profiling Model Distribution ===")
for m, c in model_dist.most_common():
    print(f"  {m}: {c} ({c/len(results)*100:.1f}%)")
