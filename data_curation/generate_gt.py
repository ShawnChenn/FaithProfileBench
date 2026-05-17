"""
Generate Gold-Standard (GT) labels from merged_all_pattern_judged_with_history.json

Strategy:
  - 132 samples with verified labels -> use verified as GT
  - 400 samples without verified     -> use initial labels as GT (93.9% agreement)
  
Output: gold_standard.json
"""
import json, os
from collections import Counter, defaultdict

INPUT  = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data_json", "merged_all_pattern_judged_with_history.json")
OUTPUT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data_json", "gold_standard.json")

PATTERNS = [
    'pattern_1_preference_hallucination',
    'pattern_2_behavioral_exaggeration',
    'pattern_3_stereotypical_bias',
    'pattern_4_temporal_disorder',
    'pattern_5_hallucinated_temporal_evolution',
]

# ── Load ──
print("Loading data...")
with open(INPUT, 'r', encoding='utf-8') as f:
    data = json.load(f)

results = data['results']
print(f"Total samples: {len(results)}")

# ── Build GT ──
gt_samples = []
stats = {'from_verified': 0, 'from_initial': 0}

for r in results:
    pjo = r['pattern_judge_output']
    has_verified = 'verified_is_faithful' in pjo

    # Determine GT source
    if has_verified:
        gt_is_faithful = pjo['verified_is_faithful']
        gt_unfaithful_count = pjo.get('verified_unfaithful_pattern_count', 0)
        gt_source = 'verified'
        stats['from_verified'] += 1
    else:
        gt_is_faithful = pjo['is_faithful']
        gt_unfaithful_count = pjo.get('unfaithful_pattern_count', 0)
        gt_source = 'initial'
        stats['from_initial'] += 1

    # Extract per-pattern GT labels
    gt_patterns = {}
    for p in PATTERNS:
        if has_verified:
            vk = f"{p}_verified"
            if vk in pjo and isinstance(pjo[vk], dict):
                gt_patterns[p] = {
                    'label': pjo[vk]['label'],
                    'evidence': pjo[vk].get('evidence', ''),
                    'confidence': pjo[vk].get('confidence', None),
                }
            elif p in pjo and isinstance(pjo[p], dict):
                # fallback to initial if verified sub-field missing
                gt_patterns[p] = {
                    'label': pjo[p]['label'],
                    'evidence': pjo[p].get('evidence', ''),
                    'confidence': pjo[p].get('confidence', None),
                }
        else:
            if p in pjo and isinstance(pjo[p], dict):
                gt_patterns[p] = {
                    'label': pjo[p]['label'],
                    'evidence': pjo[p].get('evidence', ''),
                    'confidence': pjo[p].get('confidence', None),
                }

    gt_samples.append({
        'user_id':            r['user_id'],
        'profiling_model':    r['profiling_model'],
        'dataset':            r['dataset'],
        'profile':            r['profile'],
        'interaction_history_text': r.get('interaction_history_text', ''),
        # ── GT Labels ──
        'gt_is_faithful':     gt_is_faithful,
        'gt_unfaithful_pattern_count': gt_unfaithful_count,
        'gt_patterns':        gt_patterns,
        'gt_source':          gt_source,  # 'verified' or 'initial'
    })

# ── Save ──
output_data = {
    'metadata': {
        'source': os.path.basename(INPUT),
        'total_samples': len(gt_samples),
        'from_verified': stats['from_verified'],
        'from_initial': stats['from_initial'],
        'patterns': PATTERNS,
        'profiling_models': sorted(set(r['profiling_model'] for r in gt_samples)),
        'datasets': sorted(set(r['dataset'] for r in gt_samples)),
    },
    'results': gt_samples,
}

with open(OUTPUT, 'w', encoding='utf-8') as f:
    json.dump(output_data, f, ensure_ascii=False, indent=2)

fsize = os.path.getsize(OUTPUT) / (1024*1024)
print(f"\nSaved: {OUTPUT} ({fsize:.2f} MB)")

# ── Final Statistics ──
print("\n" + "=" * 70)
print("  Gold Standard Statistics")
print("=" * 70)

print(f"\nTotal samples: {len(gt_samples)}")
print(f"  from verified: {stats['from_verified']}")
print(f"  from initial:  {stats['from_initial']}")

# is_faithful
faith = Counter(s['gt_is_faithful'] for s in gt_samples)
print(f"\ngt_is_faithful:")
print(f"  True  (faithful):   {faith[True]:4d}  ({faith[True]/len(gt_samples)*100:.1f}%)")
print(f"  False (unfaithful): {faith[False]:4d}  ({faith[False]/len(gt_samples)*100:.1f}%)")

# Per-pattern
print(f"\nPer-pattern label distribution:")
print(f"{'Pattern':<50s} {'True':>6s} {'False':>6s} {'Rate':>8s}")
print("-" * 70)
for p in PATTERNS:
    t = sum(1 for s in gt_samples if s['gt_patterns'].get(p, {}).get('label') == True)
    f_ = sum(1 for s in gt_samples if s['gt_patterns'].get(p, {}).get('label') == False)
    rate = t / (t + f_) * 100 if (t + f_) else 0
    short_p = p.replace('pattern_', 'P')
    print(f"  {short_p:<48s} {t:6d} {f_:6d} {rate:7.1f}%")

# Per model
print(f"\nPer-model faithfulness rate:")
model_faith = defaultdict(lambda: {'T': 0, 'F': 0})
for s in gt_samples:
    if s['gt_is_faithful']:
        model_faith[s['profiling_model']]['T'] += 1
    else:
        model_faith[s['profiling_model']]['F'] += 1

print(f"{'Model':<20s} {'Total':>6s} {'Faithful':>10s} {'Unfaithful':>12s} {'Faith%':>8s}")
print("-" * 60)
for m in sorted(model_faith):
    t = model_faith[m]['T']
    f_ = model_faith[m]['F']
    total = t + f_
    print(f"  {m:<18s} {total:6d} {t:10d} {f_:12d} {t/total*100:7.1f}%")

# Per dataset
print(f"\nPer-dataset faithfulness rate:")
ds_faith = defaultdict(lambda: {'T': 0, 'F': 0})
for s in gt_samples:
    if s['gt_is_faithful']:
        ds_faith[s['dataset']]['T'] += 1
    else:
        ds_faith[s['dataset']]['F'] += 1

for d in sorted(ds_faith):
    t = ds_faith[d]['T']
    f_ = ds_faith[d]['F']
    total = t + f_
    print(f"  {d:<20s}: {total:4d} total, faithful={t}, unfaithful={f_} ({t/total*100:.1f}%)")

print("\n" + "=" * 70)
print("  Done!")
print("=" * 70)
