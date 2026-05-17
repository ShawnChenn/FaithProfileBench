"""
Process merged_all_pattern_judged_with_history.json -> userprofile_withgt.json

Rules:
  1. Keep: user_id, interaction_history_text, profile, dataset
  2. Keep profiling_model, but replace ALL values with "gpt4o"
  3. Extract labels: binary_faithful + per-pattern labels
     - If verified exists -> use verified labels
     - Otherwise -> use initial labels
"""
import json, os

INPUT  = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data_json", "merged_all_pattern_judged_with_history.json")
OUTPUT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data_json", "userprofile_withgt.json")

PATTERNS = [
    'pattern_1_preference_hallucination',
    'pattern_2_behavioral_exaggeration',
    'pattern_3_stereotypical_bias',
    'pattern_4_temporal_disorder',
    'pattern_5_hallucinated_temporal_evolution',
]

print("Loading data...")
with open(INPUT, 'r', encoding='utf-8') as f:
    data = json.load(f)

results = data['results']
print(f"Total samples: {len(results)}")

output_samples = []
from_verified = 0
from_initial = 0

for r in results:
    pjo = r['pattern_judge_output']
    has_verified = 'verified_is_faithful' in pjo

    # binary_faithful: True = faithful, False = unfaithful
    if has_verified:
        binary_faithful = pjo['verified_is_faithful']
        from_verified += 1
    else:
        binary_faithful = pjo['is_faithful']
        from_initial += 1

    # Per-pattern labels
    pattern_labels = {}
    for p in PATTERNS:
        vk = f"{p}_verified"
        if has_verified and vk in pjo and isinstance(pjo[vk], dict):
            pattern_labels[p] = pjo[vk]['label']
        elif p in pjo and isinstance(pjo[p], dict):
            pattern_labels[p] = pjo[p]['label']
        else:
            pattern_labels[p] = None

    sample = {
        'user_id':                  r['user_id'],
        'dataset':                  r['dataset'],
        'profiling_model':          'gpt4o',
        'profile':                  r['profile'],
        'interaction_history_text': r.get('interaction_history_text', ''),
        'binary_faithful':          binary_faithful,
        'pattern_1_preference_hallucination':        pattern_labels[PATTERNS[0]],
        'pattern_2_behavioral_exaggeration':         pattern_labels[PATTERNS[1]],
        'pattern_3_stereotypical_bias':              pattern_labels[PATTERNS[2]],
        'pattern_4_temporal_disorder':               pattern_labels[PATTERNS[3]],
        'pattern_5_hallucinated_temporal_evolution':  pattern_labels[PATTERNS[4]],
    }
    output_samples.append(sample)

# Save
with open(OUTPUT, 'w', encoding='utf-8') as f:
    json.dump(output_samples, f, ensure_ascii=False, indent=2)

fsize = os.path.getsize(OUTPUT) / (1024*1024)
print(f"\nSaved: {OUTPUT} ({fsize:.2f} MB)")
print(f"Total: {len(output_samples)} samples")
print(f"  from verified: {from_verified}")
print(f"  from initial:  {from_initial}")

# Quick stats
tf = sum(1 for s in output_samples if s['binary_faithful'] is True)
ff = sum(1 for s in output_samples if s['binary_faithful'] is False)
print(f"\nbinary_faithful: True={tf}, False={ff}")
for p in PATTERNS:
    t = sum(1 for s in output_samples if s[p] is True)
    f_ = sum(1 for s in output_samples if s[p] is False)
    print(f"  {p}: True={t}, False={f_}")

print("\nDone!")
