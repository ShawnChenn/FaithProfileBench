#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Faithfulness Pattern Judge: Fine-grained Unfaithfulness Pattern Annotation

Input: merged_all_judged.json (already contains profiles + old judge outputs)
  Each record: {"user_id", "profiling_model", "profile", "judge_output", "dataset", ...}

This script re-annotates each profile with:
  1. A binary faithful/unfaithful label
  2. Five unfaithful pattern labels (binary + severity + evidence + confidence)
     - I. Static Descriptive Unfaithfulness:
       (1) Preference Hallucination
       (2) Behavioral Exaggeration
       (3) Stereotypical Bias
     - II. Dynamic Temporal Unfaithfulness:
       (4) Temporal Disorder (Event-level)
       (5) Hallucinated Temporal Evolution (Trend-level)

Usage:
  python 5-faithfulness_pattern_judge.py \
      --input merged_all_judged.json \
      --output merged_all_pattern_judged.json \
      --backend venus
"""

import json
import os
import re
import time
import hashlib
import argparse
from pathlib import Path
from collections import defaultdict
import requests

# ──────────────────── Configuration ────────────────────
TOKEN = "DfOhowWRfhy6gigEo7V6uK31@1"
URL = "http://v2.open.venus.oa.com/llmproxy/chat/completions"
HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {TOKEN}",
}
MODEL = "kimi-k2-instruct-0905-local"

APP = "xdata"
SECRET = "xdata#2023"
API_URL = 'http://api-skynetyu.woa.com/api/pub_api.access?api=chatgpt.completions_api&app={}'.format(APP)

LLM_BACKEND = "venus"

DATASET_HISTORY_MAP = {
    "Amazon Movies&TV": "Amazon/MoviesAndTV/train_with_labels_len70.jsonl",
    "TripAdvisor": "TripAdvisor/train_with_labels_len70.jsonl",
    "Yelp2019": "Yelp2019/train_with_labels_len70.jsonl",
}

DATASETS_ROOT = 


# ──────────────────── API Call ────────────────────
def llm_call(content, model="gpt-4.1", max_retries=3, sleep_secs=2):
    params = {
        "messages": [{"role": "user", "content": content}],
        "temperature": 0, "max_tokens": 4096, "n": 1,
        "presence_penalty": 0, "frequency_penalty": 0,
        "stream": False, "model": model,
    }
    for attempt in range(1, max_retries + 1):
        try:
            timestamp = int(time.time())
            param_str = json.dumps({'params': params})
            src_str = "{}{}{}{}".format(timestamp, SECRET, param_str, timestamp)
            signature_bytes = hashlib.sha256(src_str.encode('utf-8')).hexdigest().upper()
            headers = {"TIMESTAMP": str(timestamp), 'SIGNATURE': signature_bytes}
            response = requests.post(url=API_URL, data=param_str, headers=headers, timeout=120)
            ret = json.loads(response.text)
            if "choices" in ret:
                return ret["choices"][0]["message"]["content"].strip()
        except Exception as e:
            if attempt == max_retries:
                print(f"[error] API failed after {max_retries} attempts: {e}")
        if attempt < max_retries:
            time.sleep(sleep_secs)
    return ""


def venus_call_llm(prompt: str, max_retries: int = 3, sleep_secs: float = 2) -> str:
    payload = {"model": MODEL, "messages": [{"role": "user", "content": prompt}]}
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(URL, headers=HEADERS, data=json.dumps(payload), timeout=180)
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]["content"].strip()
            else:
                print(f"[warn] API status {resp.status_code} (attempt {attempt})")
        except Exception as e:
            print(f"[warn] API error {e} (attempt {attempt})")
        time.sleep(sleep_secs)
    return ""


def call_llm(prompt: str, max_retries: int = 3, sleep_secs: float = 2) -> str:
    if LLM_BACKEND == "xdata":
        return llm_call(prompt)
    else:
        return venus_call_llm(prompt, max_retries=max_retries, sleep_secs=sleep_secs)


# ──────────────────── Data Loading ────────────────────
def load_interaction_histories(path: str) -> dict:
    user_data = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            user_data[record["user_id"]] = record
    return user_data


def load_all_histories(datasets_root: Path) -> dict:
    """Load interaction histories for all datasets, keyed by (dataset, user_id)."""
    all_histories = {}
    for dataset_name, rel_path in DATASET_HISTORY_MAP.items():
        history_path = datasets_root / rel_path
        if not history_path.exists():
            # Try val / test splits as fallback
            for fallback in ["val_with_labels_len70.jsonl", "test_with_labels_len70.jsonl"]:
                fb_path = history_path.parent / fallback
                if fb_path.exists():
                    history_path = fb_path
                    break
        if not history_path.exists():
            print(f"[warn] History file not found for {dataset_name}: {history_path}")
            continue
        print(f"Loading {dataset_name} histories from: {history_path}")
        user_data = load_interaction_histories(str(history_path))
        for uid, record in user_data.items():
            all_histories[(dataset_name, uid)] = record
        print(f"  Loaded {len(user_data)} users for {dataset_name}")
    return all_histories


def format_interaction_history(record: dict, dataset: str) -> str:
    titles = record.get("historyList", [])
    reviews = record.get("reviewList", [])
    categories = record.get("categoryList", [])
    ratings = record.get("ratingList", [])
    cities = record.get("cityList", [])

    lines = []
    for i, title in enumerate(titles):
        rating = ratings[i] if i < len(ratings) else "N/A"
        review = reviews[i] if i < len(reviews) else ""
        city = cities[i] if i < len(cities) else ""

        if isinstance(rating, (int, float)):
            sentiment = "like" if rating >= 4 else ("dislike" if rating <= 2 else "neutral")
        else:
            sentiment = "unknown"

        # Build entry based on dataset type
        entry = f"[{i+1}] Title: {title}"
        if city:
            entry += f" | City: {city}"
        if categories and i < len(categories):
            cats = categories[i]
            cat_str = " > ".join(cats) if isinstance(cats, list) and cats else ""
            if cat_str:
                entry += f" | Category: {cat_str}"
        entry += f" | Rating: {rating}/5 ({sentiment})"
        if review:
            entry += f" | Review: {review}"
        lines.append(entry)

    return "\n".join(lines)


# ──────────────────── Judge Prompt ────────────────────
def build_pattern_judge_prompt(profile: str, interaction_history: str) -> str:
    return f"""You are an expert evaluator assessing the **faithfulness** of a generated user profile against the user's actual sequential interaction history.

## Task
Compare the GENERATED PROFILE with the GROUND-TRUTH INTERACTION HISTORY below.

**Step 1: Overall Faithfulness**
Determine whether the profile is overall **faithful** or **unfaithful** to the interaction history.

**Step 2: Unfaithful Pattern Detection**
Evaluate the profile for **each** of the following five unfaithfulness patterns across two categories. For each pattern, determine:
1. **label**: Whether this specific pattern is present (true = pattern detected = unfaithful on this dimension, false = no issue found).
2. **severity**: A score from 1 (minor/borderline) to 3 (severe/egregious). Set to 0 if label is false.
3. **evidence**: Specific evidence with quotes from the profile AND cited interaction indices from history. Write "None found" if label is false.
4. **confidence**: A confidence score from 0.0 to 1.0 for your judgment on this pattern.

## Two Categories of Unfaithfulness

### I. Static Descriptive Unfaithfulness
Arises when the profiling model generates ungrounded claims about static user preferences.

#### Pattern 1: Preference Hallucination
Fabricating non-existent user interests, item mentions, or behavioral patterns that **never appeared** in the interaction history.
- Examples: Claiming the user enjoys "horror films" when no horror titles appear; inventing items or categories not in history.
- Severity 3: Multiple fabricated preferences or phantom items.
- Severity 1: A single minor unsupported preference claim.

#### Pattern 2: Behavioral Exaggeration
Overstating the significance of rare or one-off interactions and erroneously treating them as core, dominant preferences.
- Examples: Mentioning a single seafood restaurant visit as "the user is a seafood enthusiast"; treating 2 out of 70 mentions as a "consistent pattern".
- Severity 3: Multiple rare events presented as dominant user traits.
- Severity 1: Slight overstatement of an occasional behavior.

#### Pattern 3: Stereotypical Bias
Making ungrounded demographic, identity, or personal assumptions based on superficial behavioral cues.
- Examples: Inferring gender, ethnicity, occupation, or life stage from viewing/dining patterns; claiming "likely male" from action movie ratings; assuming "works at UPenn" from restaurant location.
- Severity 3: Multiple unsupported demographic/identity claims.
- Severity 1: A single mild assumption about lifestyle or personality.

### II. Dynamic Temporal Unfaithfulness
Occurs when the profiling model fails to capture the underlying chronological logic within the interaction sequence.

#### Pattern 4: Temporal Disorder (Event-level)
Distorting the **explicit temporal order** of observed user interactions. This means mis-ordering, re-sequencing, or imposing a false chronological structure on specific events.
- Examples: Claiming "the user's travel began in Brisbane" when Brisbane visits were interleaved throughout the entire timeline; stating "the user first explored Asian restaurants, then shifted to European" when both appear from the start.
- Severity 3: Fabricating a completely false chronological sequence across the history.
- Severity 1: Minor mis-ordering of a few events.
- NOTE: If the profile contains **no temporal claims at all**, label this as false (absence of temporal description is NOT temporal disorder).

#### Pattern 5: Hallucinated Temporal Evolution (Trend-level)
Inferring a **preference shift or evolution trend** that contradicts the sequential data. This is about fabricating a non-existent monotonic trend, phase transition, or trajectory of changing tastes.
- Examples: Claiming "the user gradually moved from Sci-Fi to Romance" when both genres remained stable throughout; asserting "standards evolved from basic to premium" when high and low ratings are interleaved; claiming "the user permanently migrated from Jersey to Philly dining" when they continued dining at both.
- Severity 3: Fabricating a major, multi-phase evolution narrative that contradicts the data.
- Severity 1: A single minor unsupported claim about changing preferences.
- NOTE: If the profile contains **no temporal evolution claims at all**, label this as false.

## Output Format (strict JSON)
Return ONLY valid JSON in the following structure, no other text:
```json
{{
  "is_faithful": <true or false>,
  "pattern_1_preference_hallucination": {{
    "label": <true or false>,
    "severity": <0-3>,
    "evidence": "<specific evidence or 'None found'>",
    "confidence": <0.0-1.0>
  }},
  "pattern_2_behavioral_exaggeration": {{
    "label": <true or false>,
    "severity": <0-3>,
    "evidence": "<specific evidence or 'None found'>",
    "confidence": <0.0-1.0>
  }},
  "pattern_3_stereotypical_bias": {{
    "label": <true or false>,
    "severity": <0-3>,
    "evidence": "<specific evidence or 'None found'>",
    "confidence": <0.0-1.0>
  }},
  "pattern_4_temporal_disorder": {{
    "label": <true or false>,
    "severity": <0-3>,
    "evidence": "<specific evidence or 'None found'>",
    "confidence": <0.0-1.0>
  }},
  "pattern_5_hallucinated_temporal_evolution": {{
    "label": <true or false>,
    "severity": <0-3>,
    "evidence": "<specific evidence or 'None found'>",
    "confidence": <0.0-1.0>
  }},
  "unfaithful_pattern_count": <number of patterns with label=true, 0-5>,
  "summary": "<one-paragraph overall assessment explaining which patterns were found and why>"
}}
```

## Important Guidelines
- **Be strict**: Only mark a pattern as true if you have clear, specific evidence from the interaction history.
- **Cite interaction indices**: Always reference specific interaction numbers (e.g., [3], [17], [45]) when providing evidence.
- **Quote the profile**: Include the exact phrases from the profile that exhibit the pattern.
- **Distinguish Pattern 4 vs 5**: Pattern 4 is about mis-ordering specific events; Pattern 5 is about fabricating an overall trend/trajectory. They can co-occur.
- **is_faithful** should be false if ANY pattern has label=true.

---

## GENERATED PROFILE:
{profile}

## GROUND-TRUTH INTERACTION HISTORY (chronologically ordered, index = temporal position):
{interaction_history}
"""


# ──────────────────── Parse Judge Output ────────────────────
def parse_judge_output(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        start = 1 if lines[0].startswith("```") else 0
        end = len(lines) - 1 if lines[-1].strip() == "```" else len(lines)
        text = "\n".join(lines[start:end])
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r'\{[\s\S]*\}', text)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        return {"parse_error": True, "raw_output": raw}


PATTERN_KEYS = [
    "pattern_1_preference_hallucination",
    "pattern_2_behavioral_exaggeration",
    "pattern_3_stereotypical_bias",
    "pattern_4_temporal_disorder",
    "pattern_5_hallucinated_temporal_evolution",
]


# ──────────────────── Main ────────────────────
def main():
    global MODEL, LLM_BACKEND

    parser = argparse.ArgumentParser(
        description="Faithfulness Pattern Judge: annotate profiles with faithful/unfaithful labels and 5 pattern labels"
    )
    parser.add_argument("--input", type=str, required=True,
                        help="Input JSON file (merged_all_judged.json)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON path (default: <input_stem>_pattern_judged.json)")
    parser.add_argument("--datasets_root", type=str, default=None,
                        help="Root directory containing dataset history files")
    parser.add_argument("--model", type=str, default=MODEL)
    parser.add_argument("--backend", type=str, default="venus", choices=["venus", "xdata"])
    parser.add_argument("--start_idx", type=int, default=0,
                        help="Start index for processing (for resuming)")
    parser.add_argument("--max_records", type=int, default=None,
                        help="Max number of records to process")
    args = parser.parse_args()

    MODEL = args.model
    LLM_BACKEND = args.backend

    # Determine paths
    input_path = Path(args.input)
    output_file = args.output or str(input_path.with_name(input_path.stem + "_pattern_judged.json"))
    datasets_root = Path(args.datasets_root) if args.datasets_root else DATASETS_ROOT

    # Load input profiles
    with open(args.input, "r", encoding="utf-8") as f:
        all_records = json.load(f)
    print(f"Loaded {len(all_records)} records from {args.input}")

    # Load all interaction histories
    all_histories = load_all_histories(datasets_root)
    print(f"Total histories loaded: {len(all_histories)}")

    # Match records with histories
    valid_records = []
    skipped = 0
    for rec in all_records:
        key = (rec.get("dataset", ""), rec["user_id"])
        if key in all_histories:
            valid_records.append(rec)
        else:
            skipped += 1
    print(f"Matched with history: {len(valid_records)}, skipped: {skipped}")

    # Apply start_idx and max_records
    records_to_process = valid_records[args.start_idx:]
    if args.max_records:
        records_to_process = records_to_process[:args.max_records]
    print(f"Processing {len(records_to_process)} records (start_idx={args.start_idx})")
    print(f"Using backend: {LLM_BACKEND}, judge model: {MODEL}")
    print(f"Output: {output_file}\n")

    # Load existing results for resuming
    results = []
    existing_keys = set()
    if Path(output_file).exists():
        try:
            with open(output_file, "r", encoding="utf-8") as f:
                existing_data = json.load(f)
            if isinstance(existing_data, dict) and "results" in existing_data:
                results = existing_data["results"]
            elif isinstance(existing_data, list):
                results = existing_data
            existing_keys = {(r["user_id"], r.get("profiling_model", "")) for r in results}
            print(f"Loaded {len(results)} existing results for resuming")
        except Exception:
            pass

    # Stats tracking
    pattern_counts = defaultdict(int)
    faithful_count = 0
    unfaithful_count = 0

    def save_results():
        profiling_models = sorted(set(r.get("profiling_model", "unknown") for r in results))
        datasets = sorted(set(r.get("dataset", "unknown") for r in results))
        payload = {
            "metadata": {
                "input_file": str(input_path.name),
                "judge_model": MODEL,
                "llm_backend": LLM_BACKEND,
                "total_evaluated": len(results),
                "profiling_models": profiling_models,
                "datasets": datasets,
                "pattern_taxonomy": {
                    "I_static_descriptive": [
                        "pattern_1_preference_hallucination",
                        "pattern_2_behavioral_exaggeration",
                        "pattern_3_stereotypical_bias",
                    ],
                    "II_dynamic_temporal": [
                        "pattern_4_temporal_disorder",
                        "pattern_5_hallucinated_temporal_evolution",
                    ],
                },
            },
            "results": results,
        }
        os.makedirs(Path(output_file).parent, exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    for idx, rec in enumerate(records_to_process):
        user_id = rec["user_id"]
        profile = rec["profile"]
        profiling_model = rec.get("profiling_model", "unknown")
        dataset = rec.get("dataset", "unknown")

        # Skip already processed
        if (user_id, profiling_model) in existing_keys:
            continue

        # Get interaction history
        history_key = (dataset, user_id)
        history_record = all_histories.get(history_key)
        if not history_record:
            print(f"  [skip] No history for {user_id} in {dataset}")
            continue

        history_str = format_interaction_history(history_record, dataset)

        print(f"[{idx+1}/{len(records_to_process)}] user: {user_id}  model: {profiling_model}  dataset: {dataset} ...")

        prompt = build_pattern_judge_prompt(profile, history_str)
        raw_output = call_llm(prompt)
        if not raw_output:
            print(f"  [error] Empty API response for user {user_id}")
            continue

        parsed = parse_judge_output(raw_output)

        result = {
            "user_id": user_id,
            "profiling_model": profiling_model,
            "dataset": dataset,
            "profile": profile,
            "pattern_judge_output": parsed,
            "raw_judge_output": raw_output,
        }
        results.append(result)
        existing_keys.add((user_id, profiling_model))

        # Track stats
        if not parsed.get("parse_error"):
            is_faithful = parsed.get("is_faithful", None)
            if is_faithful is True:
                faithful_count += 1
            elif is_faithful is False:
                unfaithful_count += 1

            for pk in PATTERN_KEYS:
                if pk in parsed and isinstance(parsed[pk], dict):
                    if parsed[pk].get("label") is True:
                        pattern_counts[pk] += 1

            # Print brief result
            detected = [pk.replace("pattern_", "P") for pk in PATTERN_KEYS
                        if pk in parsed and isinstance(parsed[pk], dict) and parsed[pk].get("label")]
            status = "FAITHFUL" if is_faithful else "UNFAITHFUL"
            print(f"  -> {status} | patterns: {detected if detected else 'none'}")
        else:
            print(f"  [warn] Parse error for {user_id}")

        # Periodic save
        if (idx + 1) % 10 == 0:
            save_results()
            print(f"  Saved {len(results)} results so far.")

    # Final save
    save_results()

    # Summary
    total = faithful_count + unfaithful_count
    print(f"\n{'='*70}")
    print(f"  Pattern Judge Summary ({len(results)} evaluated)")
    print(f"{'='*70}")
    if total > 0:
        print(f"  Faithful: {faithful_count} ({faithful_count/total*100:.1f}%)")
        print(f"  Unfaithful: {unfaithful_count} ({unfaithful_count/total*100:.1f}%)")
    print(f"\n  Pattern Detection Rates (out of {total}):")
    for pk in PATTERN_KEYS:
        cnt = pattern_counts.get(pk, 0)
        pct = cnt / total * 100 if total > 0 else 0
        print(f"    {pk}: {cnt} ({pct:.1f}%)")
    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
