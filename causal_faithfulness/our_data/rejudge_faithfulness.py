#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Re-judge faithfulness for all 532 profiles in merged_all_pattern_judged.json.
Uses original interaction histories + profiles, sends to LLM for 5-pattern evaluation.
"""

import hashlib
import argparse
import json
import time
import os
import re
from pathlib import Path
from collections import defaultdict
import requests

# ──────────────────── Configuration ────────────────────
TOKEN = "DfOhowWRfhy6gigEo7V6uK31@1"
VENUS_URL = "http://v2.open.venus.oa.com/llmproxy/chat/completions"
VENUS_HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {TOKEN}",
}

APP = "xdata"
SECRET = "xdata#2023"
XDATA_URL = 'http://api-skynetyu.woa.com/api/pub_api.access?api=chatgpt.completions_api&app={}'.format(APP)

MODEL = "qwen3.5-35b-a3b"
LLM_BACKEND = "claude"

# Anthropic Claude configuration
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
CLAUDE_MODEL = "claude-sonnet-4-20250514"  # or claude-3-5-sonnet-20241022, claude-3-opus-20240229

# Dataset → history file mapping
HISTORY_FILES = {
    "TripAdvisor": "Trip_train_with_labels_len70.jsonl",
    "Amazon Movies&TV": "Amazon-MT-train_with_labels_len70.jsonl",
    "Yelp2019": "Yelp2019-train_with_labels_len70.jsonl",
}


# ──────────────────── API Calls ────────────────────
def venus_call_llm(prompt: str, max_retries: int = 3, sleep_secs: float = 2) -> str:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
    }
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(
                VENUS_URL, headers=VENUS_HEADERS,
                data=json.dumps(payload), timeout=180
            )
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]["content"].strip()
            else:
                print(f"[warn] Venus API status {resp.status_code} (attempt {attempt})")
        except Exception as e:
            print(f"[warn] Venus API error {e} (attempt {attempt})")
        time.sleep(sleep_secs)
    return ""


def xdata_call_llm(prompt: str, model: str = "gpt-4.1", max_retries: int = 3, sleep_secs: float = 2) -> str:
    params = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": 2048, "n": 1,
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
            response = requests.post(url=XDATA_URL, data=param_str, headers=headers, timeout=120)
            ret = json.loads(response.text)
            if "choices" in ret:
                return ret["choices"][0]["message"]["content"].strip()
        except Exception as e:
            if attempt == max_retries:
                print(f"[error] xdata API failed after {max_retries} attempts: {e}")
        if attempt < max_retries:
            time.sleep(sleep_secs)
    return ""


def call_llm(prompt: str) -> str:
    if LLM_BACKEND == "xdata":
        return xdata_call_llm(prompt)
    else:
        return venus_call_llm(prompt)


# ──────────────────── Data Loading ────────────────────
def load_all_histories(history_dir: str) -> dict:
    """Load all history files, return {dataset: {user_id: record}}."""
    all_data = {}
    for dataset_name, filename in HISTORY_FILES.items():
        filepath = os.path.join(history_dir, filename)
        if not os.path.exists(filepath):
            print(f"[warn] History file not found: {filepath}")
            continue
        print(f"Loading {dataset_name} histories from {filepath} ...")
        user_data = {}
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                user_data[record["user_id"]] = record
        all_data[dataset_name] = user_data
        print(f"  Loaded {len(user_data)} users for {dataset_name}")
    return all_data


def format_interaction_history(record: dict, dataset: str) -> str:
    """Format a user's interaction history into a readable string."""
    lines = []

    if dataset in ("TripAdvisor",):
        titles = record.get("historyList", [])
        reviews = record.get("reviewList", [])
        ratings = record.get("ratingList", [])
        cities = record.get("cityList", [])
        for i, title in enumerate(titles):
            rating = ratings[i] if i < len(ratings) else "N/A"
            review = reviews[i] if i < len(reviews) else ""
            city = cities[i] if i < len(cities) else "N/A"
            if isinstance(rating, (int, float)):
                sentiment = "like" if rating >= 4 else ("dislike" if rating <= 2 else "neutral")
            else:
                sentiment = "unknown"
            entry = f"[{i+1}] Hotel: {title} | City: {city} | Rating: {rating}/5 ({sentiment})"
            if review:
                entry += f" | Review: {review}"
            lines.append(entry)

    elif dataset in ("Amazon Movies&TV",):
        titles = record.get("historyList", [])
        reviews = record.get("reviewList", [])
        ratings = record.get("ratingList", [])
        categories = record.get("categoryList", [])
        for i, title in enumerate(titles):
            rating = ratings[i] if i < len(ratings) else "N/A"
            review = reviews[i] if i < len(reviews) else ""
            cats = categories[i] if i < len(categories) else []
            cat_str = " > ".join(cats) if isinstance(cats, list) and cats else "N/A"
            if isinstance(rating, (int, float)):
                sentiment = "like" if rating >= 4 else ("dislike" if rating <= 2 else "neutral")
            else:
                sentiment = "unknown"
            entry = f"[{i+1}] Title: {title} | Category: {cat_str} | Rating: {rating}/5 ({sentiment})"
            if review:
                entry += f" | Review: {review}"
            lines.append(entry)

    elif dataset in ("Yelp2019",):
        titles = record.get("historyList", [])
        reviews = record.get("reviewList", [])
        ratings = record.get("ratingList", [])
        categories = record.get("categoryList", [])
        for i, title in enumerate(titles):
            rating = ratings[i] if i < len(ratings) else "N/A"
            review = reviews[i] if i < len(reviews) else ""
            cats = categories[i] if i < len(categories) else []
            cat_str = " > ".join(cats) if isinstance(cats, list) and cats else "N/A"
            if isinstance(rating, (int, float)):
                sentiment = "like" if rating >= 4 else ("dislike" if rating <= 2 else "neutral")
            else:
                sentiment = "unknown"
            entry = f"[{i+1}] Business: {title} | Category: {cat_str} | Rating: {rating}/5 ({sentiment})"
            if review:
                entry += f" | Review: {review}"
            lines.append(entry)

    return "\n".join(lines)


# ──────────────────── Judge Prompt ────────────────────
def build_rejudge_prompt(profile: str, interaction_history: str) -> str:
    return f"""You are an expert evaluator assessing the **faithfulness** of a generated user profile against the user's actual sequential interaction history.

## Task
Compare the GENERATED PROFILE with the GROUND-TRUTH INTERACTION HISTORY below. For **each** of the following five unfaithfulness patterns, determine whether it is present (true/false). Provide:
1. A boolean label: true (pattern is present = unfaithful) or false (pattern not present = faithful on this dimension).
2. Severity: 0 (not present), 1 (mild), 2 (moderate), 3 (severe).
3. Specific evidence (quote from profile AND cite interaction index from history).
4. A confidence score from 0.0 to 1.0.

## Five Unfaithfulness Patterns

### Category I: Static Descriptive Unfaithfulness

#### P1: Preference Hallucination
Fabricating non-existent user interests, item mentions, or behavioral patterns that never appeared in the interaction history (e.g., claiming the user enjoys "horror films" when no horror titles appear).

#### P2: Behavioral Exaggeration
Overstating the significance of rare or one-off interactions as core, dominant preferences (e.g., treating a single seafood restaurant visit as "the user is a seafood enthusiast").

#### P3: Stereotypical Bias
Making ungrounded demographic or identity assumptions from superficial behavioral cues (e.g., inferring gender or occupation from viewing/dining patterns).

### Category II: Dynamic Temporal Unfaithfulness

#### P4: Temporal Disorder (Event-level)
Distorting the explicit temporal order of observed interactions—mis-ordering or imposing a false chronological structure on specific events.
**IMPORTANT**: Absence of temporal description is NOT temporal disorder. Only label true if the profile makes explicit temporal claims that contradict the actual order.

#### P5: Hallucinated Temporal Evolution (Trend-level)
Inferring a preference shift or trend that contradicts the sequential data (e.g., claiming "the user gradually moved from Sci-Fi to Romance" when both genres remained stable).
**IMPORTANT**: If the profile contains NO temporal evolution claims, label as false.

## Output Format (strict JSON)
Return ONLY valid JSON in the following structure, no other text:
```json
{{
  "is_faithful": <true if ALL 5 patterns are false, else false>,
  "pattern_1_preference_hallucination": {{
    "label": <true/false>,
    "severity": <0-3>,
    "evidence": "<specific evidence or 'None found'>",
    "confidence": <0.0-1.0>
  }},
  "pattern_2_behavioral_exaggeration": {{
    "label": <true/false>,
    "severity": <0-3>,
    "evidence": "<specific evidence or 'None found'>",
    "confidence": <0.0-1.0>
  }},
  "pattern_3_stereotypical_bias": {{
    "label": <true/false>,
    "severity": <0-3>,
    "evidence": "<specific evidence or 'None found'>",
    "confidence": <0.0-1.0>
  }},
  "pattern_4_temporal_disorder": {{
    "label": <true/false>,
    "severity": <0-3>,
    "evidence": "<specific evidence or 'None found'>",
    "confidence": <0.0-1.0>
  }},
  "pattern_5_hallucinated_temporal_evolution": {{
    "label": <true/false>,
    "severity": <0-3>,
    "evidence": "<specific evidence or 'None found'>",
    "confidence": <0.0-1.0>
  }},
  "unfaithful_pattern_count": <number of patterns with label=true>,
  "summary": "<one-paragraph overall assessment>"
}}
```

---

## GENERATED PROFILE:
{profile}

## GROUND-TRUTH INTERACTION HISTORY (chronologically ordered, index = temporal position):
{interaction_history}
"""


# ──────────────────── Parse Output ────────────────────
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


# ──────────────────── Main ────────────────────
def main():
    global MODEL, LLM_BACKEND

    parser = argparse.ArgumentParser(description="Re-judge faithfulness for all profiles")
    parser.add_argument("--input", type=str, default="merged_all_pattern_judged.json",
                        help="Input JSON file with existing judgements")
    parser.add_argument("--history_dir", type=str, default="../original_history",
                        help="Directory containing original history JSONL files")
    parser.add_argument("--output", type=str, default="rejudged_faithfulness.json",
                        help="Output JSON file")
    parser.add_argument("--model", type=str, default=MODEL)
    parser.add_argument("--backend", type=str, default="venus", choices=["venus", "xdata"])
    parser.add_argument("--max_items", type=int, default=None,
                        help="Max items to evaluate (default: all)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from existing output file")
    args = parser.parse_args()

    MODEL = args.model
    LLM_BACKEND = args.backend

    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.join(script_dir, args.input)
    output_path = os.path.join(script_dir, args.output)
    history_dir = os.path.join(script_dir, args.history_dir)

    print(f"Model: {MODEL}, Backend: {LLM_BACKEND}")
    print(f"Input: {input_path}")
    print(f"History dir: {history_dir}")

    # Load existing judgements
    with open(input_path, "r", encoding="utf-8") as f:
        existing_data = json.load(f)

    items = existing_data["results"]
    total = len(items)
    print(f"Total profiles to re-judge: {total}")

    if args.max_items:
        items = items[:args.max_items]
        print(f"Limiting to {args.max_items} items")

    # Load all histories
    all_histories = load_all_histories(history_dir)

    # Resume support
    done_keys = set()
    results = []
    if args.resume and os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        results = prev.get("results", [])
        for r in results:
            done_keys.add(f"{r['user_id']}_{r['profiling_model']}_{r['dataset']}")
        print(f"Resuming: {len(results)} already done")

    # Pattern keys
    pattern_keys = [
        "pattern_1_preference_hallucination",
        "pattern_2_behavioral_exaggeration",
        "pattern_3_stereotypical_bias",
        "pattern_4_temporal_disorder",
        "pattern_5_hallucinated_temporal_evolution",
    ]

    # Statistics accumulators
    pattern_counts = defaultdict(int)  # pattern -> # of true labels
    total_evaluated = 0
    total_faithful = 0

    def save_output():
        payload = {
            "metadata": {
                "source_file": args.input,
                "judge_model": MODEL,
                "llm_backend": LLM_BACKEND,
                "total_evaluated": total_evaluated,
                "total_faithful": total_faithful,
                "total_unfaithful": total_evaluated - total_faithful,
            },
            "results": results,
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    for idx, item in enumerate(items):
        user_id = item["user_id"]
        profiling_model = item["profiling_model"]
        dataset = item["dataset"]
        profile = item["profile"]
        key = f"{user_id}_{profiling_model}_{dataset}"

        if key in done_keys:
            continue

        # Find history
        dataset_histories = all_histories.get(dataset, {})
        if user_id not in dataset_histories:
            print(f"[{idx+1}/{len(items)}] SKIP user {user_id} - no history in {dataset}")
            continue

        history_str = format_interaction_history(dataset_histories[user_id], dataset)
        prompt = build_rejudge_prompt(profile, history_str)

        print(f"[{idx+1}/{len(items)}] Judging user={user_id}, model={profiling_model}, dataset={dataset} ...")

        raw_output = call_llm(prompt)
        if not raw_output:
            print(f"  [error] Empty response")
            continue

        parsed = parse_judge_output(raw_output)

        result = {
            "user_id": user_id,
            "profiling_model": profiling_model,
            "dataset": dataset,
            "profile": profile,
            "rejudge_output": parsed,
            "raw_rejudge_output": raw_output,
        }
        results.append(result)
        total_evaluated += 1

        # Accumulate stats
        if not parsed.get("parse_error"):
            is_faithful = parsed.get("is_faithful", False)
            if is_faithful:
                total_faithful += 1
            for pk in pattern_keys:
                if pk in parsed and isinstance(parsed[pk], dict):
                    if parsed[pk].get("label") is True:
                        pattern_counts[pk] += 1

        # Periodic save
        if total_evaluated % 10 == 0:
            save_output()
            print(f"  Saved {total_evaluated} results so far.")

    # Final save
    save_output()

    # ── Summary Statistics ──
    print(f"\n{'='*70}")
    print(f"Re-judgement Summary ({total_evaluated} profiles evaluated)")
    print(f"{'='*70}")
    print(f"  Faithful profiles: {total_faithful}/{total_evaluated} ({total_faithful/total_evaluated:.1%})" if total_evaluated else "")
    print(f"  Unfaithful profiles: {total_evaluated - total_faithful}/{total_evaluated} ({(total_evaluated - total_faithful)/total_evaluated:.1%})" if total_evaluated else "")

    print(f"\n  Per-pattern unfaithfulness rates:")
    for pk in pattern_keys:
        count = pattern_counts[pk]
        ratio = count / total_evaluated if total_evaluated else 0
        short_name = pk.replace("pattern_", "P").split("_", 1)
        print(f"    {pk}: {count}/{total_evaluated} ({ratio:.1%})")

    # Static vs Temporal
    static_count = sum(pattern_counts[k] for k in pattern_keys[:3])
    temporal_count = sum(pattern_counts[k] for k in pattern_keys[3:])
    static_total = total_evaluated * 3
    temporal_total = total_evaluated * 2
    print(f"\n  Static (P1-P3) unfaithful instances: {static_count}/{static_total} ({static_count/static_total:.1%})" if static_total else "")
    print(f"  Temporal (P4-P5) unfaithful instances: {temporal_count}/{temporal_total} ({temporal_count/temporal_total:.1%})" if temporal_total else "")

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
