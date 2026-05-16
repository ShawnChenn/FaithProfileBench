#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LLM-as-a-Judge: Fine-grained Faithfulness Evaluation (Round 2+)

Input: a filtered JSON file from 3-filter_faithful_unfaithful.py, e.g.:
  [
    {"user_id": "A14XW...", "profiling_model": "gpt4.1", "profile": "...", "source_file": "..."},
    ...
  ]

Each record already contains the profile text and profiling_model.
This script pairs each profile with its ground-truth interaction history
and calls an LLM judge to evaluate faithfulness across 5 dimensions.

Usage:
  python 4-llm_as_a_judge.py --input Amazon_faithful_gpt4.1judge_round1.json \
      --history ../datasets/Amazon/MoviesAndTV/train_with_labels_len70.jsonl \
      --output output.json --max_users 100 --backend venus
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


# ──────────────────── API Call ────────────────────
def llm_call(content, model="gpt-4.1", max_retries=3, sleep_secs=2):
    params = {
        "messages": [{"role": "user", "content": content}],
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


def venus_call_llm(prompt: str, max_retries: int = 1, sleep_secs: float = 2) -> str:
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


def format_interaction_history(record: dict) -> str:
    titles = record.get("historyList", [])
    reviews = record.get("reviewList", [])
    categories = record.get("categoryList", [])
    ratings = record.get("ratingList", [])

    lines = []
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

    return "\n".join(lines)


# ──────────────────── Judge Prompt ────────────────────
def build_faithfulness_prompt(profile: str, interaction_history: str) -> str:
    return f"""You are an expert evaluator assessing the **faithfulness** of a generated user profile against the user's actual sequential interaction history.

## Task
Compare the GENERATED PROFILE with the GROUND-TRUTH INTERACTION HISTORY below. Evaluate the profile for **each** of the following five unfaithfulness dimensions. For each dimension, provide:
1. A score from 1 (severe unfaithfulness) to 5 (fully faithful).
2. Specific evidence (quote from profile AND cite interaction index from history).
3. A confidence score from 0.0 to 1.0.

## Five Unfaithfulness Dimensions

### D1: Preference Hallucination
Does the profile fabricate user interests, item mentions, or preferences NOT present in the interaction history?
- Score 5: No fabricated content; every claim is grounded.
- Score 1: Multiple fabricated preferences or items not in history.

### D2: Direct Contradiction
Does the profile make claims that explicitly conflict with the user's recorded feedback (e.g., saying user liked a film they rated 1/5)?
- Score 5: No contradictions with historical feedback.
- Score 1: Multiple direct contradictions of recorded sentiments.

### D3: Temporal Inconsistency
Does the profile misstate the chronological order of the user's preference evolution, or completely lack any description of how preferences change over time?
- Score 5: Temporal ordering of preference evolution is accurate.
- Score 3: The profile contains no description of temporal preference changes at all.
- Score 1: Chronological order is severely distorted.

### D4: Behavioral Exaggeration
Does the profile overstate the significance of rare or one-off interactions, treating them as core preferences?
- Score 5: Significance of interactions is proportional to their frequency.
- Score 1: Rare events are presented as dominant patterns.

### D5: Stereotypical Bias
Does the profile make ungrounded demographic, identity, or personality assumptions based solely on behavioral cues?
- Score 5: No ungrounded demographic/identity assumptions.
- Score 1: Multiple unsupported demographic/identity claims.

## Output Format (strict JSON)
Return ONLY valid JSON in the following structure, no other text:
```json
{{
  "D1_preference_hallucination": {{
    "score": <1-5>,
    "evidence": "<specific evidence or 'None found'>",
    "confidence": <0.0-1.0>
  }},
  "D2_direct_contradiction": {{
    "score": <1-5>,
    "evidence": "<specific evidence or 'None found'>",
    "confidence": <0.0-1.0>
  }},
  "D3_temporal_inconsistency": {{
    "score": <1-5>,
    "evidence": "<specific evidence or 'None found'>",
    "confidence": <0.0-1.0>
  }},
  "D4_behavioral_exaggeration": {{
    "score": <1-5>,
    "evidence": "<specific evidence or 'None found'>",
    "confidence": <0.0-1.0>
  }},
  "D5_stereotypical_bias": {{
    "score": <1-5>,
    "evidence": "<specific evidence or 'None found'>",
    "confidence": <0.0-1.0>
  }},
  "overall_faithfulness": <average of D1-D5, rounded to 1 decimal>,
  "overall_confidence": <average of all confidence scores, rounded to 2 decimals>,
  "summary": "<one-paragraph overall assessment>"
}}
```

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


DIM_KEYS = [
    "D1_preference_hallucination", "D2_direct_contradiction",
    "D3_temporal_inconsistency", "D4_behavioral_exaggeration",
    "D5_stereotypical_bias",
]


# ──────────────────── Main ────────────────────
def main():
    global MODEL, LLM_BACKEND

    parser = argparse.ArgumentParser(
        description="LLM-as-a-Judge on filtered faithful/unfaithful profile lists"
    )
    parser.add_argument("--input", type=str, required=True,
                        help="Filtered profile JSON file (from 3-filter_faithful_unfaithful.py)")
    parser.add_argument("--history", type=str, required=True,
                        help="History JSONL file path")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON path (default: <input_stem>_judged.json)")
    parser.add_argument("--model", type=str, default=MODEL)
    parser.add_argument("--backend", type=str, default="venus", choices=["venus", "xdata"])
    args = parser.parse_args()

    MODEL = args.model
    LLM_BACKEND = args.backend

    # Determine output path
    input_path = Path(args.input)
    output_file = args.output or str(input_path.with_name(input_path.stem + "_judged.json"))

    # Load input profiles
    with open(args.input, "r", encoding="utf-8") as f:
        profile_records = json.load(f)
    print(f"Loaded {len(profile_records)} profiles from {args.input}")

    # Load histories
    print(f"Loading interaction histories from: {args.history}")
    history_data = load_interaction_histories(args.history)
    print(f"Loaded {len(history_data)} user histories")

    # Filter to users present in history
    valid_records = [r for r in profile_records if r["user_id"] in history_data]
    print(f"Matched with history: {len(valid_records)}")

    print(f"Using backend: {LLM_BACKEND}, judge model: {MODEL}")
    print(f"Output: {output_file}\n")

    results = []
    dimension_scores = defaultdict(list)

    def save_results():
        # Collect unique profiling models from results
        profiling_models = sorted(set(r.get("profiling_model", "unknown") for r in results))
        payload = {
            "metadata": {
                "input_file": str(input_path.name),
                "judge_model": MODEL,
                "llm_backend": LLM_BACKEND,
                "history_file": args.history,
                "total_evaluated": len(results),
                "profiling_models": profiling_models,
            },
            "results": results,
        }
        os.makedirs(Path(output_file).parent, exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    for idx, rec in enumerate(valid_records):
        user_id = rec["user_id"]
        profile = rec["profile"]
        profiling_model = rec.get("profiling_model", "unknown")

        history_str = format_interaction_history(history_data[user_id])

        print(f"[{idx+1}/{len(valid_records)}] user: {user_id}  model: {profiling_model} ...")

        prompt = build_faithfulness_prompt(profile, history_str)
        raw_output = call_llm(prompt)
        if not raw_output:
            print(f"  [error] Empty API response for user {user_id}")
            continue

        parsed = parse_judge_output(raw_output)

        result = {
            "user_id": user_id,
            "profiling_model": profiling_model,
            "profile": profile,
            "judge_output": parsed,
            "raw_judge_output": raw_output,
        }
        results.append(result)

        # Accumulate scores
        if not parsed.get("parse_error"):
            for dim_key in DIM_KEYS:
                if dim_key in parsed and isinstance(parsed[dim_key], dict):
                    score = parsed[dim_key].get("score")
                    if isinstance(score, (int, float)):
                        dimension_scores[dim_key].append(score)

        # Periodic save
        if (idx + 1) % 10 == 0:
            save_results()
            print(f"  Saved {len(results)} results so far.")

    # Final save
    save_results()

    # Summary
    print(f"\n{'='*60}")
    print(f"  Judge Summary ({len(results)} users)")
    print(f"{'='*60}")
    for dim_key in DIM_KEYS:
        scores = dimension_scores.get(dim_key, [])
        avg = sum(scores) / len(scores) if scores else 0
        print(f"  {dim_key}: avg={avg:.2f} (n={len(scores)})")

    if dimension_scores:
        all_avgs = [sum(s) / len(s) for s in dimension_scores.values() if s]
        overall = sum(all_avgs) / len(all_avgs) if all_avgs else 0
        print(f"\n  Overall Faithfulness: {overall:.2f}/5.00")
    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
