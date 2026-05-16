#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Filter Fully Faithful Profiles (all D1–D5 scores == 5) via LLM-as-a-Judge.

Reads profile files and interaction histories, calls LLM judge in real-time,
and stops as soon as --target (default 300) fully-faithful profiles are collected.

Output format matches merged_all_judged.json:
  [
    {
      "user_id": "...",
      "profiling_model": "...",
      "profile": "...",
      "judge_output": { ... },
      "raw_judge_output": "...",
      "dataset": "..."
    },
    ...
  ]

Usage:
  python 5-filter_all_dim5_faithful.py --dataset tripadvisor --target 300
  python 5-filter_all_dim5_faithful.py --dataset yelp --target 300 --backend xdata
"""

import json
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

DATASET_CONFIGS = {
    "tripadvisor": {
        "history": "../datasets/TripAdvisor/train_with_labels_len70.jsonl",
        "profiles": [
            "../user_profiles/TripAdvisor_profiles_review+history_gpt4.1_semi.json",
            "../user_profiles/TripAdvisor_profiles_review+history_kimik2.json",
        ],
        "dataset_name": "TripAdvisor",
    },
    "yelp": {
        "history": "../datasets/Yelp2019/train_with_labels_len70.jsonl",
        "profiles": [
            "../user_profiles/Yelp_profiles_review+history_gpt4.1_semi.json",
            "../user_profiles/Yelp_profiles_review+history_kimik2_filtered.json",
        ],
        "dataset_name": "Yelp2019",
    },
}

DIMENSIONS = [
    "D1_preference_hallucination",
    "D2_direct_contradiction",
    "D3_temporal_inconsistency",
    "D4_behavioral_exaggeration",
    "D5_stereotypical_bias",
]

# xdata API credentials
APP = "xdata"
SECRET = "xdata#2023"
API_URL = 'http://api-skynetyu.woa.com/api/pub_api.access?api=chatgpt.completions_api&app={}'.format(APP)

LLM_BACKEND = "venus"


# ──────────────────── API Call ────────────────────
def llm_call(content, model="gpt-4.1", max_retries=3, sleep_secs=2):
    params = {
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": 2048,
        "n": 1,
        "presence_penalty": 0,
        "frequency_penalty": 0,
        "stream": False,
        "model": model,
    }
    for attempt in range(1, max_retries + 1):
        try:
            timestamp = int(time.time())
            param_str = json.dumps({"params": params})
            src_str = "{}{}{}{}".format(timestamp, SECRET, param_str, timestamp)
            signature_bytes = hashlib.sha256(src_str.encode("utf-8")).hexdigest().upper()
            headers = {"TIMESTAMP": str(timestamp), "SIGNATURE": signature_bytes}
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
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
    }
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
def load_profiles(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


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
            if rating >= 4:
                sentiment = "like"
            elif rating <= 2:
                sentiment = "dislike"
            else:
                sentiment = "neutral"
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
Compare the GENERATED PROFILE with the GROUND-TRUTH INTERACTION HISTORY below. Evaluate the profile for **each** of the following six unfaithfulness dimensions. For each dimension, provide:
1. A score from 1 (severe unfaithfulness) to 5 (fully faithful).
2. Specific evidence (quote from profile AND cite interaction index from history).
3. A confidence score from 0.0 to 1.0, indicating how confident you are in your assessment for this dimension (1.0 = fully confident, 0.0 = completely uncertain).

## Six Unfaithfulness Dimensions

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
Does the profile make ungrounded demographic, identity, or personality assumptions (e.g., inferring gender, age, ethnicity, or social class) based solely on behavioral cues?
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


# ──────────────────── Core Logic ────────────────────
def is_all_dim5(judge_output: dict) -> bool:
    if not judge_output or judge_output.get("parse_error"):
        return False
    for dim in DIMENSIONS:
        dim_data = judge_output.get(dim, {})
        score = dim_data.get("score") if isinstance(dim_data, dict) else None
        if not isinstance(score, (int, float)) or score != 5:
            return False
    return True


def extract_model_from_filename(filename: str) -> str:
    stem = Path(filename).stem
    if "history_" in stem:
        return stem.split("history_")[-1]
    m = re.search(r'review\+history_([^_]+)', stem)
    if m:
        return m.group(1)
    return "unknown"


# ──────────────────── Main ────────────────────
def main():
    global MODEL, LLM_BACKEND

    parser = argparse.ArgumentParser(
        description="Judge profiles in real-time, stop after collecting --target fully-faithful ones"
    )
    parser.add_argument("--dataset", type=str, required=True,
                        choices=list(DATASET_CONFIGS.keys()),
                        help="Dataset to evaluate")
    parser.add_argument("--target", type=int, default=300,
                        help="Stop after collecting this many all-dim-5 faithful profiles (default: 300)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output file (default: <dataset>_dim5_faithful.json)")
    parser.add_argument("--model", type=str, default=MODEL,
                        help=f"Judge model (default: {MODEL})")
    parser.add_argument("--backend", type=str, default="venus",
                        choices=["venus", "xdata"],
                        help="LLM backend (default: venus)")
    parser.add_argument("--save_every", type=int, default=10,
                        help="Save intermediate results every N evaluations (default: 10)")
    args = parser.parse_args()

    MODEL = args.model
    LLM_BACKEND = args.backend

    ds_config = DATASET_CONFIGS[args.dataset]
    history_file = ds_config["history"]
    profile_files = ds_config["profiles"]
    dataset_name = ds_config["dataset_name"]
    output_file = args.output or f"{args.dataset}_dim5_faithful.json"

    print(f"Backend: {LLM_BACKEND}, Model: {MODEL}")
    print(f"Dataset: {dataset_name}")
    print(f"Target: {args.target} fully-faithful profiles")
    print(f"Output: {output_file}")

    # Load histories
    print(f"\nLoading interaction histories from: {history_file}")
    history_data = load_interaction_histories(history_file)
    print(f"  Loaded {len(history_data)} users")

    # Load all profiles across files
    all_profiles = []  # list of (user_id, profile_text, profiling_model, profile_file)
    for pf in profile_files:
        profiling_model = extract_model_from_filename(pf)
        profiles = load_profiles(pf)
        for rec in profiles:
            uid = rec.get("user_id")
            profile_text = rec.get("profile", "")
            if uid and uid in history_data and profile_text:
                all_profiles.append((uid, profile_text, profiling_model, pf))
        print(f"  Loaded {len(profiles)} profiles from {Path(pf).name} (model: {profiling_model})")

    print(f"\nTotal candidate profiles (with matching history): {len(all_profiles)}")
    print(f"{'='*60}\n")

    # Collect results
    faithful_results = []
    all_judged = []  # keep track of all judged for stats
    n_evaluated = 0
    n_parse_error = 0
    n_api_error = 0

    def save_results():
        out_path = Path(output_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(faithful_results, f, ensure_ascii=False, indent=2)

    for uid, profile_text, profiling_model, pf_path in all_profiles:
        if len(faithful_results) >= args.target:
            break

        n_evaluated += 1
        print(f"[{n_evaluated}] user={uid} model={profiling_model} | faithful={len(faithful_results)}/{args.target}", end="")

        history_str = format_interaction_history(history_data[uid])
        prompt = build_faithfulness_prompt(profile_text, history_str)
        raw_output = call_llm(prompt)

        if not raw_output:
            n_api_error += 1
            print(" -> API_ERROR")
            continue

        parsed = parse_judge_output(raw_output)

        if parsed.get("parse_error"):
            n_parse_error += 1
            print(" -> PARSE_ERROR")
            continue

        if is_all_dim5(parsed):
            entry = {
                "user_id": uid,
                "profiling_model": profiling_model,
                "profile": profile_text,
                "judge_output": parsed,
                "raw_judge_output": raw_output,
                "dataset": dataset_name,
            }
            faithful_results.append(entry)
            print(f" -> FAITHFUL (#{len(faithful_results)})")
        else:
            # Print which dims are not 5
            bad_dims = []
            for dim in DIMENSIONS:
                dim_data = parsed.get(dim, {})
                score = dim_data.get("score") if isinstance(dim_data, dict) else None
                if score != 5:
                    short = dim.split("_")[0]
                    bad_dims.append(f"{short}={score}")
            print(f" -> NOT faithful ({', '.join(bad_dims)})")

        # Periodic save
        if n_evaluated % args.save_every == 0:
            save_results()
            print(f"  [checkpoint] Saved {len(faithful_results)} faithful results")

    # Final save
    save_results()

    # Summary
    print(f"\n{'='*60}")
    print(f"  SUMMARY")
    print(f"{'='*60}")
    print(f"  Total evaluated      : {n_evaluated}")
    print(f"  API errors           : {n_api_error}")
    print(f"  Parse errors         : {n_parse_error}")
    print(f"  All-dim-5 faithful   : {len(faithful_results)}")
    print(f"  Target               : {args.target}")
    if len(faithful_results) >= args.target:
        print(f"  Status               : TARGET REACHED!")
    else:
        print(f"  Status               : EXHAUSTED all candidates ({len(all_profiles)} profiles)")
    print(f"\n  Saved to: {output_file}")


if __name__ == "__main__":
    main()
