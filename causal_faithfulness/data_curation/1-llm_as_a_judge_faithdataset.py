#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LLM-as-a-Judge: Fine-grained Faithfulness Evaluation for User Profiles

Evaluates generated user profiles against ground-truth interaction histories
across six unfaithfulness dimensions:
  1. Preference Hallucination – fabricating non-existent interests/interactions
  2. Direct Contradiction – claims conflicting with historical feedback
  3. Temporal Inconsistency – misstating chronological order or preference drift
  4. Behavioral Exaggeration – overstating significance of rare interactions
  5. Stereotypical Bias – ungrounded demographic/identity assumptions
"""

import json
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
# deepseek-v3.1-terminus
# glm-5

# DATASET_CONFIGS = {
#     "amazon": {
#         "history": "../datasets/Amazon/MoviesAndTV/train_with_labels_len70.jsonl",
#         "profiles": [
#             "../user_profiles/amazon_profiles_review+history_gpt4o_V2.json",
#             "../user_profiles/amazon_profiles_review+history_gpto4mini_v2.json",
#             "../user_profiles/amazon_profiles_review+history_mistral.json",
#             "../user_profiles/amazon_profiles_review+history_qwen3_8b_v2_cleaned.json",
#             "../user_profiles/amazon_profiles_review+history_gpt4.1_narrative.json",
#         ],
#     },
#     "tripadvisor": {
#         "history": "../datasets/TripAdvisor/train_with_labels_len70.jsonl",
#         "profiles": [
#             "../user_profiles/TripAdvisor_profiles_review+history_4o_semi.json",
#             "../user_profiles/TripAdvisor_profiles_review+history_Mistral7b.json",
#             "../user_profiles/TripAdvisor_profiles_review+history_gemma27b.json",
#             "../user_profiles/TripAdvisor_profiles_review+history_gpt4.1_semi.json",
#             "../user_profiles/TripAdvisor_profiles_review+history_kimik2.json",
#             "../user_profiles/TripAdvisor_profiles_review+history_qwen3_32b_v2_cleaned.json",
#         ],
#     },
#     "yelp": {
#         "history": "../datasets/Yelp2019/train_with_labels_len70.jsonl",
#         "profiles": [
#             "../user_profiles/Yelp_profiles_review+history_4o_semi.json",
#             "../user_profiles/Yelp_profiles_review+history_gemma27b_filtered.json",
#             "../user_profiles/Yelp_profiles_review+history_gpt4.1_semi.json",
#             "../user_profiles/Yelp_profiles_review+history_kimik2_filtered.json",
#             "../user_profiles/Yelp_profiles_review+history_mistra7b.json",
#             "../user_profiles/Yelp_profiles_review+history_qwen3_32b_cleaned.json",
#         ],
#     },
# }

DATASET_CONFIGS = {
    "tripadvisor": {
        "history": "../datasets/TripAdvisor/train_with_labels_len70.jsonl",
        "profiles": [
            "../user_profiles/TripAdvisor_profiles_review+history_gpt4.1_semi.json",
            "../user_profiles/TripAdvisor_profiles_review+history_kimik2.json",
        ],
    },
    "yelp": {
        "history": "../datasets/Yelp2019/train_with_labels_len70.jsonl",
        "profiles": [
            "../user_profiles/Yelp_profiles_review+history_gpt4.1_semi.json",
            "../user_profiles/Yelp_profiles_review+history_kimik2_filtered.json",
        ],
    },
}

HISTORY_FILE = DATASET_CONFIGS["yelp"]["history"]
MODEL_DEFAULT = MODEL

# xdata API credentials

# ──────────────────── API Call ────────────────────


# gpt-3.5-turbo 
# gpt-4-turbo 
# gpt-4o
# gpt-4o-mini
# GPT-4.1

# gpt-4.1 
# gpt-4.1-nano 
# o4-mini 
# deepseek-r1-ls-z2
APP = "xdata"
SECRET = "xdata#2023"
API_URL = 'http://api-skynetyu.woa.com/api/pub_api.access?api=chatgpt.completions_api&app={}'.format(APP)

def llm_call(content, model="gpt-4.1", max_retries=3, sleep_secs=2):
    """Call xdata API with retry logic."""
    params = {
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": 2048,
        "n": 1,
        "presence_penalty": 0,
        "frequency_penalty": 0,
        "stream": False,
        "model": model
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
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
    }
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(
                URL, headers=HEADERS, data=json.dumps(payload), timeout=180
            )
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]["content"].strip()
            else:
                print(f"[warn] API status {resp.status_code} (attempt {attempt})")
        except Exception as e:
            print(f"[warn] API error {e} (attempt {attempt})")
        time.sleep(sleep_secs)
    return ""


# LLM backend switch: "venus" or "xdata"
LLM_BACKEND = "venus"

def call_llm(prompt: str, max_retries: int = 3, sleep_secs: float = 2) -> str:
    """Dispatch to xdata or venus based on LLM_BACKEND."""
    if LLM_BACKEND == "xdata":
        return llm_call(prompt)
    else:
        return venus_call_llm(prompt, max_retries=max_retries, sleep_secs=sleep_secs)


# ──────────────────── Data Loading ────────────────────
def load_profiles(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_interaction_histories(path: str) -> dict:
    """Load JSONL interaction histories, keyed by user_id."""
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
    """Format a user's raw interaction history into a readable string."""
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

        # Map rating to sentiment label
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
    """Try to extract JSON from LLM output."""
    # Strip markdown code fences if present
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first and last ``` lines
        start = 1 if lines[0].startswith("```") else 0
        end = len(lines) - 1 if lines[-1].strip() == "```" else len(lines)
        text = "\n".join(lines[start:end])

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to find JSON block within the text
        import re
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

    parser = argparse.ArgumentParser(description="LLM-as-a-Judge Faithfulness Evaluation")
    parser.add_argument("--dataset", type=str, default=None,
                        choices=["amazon", "tripadvisor", "yelp"],
                        help="Dataset to evaluate (not required if --profiles and --history are given)")
    parser.add_argument("--profiles", type=str, nargs='+', default=None,
                        help="One or more profile JSON files (default: use dataset config)")
    parser.add_argument("--history", type=str, default=None,
                        help="History file path (default: use dataset config)")
    parser.add_argument("--output_dir", type=str, default=".",
                        help="Directory for output files (auto-named per profile)")
    parser.add_argument("--model", type=str, default=MODEL)
    parser.add_argument("--max_users", type=int, default=100,
                        help="Max number of users to evaluate (default: 100)")
    parser.add_argument("--backend", type=str, default="venus", choices=["venus", "xdata"],
                        help="LLM backend: 'venus' or 'xdata'")
    args = parser.parse_args()

    MODEL = args.model
    LLM_BACKEND = args.backend

    # Resolve profile files and history file
    if args.profiles and args.history:
        # Single-file / manual mode: both provided directly
        profile_files = args.profiles
        history_file = args.history
        dataset_name = args.dataset or "custom"
    elif args.dataset:
        # Dataset mode: use predefined config, allow overrides
        ds_config = DATASET_CONFIGS[args.dataset]
        profile_files = args.profiles if args.profiles else ds_config["profiles"]
        history_file = args.history if args.history else ds_config["history"]
        dataset_name = args.dataset
    else:
        parser.error("Either --dataset or both --profiles and --history must be provided.")

    print(f"Using LLM backend: {LLM_BACKEND}, model: {MODEL}")
    print(f"Dataset: {dataset_name}")

    print(f"Loading interaction histories from: {history_file}")
    history_data = load_interaction_histories(history_file)

    import os
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\n{len(profile_files)} profile file(s) to evaluate:")
    for pf in profile_files:
        print(f"  - {pf}")

    for file_idx, profile_path in enumerate(profile_files):
        # Derive output filename from profile filename
        profile_stem = Path(profile_path).stem  # e.g. amazon_profiles_review+history_gpt4o_V2
        output_file = os.path.join(args.output_dir, f"faithfulness_judgements_{profile_stem}.json")

        # Extract profile generator model name from filename
        # e.g. "amazon_profiles_review+history_gpt4o_V2" -> "gpt4o_V2"
        profile_model_name = profile_stem.split("history_")[-1] if "history_" in profile_stem else profile_stem

        print(f"\n{'#'*60}")
        print(f"[File {file_idx+1}/{len(profile_files)}] Profile: {profile_path}")
        print(f"  Output: {output_file}")
        print(f"{'#'*60}")

        print(f"Loading profiles from: {profile_path}")
        profiles = load_profiles(profile_path)
        profile_by_user = {}
        for rec in profiles:
            uid = rec.get("user_id")
            if uid:
                profile_by_user[uid] = rec.get("profile", "")

        # Match users present in both files
        common_users = set(profile_by_user.keys()) & set(history_data.keys())
        print(f"Profiles: {len(profile_by_user)}, Histories: {len(history_data)}, Matched: {len(common_users)}")

        if args.max_users:
            common_users = list(common_users)[:args.max_users]
            print(f"Limiting to {args.max_users} users for evaluation")

        results = []
        dimension_scores = defaultdict(list)

        # Build save payload with metadata
        def build_save_payload():
            return {
                "metadata": {
                    "dataset": dataset_name,
                    "profile_generator_model": profile_model_name,
                    "judge_model": MODEL,
                    "llm_backend": LLM_BACKEND,
                    "profile_file": profile_path,
                    "history_file": history_file,
                    "max_users": args.max_users,
                },
                "results": results,
            }

        for idx, user_id in enumerate(sorted(common_users)):
            profile = profile_by_user[user_id]
            history_str = format_interaction_history(history_data[user_id])

            print(f"[{idx+1}/{len(common_users)}] Evaluating user: {user_id} ...")

            prompt = build_faithfulness_prompt(profile, history_str)
            raw_output = call_llm(prompt)
            if not raw_output:
                print(f"  [error] Empty API response for user {user_id}")
                continue

            parsed = parse_judge_output(raw_output)

            result = {
                "user_id": user_id,
                "profile": profile,
                "judge_output": parsed,
                "raw_judge_output": raw_output,
            }
            results.append(result)

            # Accumulate scores for summary
            if not parsed.get("parse_error"):
                for dim_key in ["D1_preference_hallucination", "D2_direct_contradiction",
                                "D3_temporal_inconsistency", "D4_behavioral_exaggeration",
                                "D5_stereotypical_bias"]:
                    if dim_key in parsed and isinstance(parsed[dim_key], dict):
                        score = parsed[dim_key].get("score")
                        if isinstance(score, (int, float)):
                            dimension_scores[dim_key].append(score)

            # Periodic save
            if (idx + 1) % 10 == 0:
                with open(output_file, "w", encoding="utf-8") as f:
                    json.dump(build_save_payload(), f, ensure_ascii=False, indent=2)
                print(f"  Saved {len(results)} results so far.")

        # Final save for this profile file
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(build_save_payload(), f, ensure_ascii=False, indent=2)

        # Print summary statistics for this profile file
        print(f"\n{'='*60}")
        print(f"Faithfulness Evaluation Summary for {Path(profile_path).name} ({len(results)} users)")
        print(f"{'='*60}")
        for dim_key, scores in sorted(dimension_scores.items()):
            avg = sum(scores) / len(scores) if scores else 0
            print(f"  {dim_key}: avg={avg:.2f} (n={len(scores)})")

        if dimension_scores:
            all_avgs = [
                sum(s) / len(s) for s in dimension_scores.values() if s
            ]
            overall = sum(all_avgs) / len(all_avgs) if all_avgs else 0
            print(f"\n  Overall Faithfulness: {overall:.2f}/5.00")
        print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()


# python llm_as_a_judge.py --max_users 50 --backend xdata/venus

# python llm_as_a_judge.py --max_users 100 --backend xdata
