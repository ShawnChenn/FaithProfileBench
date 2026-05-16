#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Re-judge faithfulness for all profiles in merged_all_pattern_judged.json.
Uses Claude claude-opus-4-20250514 (Opus 4.6) via Anthropic API.
"""

import argparse
import json
import time
import os
import re
from pathlib import Path
from collections import defaultdict

try:
    import anthropic
except ImportError:
    print("请先安装 anthropic SDK: pip install anthropic")
    raise

# ──────────────────── Configuration ────────────────────
# Claude Opus 4.6 model identifier
CLAUDE_MODEL = "claude-opus-4-20250514"

# Anthropic API key — set via environment variable or replace here
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

# Dataset → history file mapping
HISTORY_FILES = {
    "TripAdvisor": "Trip_train_with_labels_len70.jsonl",
    "Amazon Movies&TV": "Amazon-MT-train_with_labels_len70.jsonl",
    "Yelp2019": "Yelp2019-train_with_labels_len70.jsonl",
}


# ──────────────────── API Call ────────────────────
def call_claude_opus(prompt: str, max_retries: int = 5, sleep_secs: float = 3) -> str:
    """Call Claude Opus 4.6 via Anthropic SDK with retry logic."""
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    for attempt in range(1, max_retries + 1):
        try:
            message = client.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=4096,
                temperature=0,
                messages=[
                    {"role": "user", "content": prompt}
                ],
            )
            # Extract text content
            text_parts = [block.text for block in message.content if block.type == "text"]
            return "\n".join(text_parts).strip()

        except anthropic.RateLimitError as e:
            wait = sleep_secs * (2 ** (attempt - 1))  # exponential backoff
            print(f"  [rate-limit] attempt {attempt}/{max_retries}, waiting {wait:.1f}s ...")
            time.sleep(wait)
        except anthropic.APIStatusError as e:
            print(f"  [api-error] status={e.status_code}, attempt {attempt}/{max_retries}: {e.message}")
            time.sleep(sleep_secs)
        except Exception as e:
            print(f"  [error] attempt {attempt}/{max_retries}: {e}")
            time.sleep(sleep_secs)

    return ""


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
    """Parse the JSON output from the LLM judge."""
    text = raw.strip()
    # Remove markdown code fences
    if text.startswith("```"):
        lines = text.split("\n")
        start = 1 if lines[0].startswith("```") else 0
        end = len(lines) - 1 if lines[-1].strip() == "```" else len(lines)
        text = "\n".join(lines[start:end])
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to extract JSON from the text
        match = re.search(r'\{[\s\S]*\}', text)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        return {"parse_error": True, "raw_output": raw}


# ──────────────────── Main ────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Re-judge faithfulness using Claude Opus 4.6"
    )
    parser.add_argument(
        "--input", type=str, default="merged_all_pattern_judged.json",
        help="Input JSON file with existing judgements"
    )
    parser.add_argument(
        "--history_dir", type=str, default="../original_history",
        help="Directory containing original history JSONL files"
    )
    parser.add_argument(
        "--output", type=str, default="rejudged_faithfulness_claude_opus.json",
        help="Output JSON file"
    )
    parser.add_argument(
        "--model", type=str, default=CLAUDE_MODEL,
        help=f"Claude model to use (default: {CLAUDE_MODEL})"
    )
    parser.add_argument(
        "--max_items", type=int, default=None,
        help="Max items to evaluate (default: all)"
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from existing output file"
    )
    parser.add_argument(
        "--api_key", type=str, default=None,
        help="Anthropic API key (overrides env var ANTHROPIC_API_KEY)"
    )
    parser.add_argument(
        "--save_every", type=int, default=5,
        help="Save intermediate results every N items (default: 5)"
    )
    args = parser.parse_args()

    # Set API key
    global ANTHROPIC_API_KEY
    if args.api_key:
        ANTHROPIC_API_KEY = args.api_key
    if not ANTHROPIC_API_KEY:
        print("[ERROR] Anthropic API key not set!")
        print("  Set via: export ANTHROPIC_API_KEY='sk-ant-...'")
        print("  Or pass: --api_key sk-ant-...")
        return

    model = args.model
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.join(script_dir, args.input)
    output_path = os.path.join(script_dir, args.output)
    history_dir = os.path.join(script_dir, args.history_dir)

    print(f"{'='*70}")
    print(f"  Claude Opus Faithfulness Re-Judge")
    print(f"{'='*70}")
    print(f"  Model:       {model}")
    print(f"  Input:       {input_path}")
    print(f"  Output:      {output_path}")
    print(f"  History dir: {history_dir}")
    print(f"  Save every:  {args.save_every} items")
    print(f"{'='*70}")

    # Load existing judgements
    with open(input_path, "r", encoding="utf-8") as f:
        existing_data = json.load(f)

    items = existing_data["results"]
    total = len(items)
    print(f"\nTotal profiles to re-judge: {total}")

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
    pattern_counts = defaultdict(int)
    total_evaluated = len(results)  # count previously done items for stats
    total_faithful = 0
    total_parse_errors = 0

    # Recalculate stats from resumed results
    for r in results:
        parsed = r.get("rejudge_output", {})
        if not parsed.get("parse_error"):
            if parsed.get("is_faithful", False):
                total_faithful += 1
            for pk in pattern_keys:
                if pk in parsed and isinstance(parsed[pk], dict):
                    if parsed[pk].get("label") is True:
                        pattern_counts[pk] += 1
        else:
            total_parse_errors += 1

    def save_output():
        payload = {
            "metadata": {
                "source_file": args.input,
                "judge_model": model,
                "total_evaluated": total_evaluated,
                "total_faithful": total_faithful,
                "total_unfaithful": total_evaluated - total_faithful - total_parse_errors,
                "total_parse_errors": total_parse_errors,
                "pattern_counts": dict(pattern_counts),
            },
            "results": results,
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    newly_evaluated = 0
    start_time = time.time()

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

        print(f"[{idx+1}/{len(items)}] Judging user={user_id}, model={profiling_model}, dataset={dataset} ...", end=" ")

        raw_output = call_claude_opus(prompt)
        if not raw_output:
            print("EMPTY RESPONSE - skipping")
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
        newly_evaluated += 1

        # Accumulate stats
        if not parsed.get("parse_error"):
            is_faithful = parsed.get("is_faithful", False)
            if is_faithful:
                total_faithful += 1
                print(f"✓ FAITHFUL")
            else:
                unfaithful_count = parsed.get("unfaithful_pattern_count", "?")
                print(f"✗ UNFAITHFUL ({unfaithful_count} patterns)")
            for pk in pattern_keys:
                if pk in parsed and isinstance(parsed[pk], dict):
                    if parsed[pk].get("label") is True:
                        pattern_counts[pk] += 1
        else:
            total_parse_errors += 1
            print(f"⚠ PARSE ERROR")

        # Periodic save
        if newly_evaluated % args.save_every == 0:
            save_output()
            elapsed = time.time() - start_time
            avg_time = elapsed / newly_evaluated
            remaining = (len(items) - idx - 1) * avg_time
            print(f"  [checkpoint] Saved {total_evaluated} results. "
                  f"Avg {avg_time:.1f}s/item, ETA ~{remaining/60:.0f}min")

    # Final save
    save_output()

    elapsed = time.time() - start_time

    # ── Summary Statistics ──
    print(f"\n{'='*70}")
    print(f"  Re-judgement Complete — Claude Opus 4.6")
    print(f"{'='*70}")
    print(f"  Model:            {model}")
    print(f"  Total evaluated:  {total_evaluated}")
    print(f"  Newly evaluated:  {newly_evaluated}")
    print(f"  Time elapsed:     {elapsed/60:.1f} min ({elapsed:.0f}s)")
    if newly_evaluated > 0:
        print(f"  Avg per item:     {elapsed/newly_evaluated:.1f}s")
    print()

    if total_evaluated > 0:
        print(f"  Faithful:   {total_faithful}/{total_evaluated} "
              f"({total_faithful/total_evaluated:.1%})")
        unfaithful = total_evaluated - total_faithful - total_parse_errors
        print(f"  Unfaithful: {unfaithful}/{total_evaluated} "
              f"({unfaithful/total_evaluated:.1%})")
        if total_parse_errors:
            print(f"  Parse errors: {total_parse_errors}/{total_evaluated} "
                  f"({total_parse_errors/total_evaluated:.1%})")

        print(f"\n  Per-pattern unfaithfulness rates:")
        for pk in pattern_keys:
            count = pattern_counts[pk]
            ratio = count / total_evaluated
            short = pk.replace("pattern_", "P").replace("_", " ").title()
            bar = "█" * int(ratio * 40)
            print(f"    {pk}: {count:>4}/{total_evaluated} ({ratio:>6.1%}) {bar}")

        # Static vs Temporal
        static_count = sum(pattern_counts[k] for k in pattern_keys[:3])
        temporal_count = sum(pattern_counts[k] for k in pattern_keys[3:])
        static_total = total_evaluated * 3
        temporal_total = total_evaluated * 2
        print(f"\n  Static  (P1-P3): {static_count}/{static_total} "
              f"({static_count/static_total:.1%})")
        print(f"  Temporal (P4-P5): {temporal_count}/{temporal_total} "
              f"({temporal_count/temporal_total:.1%})")

    print(f"\n  Results saved to: {output_path}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
