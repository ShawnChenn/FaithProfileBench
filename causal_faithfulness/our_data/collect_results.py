#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Collect rejudge results from a JSONL response file and merge into final output.

Input format (responses.jsonl): each line is a JSON with:
  {"idx": 0, "response": "...raw LLM output..."}

Or alternatively:
  {"idx": 0, "rejudge_output": {...parsed JSON...}}

Usage:
  python collect_results.py --prompts all_rejudge_prompts.jsonl --responses responses.jsonl --output rejudged_faithfulness_claude_opus.json
"""

import json, os, re, sys, argparse
from collections import defaultdict

sys.stdout.reconfigure(encoding='utf-8')

PATTERN_KEYS = [
    "pattern_1_preference_hallucination",
    "pattern_2_behavioral_exaggeration",
    "pattern_3_stereotypical_bias",
    "pattern_4_temporal_disorder",
    "pattern_5_hallucinated_temporal_evolution",
]


def parse_output(raw):
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        s = 1 if lines[0].startswith("```") else 0
        e = len(lines) - 1 if lines[-1].strip() == "```" else len(lines)
        text = "\n".join(lines[s:e])
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r'\{[\s\S]*\}', text)
        if m:
            try:
                return json.loads(m.group())
            except:
                pass
        return {"parse_error": True, "raw_output": raw}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", default="all_rejudge_prompts.jsonl", help="Prompts JSONL file")
    parser.add_argument("--responses", default="responses.jsonl", help="Responses JSONL file")
    parser.add_argument("--input", default="merged_all_pattern_judged.json", help="Original input for profile data")
    parser.add_argument("--output", default="rejudged_faithfulness_claude_opus.json")
    parser.add_argument("--judge_model", default="claude-opus-4-20250514")
    args = parser.parse_args()

    sd = os.path.dirname(os.path.abspath(__file__))
    prompts_path = os.path.join(sd, args.prompts)
    responses_path = os.path.join(sd, args.responses)
    input_path = os.path.join(sd, args.input)
    output_path = os.path.join(sd, args.output)

    # Load original data for profile text
    with open(input_path, "r", encoding="utf-8") as f:
        orig = json.load(f)
    orig_items = {i: r for i, r in enumerate(orig["results"])}

    # Load prompts index
    prompts_idx = {}
    with open(prompts_path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line.strip())
            prompts_idx[rec["idx"]] = rec

    # Load responses
    responses = {}
    with open(responses_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            responses[rec["idx"]] = rec

    print(f"Prompts: {len(prompts_idx)}")
    print(f"Responses: {len(responses)}")

    # Merge
    results = []
    pcounts = defaultdict(int)
    n_faithful = 0
    n_parse_err = 0

    for idx in sorted(prompts_idx.keys()):
        pinfo = prompts_idx[idx]
        orig_item = orig_items.get(idx, {})

        if idx not in responses:
            continue

        resp = responses[idx]
        # Parse response
        if "rejudge_output" in resp and isinstance(resp["rejudge_output"], dict):
            parsed = resp["rejudge_output"]
            raw = resp.get("raw_rejudge_output", json.dumps(parsed))
        elif "response" in resp:
            raw = resp["response"]
            parsed = parse_output(raw)
        else:
            continue

        result = {
            "user_id": pinfo["user_id"],
            "profiling_model": pinfo["profiling_model"],
            "dataset": pinfo["dataset"],
            "profile": orig_item.get("profile", ""),
            "rejudge_output": parsed,
            "raw_rejudge_output": raw,
        }
        results.append(result)

        if not parsed.get("parse_error"):
            if parsed.get("is_faithful"):
                n_faithful += 1
            for pk in PATTERN_KEYS:
                if pk in parsed and isinstance(parsed[pk], dict) and parsed[pk].get("label"):
                    pcounts[pk] += 1
        else:
            n_parse_err += 1

    n_eval = len(results)
    n_unfaith = n_eval - n_faithful - n_parse_err

    payload = {
        "metadata": {
            "judge_model": args.judge_model,
            "total_evaluated": n_eval,
            "total_faithful": n_faithful,
            "total_unfaithful": n_unfaith,
            "total_parse_errors": n_parse_err,
            "pattern_counts": dict(pcounts),
        },
        "results": results,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"Results collected: {n_eval}/{len(prompts_idx)}")
    print(f"Faithful:    {n_faithful}/{n_eval} ({n_faithful/n_eval:.1%})" if n_eval else "")
    print(f"Unfaithful:  {n_unfaith}/{n_eval} ({n_unfaith/n_eval:.1%})" if n_eval else "")
    print(f"Parse errors: {n_parse_err}")
    print()
    for pk in PATTERN_KEYS:
        c = pcounts[pk]
        print(f"  {pk}: {c}/{n_eval} ({c/n_eval:.1%})" if n_eval else "")
    print(f"\nSaved to: {output_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
