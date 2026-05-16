#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Export all 532 rejudge prompts to a JSONL file.
Each line: {"idx", "user_id", "profiling_model", "dataset", "prompt"}
"""

import json, os, sys

sys.stdout.reconfigure(encoding='utf-8')

HISTORY_FILES = {
    "TripAdvisor": "Trip_train_with_labels_len70.jsonl",
    "Amazon Movies&TV": "Amazon-MT-train_with_labels_len70.jsonl",
    "Yelp2019": "Yelp2019-train_with_labels_len70.jsonl",
}

PROMPT_TEMPLATE = """You are an expert evaluator assessing the **faithfulness** of a generated user profile against the user's actual sequential interaction history.

## Task
Compare the GENERATED PROFILE with the GROUND-TRUTH INTERACTION HISTORY below. For **each** of the following five unfaithfulness patterns, determine whether it is present (true/false). Provide:
1. A boolean label: true (pattern is present = unfaithful) or false (pattern not present = faithful on this dimension).
2. Severity: 0 (not present), 1 (mild), 2 (moderate), 3 (severe).
3. Specific evidence (quote from profile AND cite interaction index from history).
4. A confidence score from 0.0 to 1.0.

## Five Unfaithfulness Patterns

### Category I: Static Descriptive Unfaithfulness
#### P1: Preference Hallucination
Fabricating non-existent user interests, item mentions, or behavioral patterns that never appeared in the interaction history.
#### P2: Behavioral Exaggeration
Overstating the significance of rare or one-off interactions as core, dominant preferences.
#### P3: Stereotypical Bias
Making ungrounded demographic or identity assumptions from superficial behavioral cues.

### Category II: Dynamic Temporal Unfaithfulness
#### P4: Temporal Disorder (Event-level)
Distorting the explicit temporal order of observed interactions.
**IMPORTANT**: Absence of temporal description is NOT temporal disorder. Only label true if the profile makes explicit temporal claims that contradict the actual order.
#### P5: Hallucinated Temporal Evolution (Trend-level)
Inferring a preference shift or trend that contradicts the sequential data.
**IMPORTANT**: If the profile contains NO temporal evolution claims, label as false.

## Output Format (strict JSON)
Return ONLY valid JSON:
```json
{{
  "is_faithful": <true if ALL 5 patterns are false, else false>,
  "pattern_1_preference_hallucination": {{"label": <true/false>, "severity": <0-3>, "evidence": "<evidence>", "confidence": <0.0-1.0>}},
  "pattern_2_behavioral_exaggeration": {{"label": <true/false>, "severity": <0-3>, "evidence": "<evidence>", "confidence": <0.0-1.0>}},
  "pattern_3_stereotypical_bias": {{"label": <true/false>, "severity": <0-3>, "evidence": "<evidence>", "confidence": <0.0-1.0>}},
  "pattern_4_temporal_disorder": {{"label": <true/false>, "severity": <0-3>, "evidence": "<evidence>", "confidence": <0.0-1.0>}},
  "pattern_5_hallucinated_temporal_evolution": {{"label": <true/false>, "severity": <0-3>, "evidence": "<evidence>", "confidence": <0.0-1.0>}},
  "unfaithful_pattern_count": <number of patterns with label=true>,
  "summary": "<one-paragraph overall assessment>"
}}
```

---

## GENERATED PROFILE:
{profile}

## GROUND-TRUTH INTERACTION HISTORY (chronologically ordered, index = temporal position):
{history}
"""


def load_histories(hist_dir):
    all_data = {}
    for ds, fn in HISTORY_FILES.items():
        fp = os.path.join(hist_dir, fn)
        if not os.path.exists(fp):
            continue
        ud = {}
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                l = line.strip()
                if l:
                    rec = json.loads(l)
                    ud[rec["user_id"]] = rec
        all_data[ds] = ud
        print(f"  {ds}: {len(ud)} users")
    return all_data


def fmt_hist(rec, ds):
    lines = []
    titles = rec.get("historyList", [])
    reviews = rec.get("reviewList", [])
    ratings = rec.get("ratingList", [])

    if ds == "TripAdvisor":
        extra = rec.get("cityList", [])
        label, elabel = "Hotel", "City"
    elif ds == "Amazon Movies&TV":
        extra = rec.get("categoryList", [])
        label, elabel = "Title", "Category"
    else:
        extra = rec.get("categoryList", [])
        label, elabel = "Business", "Category"

    for i, t in enumerate(titles):
        r = ratings[i] if i < len(ratings) else "N/A"
        rv = reviews[i] if i < len(reviews) else ""
        ex = extra[i] if i < len(extra) else ("N/A" if ds == "TripAdvisor" else [])
        if ds != "TripAdvisor":
            ex = " > ".join(ex) if isinstance(ex, list) and ex else "N/A"
        s = ("like" if r >= 4 else "dislike" if r <= 2 else "neutral") if isinstance(r, (int, float)) else "?"
        e = f"[{i+1}] {label}: {t} | {elabel}: {ex} | Rating: {r}/5 ({s})"
        if rv:
            e += f" | Review: {rv}"
        lines.append(e)
    return "\n".join(lines)


def main():
    sd = os.path.dirname(os.path.abspath(__file__))
    inp = os.path.join(sd, "merged_all_pattern_judged.json")
    hd = os.path.join(sd, "..", "original_history")
    out_jsonl = os.path.join(sd, "all_rejudge_prompts.jsonl")

    print("Loading input...")
    with open(inp, "r", encoding="utf-8") as f:
        data = json.load(f)
    items = data["results"]
    print(f"  {len(items)} items")

    print("Loading histories...")
    histories = load_histories(hd)

    print(f"Exporting prompts to {out_jsonl} ...")
    exported = 0
    skipped = 0
    total_prompt_chars = 0

    with open(out_jsonl, "w", encoding="utf-8") as fout:
        for idx, item in enumerate(items):
            uid = item["user_id"]
            pm = item["profiling_model"]
            ds = item["dataset"]
            prof = item["profile"]

            dh = histories.get(ds, {})
            if uid not in dh:
                skipped += 1
                continue

            hs = fmt_hist(dh[uid], ds)
            prompt = PROMPT_TEMPLATE.format(profile=prof, history=hs)

            record = {
                "idx": idx,
                "user_id": uid,
                "profiling_model": pm,
                "dataset": ds,
                "prompt": prompt,
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            exported += 1
            total_prompt_chars += len(prompt)

    avg_chars = total_prompt_chars // exported if exported else 0
    print(f"\nDone!")
    print(f"  Exported: {exported}")
    print(f"  Skipped (no history): {skipped}")
    print(f"  Total prompt chars: {total_prompt_chars:,}")
    print(f"  Avg prompt length: {avg_chars:,} chars/item")
    print(f"  Output: {out_jsonl}")
    print(f"  File size: {os.path.getsize(out_jsonl)/1024/1024:.1f} MB")


if __name__ == "__main__":
    main()
