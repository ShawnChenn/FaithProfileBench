#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Faithfulness re-judge using Claude Opus 4.6 via Anthropic API.
One-command execution: reads data, calls API, saves results.

Usage:
  set ANTHROPIC_API_KEY=sk-ant-...
  python rejudge_claude_opus.py
  python rejudge_claude_opus.py --max_items 10 --resume
"""

import json, time, os, re, sys
from collections import defaultdict

# ── Try import anthropic, fallback to raw httpx ──
try:
    import anthropic
    USE_SDK = True
except ImportError:
    USE_SDK = False
    try:
        import httpx
    except ImportError:
        import urllib.request, urllib.error
        httpx = None

CLAUDE_MODEL = "claude-opus-4-20250514"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"

HISTORY_FILES = {
    "TripAdvisor": "Trip_train_with_labels_len70.jsonl",
    "Amazon Movies&TV": "Amazon-MT-train_with_labels_len70.jsonl",
    "Yelp2019": "Yelp2019-train_with_labels_len70.jsonl",
}

PATTERN_KEYS = [
    "pattern_1_preference_hallucination",
    "pattern_2_behavioral_exaggeration",
    "pattern_3_stereotypical_bias",
    "pattern_4_temporal_disorder",
    "pattern_5_hallucinated_temporal_evolution",
]


def call_api_sdk(client, prompt, model, max_retries=5, base_sleep=3):
    for attempt in range(1, max_retries + 1):
        try:
            msg = client.messages.create(
                model=model, max_tokens=4096, temperature=0,
                messages=[{"role": "user", "content": prompt}],
            )
            return "\n".join(b.text for b in msg.content if b.type == "text").strip()
        except Exception as e:
            ename = type(e).__name__
            wait = base_sleep * (2 ** (attempt - 1))
            print(f"    [{ename}] retry {attempt}/{max_retries}, wait {wait:.0f}s: {e}")
            time.sleep(wait)
    return ""


def call_api_raw(api_key, prompt, model, max_retries=5, base_sleep=3):
    """Fallback: call Anthropic API with httpx or urllib."""
    headers = {
        "Content-Type": "application/json",
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
    }
    body = json.dumps({
        "model": model, "max_tokens": 4096, "temperature": 0,
        "messages": [{"role": "user", "content": prompt}],
    }).encode("utf-8")

    for attempt in range(1, max_retries + 1):
        try:
            if httpx:
                resp = httpx.post(ANTHROPIC_URL, headers=headers, content=body, timeout=180)
                if resp.status_code == 200:
                    data = resp.json()
                    return "\n".join(b["text"] for b in data["content"] if b["type"] == "text").strip()
                else:
                    print(f"    [HTTP {resp.status_code}] retry {attempt}")
            else:
                req = urllib.request.Request(ANTHROPIC_URL, data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=180) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    return "\n".join(b["text"] for b in data["content"] if b["type"] == "text").strip()
        except Exception as e:
            wait = base_sleep * (2 ** (attempt - 1))
            print(f"    [error] retry {attempt}/{max_retries}, wait {wait:.0f}s: {e}")
        time.sleep(wait if attempt < max_retries else 0)
    return ""


def load_histories(hist_dir):
    all_data = {}
    for ds, fn in HISTORY_FILES.items():
        fp = os.path.join(hist_dir, fn)
        if not os.path.exists(fp):
            print(f"[warn] Not found: {fp}")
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
        label = "Hotel"; elabel = "City"
    elif ds == "Amazon Movies&TV":
        extra = rec.get("categoryList", [])
        label = "Title"; elabel = "Category"
    else:
        extra = rec.get("categoryList", [])
        label = "Business"; elabel = "Category"

    for i, t in enumerate(titles):
        r = ratings[i] if i < len(ratings) else "N/A"
        rv = reviews[i] if i < len(reviews) else ""
        ex = extra[i] if i < len(extra) else ("N/A" if ds == "TripAdvisor" else [])
        if ds != "TripAdvisor":
            ex = " > ".join(ex) if isinstance(ex, list) and ex else "N/A"
        s = ("like" if r>=4 else "dislike" if r<=2 else "neutral") if isinstance(r,(int,float)) else "?"
        e = f"[{i+1}] {label}: {t} | {elabel}: {ex} | Rating: {r}/5 ({s})"
        if rv: e += f" | Review: {rv}"
        lines.append(e)
    return "\n".join(lines)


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


def parse_output(raw):
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        s = 1 if lines[0].startswith("```") else 0
        e = len(lines)-1 if lines[-1].strip() == "```" else len(lines)
        text = "\n".join(lines[s:e])
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r'\{[\s\S]*\}', text)
        if m:
            try:
                return json.loads(m.group())
            except: pass
        return {"parse_error": True, "raw_output": raw}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="merged_all_pattern_judged.json")
    parser.add_argument("--history_dir", default="../original_history")
    parser.add_argument("--output", default="rejudged_faithfulness_claude_opus.json")
    parser.add_argument("--model", default=CLAUDE_MODEL)
    parser.add_argument("--max_items", type=int, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--save_every", type=int, default=5)
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        print("ERROR: set ANTHROPIC_API_KEY or use --api_key")
        sys.exit(1)

    model = args.model
    sd = os.path.dirname(os.path.abspath(__file__))
    inp = os.path.join(sd, args.input)
    out = os.path.join(sd, args.output)
    hd = os.path.join(sd, args.history_dir)

    print(f"Model: {model}")
    print(f"Input: {inp}")
    print(f"Output: {out}")

    if USE_SDK:
        client = anthropic.Anthropic(api_key=api_key)
        call_fn = lambda p: call_api_sdk(client, p, model)
        print("Using anthropic SDK")
    else:
        call_fn = lambda p: call_api_raw(api_key, p, model)
        print("Using raw HTTP calls")

    with open(inp, "r", encoding="utf-8") as f:
        data = json.load(f)
    items = data["results"]
    print(f"Total: {len(items)}")

    if args.max_items:
        items = items[args.start:args.start + args.max_items]
        print(f"Processing [{args.start}:{args.start + args.max_items}]")
    elif args.start > 0:
        items = items[args.start:]
        print(f"Starting from index {args.start}")

    histories = load_histories(hd)

    # Resume
    done_keys = set()
    results = []
    if args.resume and os.path.exists(out):
        with open(out, "r", encoding="utf-8") as f:
            prev = json.load(f)
        results = prev.get("results", [])
        for r in results:
            done_keys.add(f"{r['user_id']}_{r['profiling_model']}_{r['dataset']}")
        print(f"Resumed: {len(results)}")

    pcounts = defaultdict(int)
    n_eval = len(results)
    n_faith = sum(1 for r in results if r.get("rejudge_output",{}).get("is_faithful"))
    n_perr = sum(1 for r in results if r.get("rejudge_output",{}).get("parse_error"))

    # Recalc pattern counts from resumed
    for r in results:
        p = r.get("rejudge_output", {})
        if not p.get("parse_error"):
            for pk in PATTERN_KEYS:
                if pk in p and isinstance(p[pk], dict) and p[pk].get("label"):
                    pcounts[pk] += 1

    def save():
        payload = {
            "metadata": {
                "judge_model": model, "total_evaluated": n_eval,
                "total_faithful": n_faith,
                "total_unfaithful": n_eval - n_faith - n_perr,
                "pattern_counts": dict(pcounts),
            },
            "results": results,
        }
        with open(out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    new_n = 0
    t0 = time.time()

    for i, item in enumerate(items):
        uid, pm, ds, prof = item["user_id"], item["profiling_model"], item["dataset"], item["profile"]
        key = f"{uid}_{pm}_{ds}"
        if key in done_keys:
            continue

        dh = histories.get(ds, {})
        if uid not in dh:
            print(f"[{i+1}/{len(items)}] SKIP {uid}")
            continue

        hs = fmt_hist(dh[uid], ds)
        prompt = PROMPT_TEMPLATE.format(profile=prof, history=hs)

        print(f"[{i+1}/{len(items)}] {uid[:8]}.. {pm} {ds}", end=" ", flush=True)

        raw = call_fn(prompt)
        if not raw:
            print("EMPTY")
            continue

        parsed = parse_output(raw)
        results.append({
            "user_id": uid, "profiling_model": pm, "dataset": ds,
            "profile": prof, "rejudge_output": parsed, "raw_rejudge_output": raw,
        })
        n_eval += 1; new_n += 1

        if not parsed.get("parse_error"):
            if parsed.get("is_faithful"):
                n_faith += 1; print("FAITHFUL")
            else:
                print(f"UNFAITHFUL({parsed.get('unfaithful_pattern_count','?')})")
            for pk in PATTERN_KEYS:
                if pk in parsed and isinstance(parsed[pk], dict) and parsed[pk].get("label"):
                    pcounts[pk] += 1
        else:
            n_perr += 1; print("PARSE_ERR")

        if new_n % args.save_every == 0:
            save()
            el = time.time() - t0
            print(f"  >> {n_eval} done, {el/new_n:.1f}s/item")

    save()
    el = time.time() - t0
    print(f"\nDONE: {n_eval} eval, {new_n} new, {el/60:.1f}min")
    print(f"Faithful: {n_faith}/{n_eval}, Output: {out}")


if __name__ == "__main__":
    main()
