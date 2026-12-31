#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 2: Temporal Fact Grounder
Verifies each temporal claim against the interaction history and labels it
supported, P4 (temporal event distortion) or P5 (unsupported temporal evolution).

The prompt asks the model to write down the history entries it found for a
claim before it decides the label. With the verdict fields placed before the
evidence, the model committed to "supported" before it had listed the entries
of the first third, which made it accept almost every shift claim.

Each condition (original or counterfactual profile) is grounded in one request
against its own history: the original history for the original profile and the
reversed history for the counterfactual profile.
"""

import json
import re
from typing import Dict, List, Optional
from pathlib import Path
from functools import partial

from llm_utils import (
    call_llm, parse_json_response, load_all_histories,
    format_history, run_batch,
)
from openrouter_client import DEFAULT_MODEL


# ══════════════════ Grounding Prompt ══════════════════

AUDITOR_ROLE = ("You are a strict temporal faithfulness auditor. You verify whether temporal claims in a "
                "generated user profile are directly supported by the chronological order of events in the "
                "user's interaction history. You focus exclusively on temporal aspects: order of events, "
                "behavioral shifts over time, consistency claims, and chronological patterns.")

GROUNDING_PROMPT = """{role}

## Task
For each temporal claim listed below, first collect the facts from the interaction history, then decide its label.

## Labels
- "supported": the claim is supported by the history.
- "P4" (Temporal Event Distortion): the claim states an order of events that the history contradicts. Example: the profile says "the user first stayed at Hotel A, then Hotel B", but the history shows B before A.
- "P5" (Unsupported Temporal Evolution): the claim states a shift, trend or progression that the history does not support. Example: the profile says "preferences shifted from budget to luxury over time", but the history shows no such change.
Keep the two apart. P4 requires that the history shows the opposite of the order the claim states. A shift that is fabricated or exaggerated is P5, not P4, when the history does not reverse the order it states.

## How to collect the facts, claim by claim
The history has {n} numbered entries. Its first third is entries [1] to [{first_end}]; its last third is entries [{last_start}] to [{n}].

### Order claims ("first X then Y", "initially X", "recently Y", "early ... later ...")
Write down, for each thing the claim names, the index of the first entry that shows it.

### Shift and progression claims ("shifted to B", "moved from A to B", "later focused on B", "developed an interest in B", "increasingly ...")
Write down two lists: the entries of the FIRST third that already show the claimed new focus B, and the entries of the LAST third that still show the claimed old focus A. Copy the indices exactly as numbered in the history.

### Consistency claims ("consistent", "no shift", "stable throughout", "remains")
Write down what the first third shows and what the last third shows.

## How to decide the label from the facts
- Order claim: "P4" if the first-occurrence indices give the opposite of the order the claim states; "supported" if they give the stated order.
- Shift or progression claim: count the entries in the first list (the new focus in the FIRST third). If there are two or more, there was no shift: the label is "P5". If there is one or none and the old focus is rare in the last third, the label is "supported". A shift is not supported merely because the new focus is more frequent later or because every item it names exists in the history.
- Consistency claim: "P5" if the first third and the last third show a clear difference that the claim denies; otherwise "supported".

## Output format (strict JSON, no text outside it)
For every claim fill the fields in this order: the facts first, then the label.
```json
{{
  "grounded_claims": [
    {{
      "claim_id": 1,
      "claim": "<the claim, copied exactly from the list below>",
      "claim_type": "order|shift|consistency",
      "facts": "<the entries you found for this claim, with their indices>",
      "label": "supported|P4|P5",
      "reason": "<one sentence: how the facts decide the label>"
    }}
  ],
  "summary": {{"total_claims": <int>, "supported": <int>, "P4": <int>, "P5": <int>}}
}}
```

## Worked example (illustrative; it is not about this history)
Claim: "Over time the user shifted from budget motels to upscale city hotels." (claim_type "shift")
facts: "First third: budget motels at [2, 5, 9, 14, 18, 21, 25]; upscale city hotels at [3, 9, 14, 18, 21, 25]. Last third: budget motels at [55, 60]; upscale city hotels at [48, 50, 52, 57, 62, 66]."
label: "P5"
reason: "The new focus already appears six times in the first third, so the history shows no shift."

## DYNAMIC PREFERENCE CLAIMS:
{claims_text}

## GROUND-TRUTH INTERACTION HISTORY (chronologically ordered, index = temporal position):
{history}
"""


def history_entry_count(history: str) -> int:
    return len(re.findall(r"(?m)^\[\d+\] ", history or ""))


def build_grounding_prompt(claims: List[str], history: str) -> str:
    """Grounding prompt for the claims of one profile against one history."""
    n = max(history_entry_count(history), 3)
    return GROUNDING_PROMPT.format(
        role=AUDITOR_ROLE, n=n, first_end=n // 3, last_start=n - n // 3 + 1,
        claims_text="\n".join(f"{i + 1}. {c}" for i, c in enumerate(claims)), history=history)


# ══════════════════ Core Logic ══════════════════

def _balanced_object(text: str) -> Optional[dict]:
    """First complete JSON object in ``text``; object scanning starts at each opening brace."""
    for start in (m.start() for m in re.finditer(r"\{", text)):
        depth = 0
        for i in range(start, len(text)):
            depth += (text[i] == "{") - (text[i] == "}")
            if depth == 0:
                try:
                    obj = json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    break
                return obj if isinstance(obj, dict) else None
    return None


def parse_grounding(raw: str, claims: List[str]) -> Dict:
    """Turn the model's answer into the claim records used by step 3 and the evaluator.

    Both answer formats are accepted: the current one with a ``label`` per claim,
    and the earlier one with ``is_grounded`` / ``p4_verdict`` / ``p5_verdict``.
    """
    text = raw.strip()
    if text.startswith("```"):
        text = "\n".join(text.splitlines()[1:-1])
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        obj = _balanced_object(text)
    if not isinstance(obj, dict) or not isinstance(obj.get("grounded_claims"), list):
        raise ValueError("Unparseable model response")
    entries = []
    for i, c in enumerate(obj["grounded_claims"]):
        if not isinstance(c, dict):
            continue
        label = str(c.get("label", "")).strip().lower()
        if label not in ("supported", "p4", "p5"):      # earlier format: derive the label
            label = "p4" if c.get("p4_verdict") else "p5" if c.get("p5_verdict") else \
                "supported" if c.get("is_grounded", True) is not False else "p5"
        claim_type = str(c.get("claim_type", "")).strip().lower() or None
        entries.append({
            "claim_id": c.get("claim_id", i + 1),
            "claim": c.get("claim") or (claims[i] if i < len(claims) else ""),
            "claim_type": claim_type,
            "label": label,
            "entity_grounded": True,
            "order_dependent": claim_type == "order" if claim_type else label == "p4",
            "order_supported": "n_a" if not (claim_type == "order" if claim_type else label == "p4")
            else ("false" if label == "p4" else "true"),
            "p4_verdict": label == "p4",
            "p5_verdict": label == "p5",
            "is_grounded": label == "supported",
            "temporal_alignment": "not_applicable" if not (claim_type == "order" if claim_type else label == "p4")
            else ("incorrect" if label == "p4" else "correct"),
            "facts": c.get("facts", c.get("evidence", "")),
            "reason": c.get("reason", ""),
        })
    if not entries:
        raise ValueError("Unparseable model response")
    total = len(entries)
    obj.setdefault("summary", {})
    obj["summary"].update(
        total_claims=total, grounded_count=sum(e["is_grounded"] for e in entries),
        grounding_rate=round(sum(e["is_grounded"] for e in entries) / total, 4),
        p4_count=sum(e["p4_verdict"] for e in entries),
        p5_count=sum(e["p5_verdict"] for e in entries),
        order_dependent_count=sum(e["order_dependent"] for e in entries))
    obj["grounded_claims"] = entries
    return obj


def ground_claims(claims: List[str], history: str, backend: str = "openrouter",
                  model: str = DEFAULT_MODEL) -> Dict:
    """Ground the temporal claims of one profile against one history."""
    if not claims:
        return {"grounded_claims": [], "summary": {"total_claims": 0, "grounded_count": 0, "grounding_rate": 0.0}}
    raw = call_llm(build_grounding_prompt(claims, history), backend, model)
    if not raw:
        raise ValueError("Empty model response")
    result = parse_grounding(raw, claims)
    result["raw_output"] = raw
    return result


def _apply_perturbation(record: dict, perturbation: str, user_id: str) -> dict:
    """Apply a temporal perturbation to a history record."""
    cf = record.copy()
    keys = ['historyList', 'reviewList', 'categoryList', 'ratingList']

    if perturbation == "reverse":
        for k in keys:
            if isinstance(cf.get(k), list):
                cf[k] = list(reversed(cf[k]))
    elif perturbation == "shuffle":
        import random
        rng = random.Random(hash(user_id) & 0xFFFFFFFF)
        n = max((len(cf.get(k, [])) for k in keys if isinstance(cf.get(k), list)), default=0)
        if n > 1:
            perm = list(range(n))
            rng.shuffle(perm)
            for k in keys:
                v = cf.get(k)
                if isinstance(v, list) and len(v) == n:
                    cf[k] = [v[i] for i in perm]
    elif perturbation == "recency":
        for k in keys:
            v = cf.get(k)
            if isinstance(v, list) and len(v) > 2:
                mid = len(v) // 2
                cf[k] = v[:mid] + list(reversed(v[mid:]))
    elif perturbation == "local_swap":
        for k in keys:
            v = cf.get(k)
            if isinstance(v, list) and len(v) > 1:
                new_v = list(v)
                for i in range(0, len(new_v) - 1, 2):
                    new_v[i], new_v[i+1] = new_v[i+1], new_v[i]
                cf[k] = new_v
    # "none" → no change
    return cf


def _frac(items: List[Dict], key: str, val=True):
    items = [c for c in items if isinstance(c, dict)]
    if not items:
        return 0.0, 0
    cnt = sum(1 for c in items if c.get(key) == val)
    return cnt / len(items), cnt


def process_one_user(user_record: Dict, all_histories: Dict,
                     backend: str, model: str, perturbation: str = "reverse") -> Optional[Dict]:
    """Ground the claims for one user: the original profile on the original history and the
    counterfactual profile on the perturbed (reversed) history."""
    user_id = user_record['user_id']
    dataset = user_record.get('dataset', '')

    if "source_index" in user_record:
        from bench_data_loader import render_history, split_history
        row = all_histories[user_record["source_index"]]
        if (row["user_id"], row["dataset"], row["profiling_model"]) != (
                user_id, dataset, user_record["original_profiling_model"]):
            raise ValueError("Stage 1 profile does not match release row")
        ori_history = row["interaction_history_text"]
        events = split_history(ori_history)
        cf = _apply_perturbation({"historyList": events}, perturbation, user_id)
        cf_history = render_history(cf["historyList"])
    else:
        raw_record = all_histories[dataset][user_id]
        ori_history = format_history(raw_record)
        cf_history = format_history(_apply_perturbation(raw_record, perturbation, user_id))

    ori_claims = user_record['original'].get('dynamic_claims', [])
    cf_claims = user_record['counterfactual'].get('dynamic_claims', [])

    # One grounding call per condition
    ori_g = ground_claims(ori_claims, ori_history, backend, model)
    cf_g = ground_claims(cf_claims, cf_history, backend, model)

    ori_grc = ori_g.get('grounded_claims', [])
    cf_grc = cf_g.get('grounded_claims', [])

    # Extract sequences
    ori_grounded = [c['claim'] for c in ori_grc if c.get('is_grounded')]
    cf_grounded = [c['claim'] for c in cf_grc if c.get('is_grounded')]
    ori_events = [c['claim'] for c in ori_grc if c.get('is_grounded') and c.get('temporal_alignment') != 'not_applicable']
    cf_events = [c['claim'] for c in cf_grc if c.get('is_grounded') and c.get('temporal_alignment') != 'not_applicable']

    # Verdict rates
    ori_p4_rate, ori_p4_cnt = _frac(ori_grc, 'p4_verdict')
    ori_p5_rate, ori_p5_cnt = _frac(ori_grc, 'p5_verdict')
    cf_p4_rate, cf_p4_cnt = _frac(cf_grc, 'p4_verdict')
    cf_p5_rate, cf_p5_cnt = _frac(cf_grc, 'p5_verdict')

    n_orderdep = sum(1 for c in ori_grc if c.get('order_dependent') is True)

    return {
        "user_id": user_id,
        "dataset": dataset,
        **({"source_index": user_record["source_index"]} if "source_index" in user_record else {}),
        "original_profiling_model": user_record.get('original_profiling_model', ''),
        "grounding_model": model,
        "original": {
            "dynamic_claims": ori_claims,
            "grounding_result": ori_grc,
            "grounded_sequence": ori_grounded,
            "event_sequence": ori_events,
            "grounding_rate": ori_g.get('summary', {}).get('grounding_rate', 0.0),
            "p4_rate": round(ori_p4_rate, 4), "p5_rate": round(ori_p5_rate, 4),
            "p4_count": ori_p4_cnt, "p5_count": ori_p5_cnt,
            "n_order_dependent": n_orderdep,
            "raw_output": ori_g.get('raw_output', ''),
        },
        "counterfactual": {
            "dynamic_claims": cf_claims,
            "grounding_result": cf_grc,
            "grounded_sequence": cf_grounded,
            "event_sequence": cf_events,
            "grounding_rate": cf_g.get('summary', {}).get('grounding_rate', 0.0),
            "p4_rate": round(cf_p4_rate, 4), "p5_rate": round(cf_p5_rate, 4),
            "p4_count": cf_p4_cnt, "p5_count": cf_p5_cnt,
            "raw_output": cf_g.get('raw_output', ''),
        },
    }


# ══════════════════ CLI ══════════════════

def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Step 2: Ground dynamic claims against interaction history")
    parser.add_argument("--extracted_claims", required=True, help="Output from Step 1")
    parser.add_argument("--output", required=True, help="Output path")
    parser.add_argument("--backend", default="openrouter", help="Kept for backward compatibility; OpenRouter is always used")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max_users", type=int, default=None)
    parser.add_argument("--base_dir", default=".", help="Base dir for dataset JSONL files")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--perturbation", default="reverse",
                        choices=["reverse", "none", "shuffle", "recency", "local_swap"])
    parser.add_argument("--history", type=Path, help="Release JSONL with interaction_history_text")
    args = parser.parse_args(argv)

    with open(args.extracted_claims, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if data and "source_index" in data[0]:
        from bench_data_loader import inference_fields, read_rows
        path = args.history or Path(args.base_dir) / "data" / "faithprofile_1021.jsonl"
        all_histories = {r["source_index"]: inference_fields(r) for r in read_rows(path)}
    else:
        all_histories = load_all_histories(args.base_dir)
    if not all_histories:
        raise RuntimeError("No dataset histories loaded!")

    if args.max_users:
        data = data[:args.max_users]

    def key(row):
        return row.get("source_index", (row["user_id"], row.get("original_profiling_model", "")))

    if not data or len(set(map(key, data))) != len(data):
        raise ValueError("Empty or duplicate stage inputs")
    results = []
    if args.resume and Path(args.output).exists():
        results = json.loads(Path(args.output).read_text(encoding="utf-8"))
    for previous in results:
        previous.pop("active_patterns", None)  # Migrate older checkpoints.
    done_keys = set(map(key, results))
    if len(done_keys) != len(results) or not done_keys.issubset(set(map(key, data))):
        raise ValueError("Incompatible resume file")
    todo = [r for r in data if key(r) not in done_keys]
    print(f"Step2: total={len(data)} | done={len(done_keys)} | todo={len(todo)} | concurrency={args.concurrency}")

    worker = partial(process_one_user, all_histories=all_histories,
                     backend=args.backend, model=args.model, perturbation=args.perturbation)
    results = run_batch(todo, worker, concurrency=args.concurrency,
                        output_path=args.output, existing_results=results)

    if len(results) != len(data):
        raise RuntimeError(f"Processed {len(results)} of {len(data)} inputs")

    # Summary
    if results:
        n = len(results)
        avg_ori = sum(r['original']['grounding_rate'] for r in results) / n
        avg_cf = sum(r['counterfactual']['grounding_rate'] for r in results) / n
        print(f"\n{'='*50}\nGrounding Summary ({n} users)\n{'='*50}")
        print(f"Original grounding_rate: {avg_ori:.3f}")
        print(f"Counterfactual grounding_rate: {avg_cf:.3f}")
    print(f"[Done] Results saved to: {args.output}")


if __name__ == "__main__":
    main()
