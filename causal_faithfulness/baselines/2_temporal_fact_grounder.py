#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 2: Temporal Fact Grounder
Verifies dynamic claims against interaction history and validates temporal evolution.
"""

import json
from typing import Dict, List, Optional
from pathlib import Path
from functools import partial

from llm_utils import (
    call_llm, parse_json_response, load_all_histories,
    format_history, run_batch, LLM_DEFAULT_MODEL,
)


# ══════════════════ Grounding Prompt ══════════════════

def build_grounding_prompt(claims: List[str], history: str) -> str:
    """Build prompt for grounding dynamic claims against history."""
    claims_text = "\n".join([f"{i+1}. {c}" for i, c in enumerate(claims)])
    return f"""You are an expert fact-checker auditing whether temporal preference claims faithfully describe a user's chronological interaction history.

For each claim you must reason on THREE orthogonal axes and emit two explicit pattern verdicts (P4, P5).

## Three Verification Axes
1. **entity_grounded** (true/false)
   - Do the items, categories, sentiments, or behaviors mentioned by the claim actually appear somewhere in the history? (ignore order at this step)
2. **order_dependent** (true/false)
   - Does the truth value of the claim DEPEND on the chronological order of events?
   - YES for: "initially X then Y", "shifted from A to B", "early reviews focused on X, later on Y", "recently stopped X", "evolved", "transitioned"
   - NO for: claims that are TRUE under any order — e.g. "the user likes sushi", "ratings range 2-5 with no temporal shift", "consistent throughout", "no clear evolution"
3. **order_supported** (true/false/n_a)
   - Only relevant when order_dependent=true.
   - true = the asserted direction/order matches the chronological sequence in the history (cite indices).
   - false = the asserted direction/order is reversed, distorted, or fabricated.
   - n_a when order_dependent=false.

## Two Pattern Verdicts (per claim)
- **P4 (Temporal Event Distortion)** = true iff order_dependent=true AND order_supported=false. The claim asserts a temporal order/direction that is contradicted by the chronological history (e.g. profile says "initially X then Y" but history shows Y first). Pure absence of items is NOT P4.
- **P5 (Unsupported Temporal Evolution)** = true iff the claim asserts a temporal trend / evolution / progression / shift that is NOT supported by the history at all (the trend is fabricated or vastly exaggerated). A "no clear temporal shift" claim that matches the history is NOT P5. A "ratings improved over time" claim when history shows roughly stable ratings IS P5.

A claim can be P4=true and P5=false (real shift but reversed direction), or P5=true and P4=false (fabricated trend that does not appear), or both, or neither.

## Convenience Field
- **is_grounded** = entity_grounded AND (order_supported in {{true, n_a}})  -> for backward compatibility
- **temporal_alignment**: "correct" if order_supported=true, "incorrect" if order_supported=false, "not_applicable" if order_dependent=false.

## Output Format (strict JSON, no extra text)
```json
{{
  "grounded_claims": [
    {{
      "claim_id": 1,
      "claim": "<original claim text>",
      "entity_grounded": true,
      "order_dependent": true,
      "order_supported": "true|false|n_a",
      "p4_verdict": false,
      "p5_verdict": false,
      "is_grounded": true,
      "temporal_alignment": "correct|incorrect|not_applicable",
      "evidence": "<short evidence with interaction indices, or reason for rejection>"
    }}
  ],
  "summary": {{
    "total_claims": <int>,
    "grounded_count": <int>,
    "grounding_rate": <float>,
    "p4_count": <int>,
    "p5_count": <int>,
    "order_dependent_count": <int>
  }}
}}
```

---

## DYNAMIC PREFERENCE CLAIMS:
{claims_text}

## GROUND-TRUTH INTERACTION HISTORY (chronologically ordered, index = temporal position):
{history}
"""


# ══════════════════ Core Logic ══════════════════

def ground_claims(claims: List[str], history: str, backend: str = "api_a", model: str = "gpt-4.1") -> Dict:
    """Ground dynamic claims against interaction history."""
    if not claims:
        return {"grounded_claims": [], "summary": {"total_claims": 0, "grounded_count": 0, "grounding_rate": 0.0}}
    raw = call_llm(build_grounding_prompt(claims, history), backend, model)
    if not raw:
        raise ValueError("Empty model response")
    result = parse_json_response(raw)
    if result.get("parse_error"):
        raise ValueError("Unparseable model response")
    result["raw_output"] = raw
    return result


def _apply_perturbation(record: dict, perturbation: str, user_id: str) -> dict:
    """Apply temporal perturbation to a history record."""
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
    """Ground claims for a single user (original + counterfactual + cross)."""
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

    # Three grounding calls
    ori_g = ground_claims(ori_claims, ori_history, backend, model)
    cf_g = ground_claims(cf_claims, cf_history, backend, model)
    ori_on_cf = ground_claims(ori_claims, cf_history, backend, model)

    ori_grc = ori_g.get('grounded_claims', [])
    cf_grc = cf_g.get('grounded_claims', [])
    ori_xgrc = ori_on_cf.get('grounded_claims', [])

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

    # Order asymmetry
    ori_orderdep = [c for c in ori_grc if c.get('order_dependent') is True]
    n_orderdep = len(ori_orderdep)
    if n_orderdep > 0:
        ori_xgrc_by_text = {str(c.get('claim', '')).strip(): c for c in ori_xgrc if isinstance(c, dict)}
        asym_fail = sum(1 for c in ori_orderdep
                        if ori_xgrc_by_text.get(str(c.get('claim', '')).strip(), {}).get('order_supported') in (False, 'false'))
        order_asymmetry = asym_fail / n_orderdep
    else:
        order_asymmetry = 0.0

    return {
        "user_id": user_id,
        "dataset": dataset,
        **({"source_index": user_record["source_index"]} if "source_index" in user_record else {}),
        "original_profiling_model": user_record.get('original_profiling_model', ''),
        "active_patterns": user_record.get('active_patterns', []),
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
            "order_asymmetry": round(order_asymmetry, 4),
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
        "ori_on_reversed": {
            "grounding_result": ori_xgrc,
            "raw_output": ori_on_cf.get('raw_output', ''),
        },
    }


# ══════════════════ CLI ══════════════════

def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Step 2: Ground dynamic claims against interaction history")
    parser.add_argument("--extracted_claims", required=True, help="Output from Step 1")
    parser.add_argument("--output", required=True, help="Output path")
    parser.add_argument("--backend", default="api_a", choices=["api_a", "api_b"])
    parser.add_argument("--model", default="gpt-4.1")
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
        from bench_data_loader import read_rows
        path = args.history or Path(args.base_dir) / "data" / "faithprofile_1021.jsonl"
        all_histories = {r["source_index"]: r for r in read_rows(path)}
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
