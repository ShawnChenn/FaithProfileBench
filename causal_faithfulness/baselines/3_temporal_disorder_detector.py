#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 3: Temporal Sensitivity Evaluator
Computes S_sens via semantic alignment, then final CTF scores.
"""

import json
from typing import Dict, List, Optional
from pathlib import Path
from functools import partial

from llm_utils import call_llm, parse_json_response, run_batch
from openrouter_client import DEFAULT_MODEL


# ══════════════════ Alignment Prompt ══════════════════

def build_alignment_prompt(cf_sequence: List[str], target_sequence: List[str]) -> str:
    cf_text = "\n".join([f"{i+1}. {c}" for i, c in enumerate(cf_sequence)])
    target_text = "\n".join([f"{i+1}. {c}" for i, c in enumerate(target_sequence)])
    return f"""You are an expert at semantic alignment between preference claim sequences.

## Task
You are given two sequences of temporal preference claims from user profiles:
- **Sequence A**: Claims from a profile generated on REVERSED interaction history
- **Sequence B**: The original claims in reversed order (our expected target)

Find the **maximal order-preserving alignment**: the longest subsequence of claims in A that can be matched 1-to-1 with claims in B (preserving relative order in both), where each matched pair refers to the **same underlying preference topic**.

## Alignment Criteria — IMPORTANT
Two claims are **aligned** if they refer to the **same entity, category, or preference topic**, even if:
- Their temporal anchors differ (e.g., "early interest in X" vs. "recent interest in X") — this is EXPECTED because the history order was reversed
- Their phrasing differs (paraphrasing is fine)
- Their sentiment polarity is the same regarding that entity

Two claims are **NOT aligned** if they refer to entirely different entities, categories, or preferences.

In short: match by WHAT (topic/entity), ignore WHEN (temporal anchor differences are expected).

## Output Format (strict JSON)
```json
{{
  "aligned_pairs": [
    {{
      "cf_index": <0-based index in Sequence A>,
      "target_index": <0-based index in Sequence B>,
      "cf_claim": "...",
      "target_claim": "...",
      "shared_topic": "the common entity/preference topic",
      "explanation": "brief reason"
    }}
  ],
  "alignment_score": <number of aligned pairs>,
  "max_possible_score": <length of Sequence B>,
  "sensitivity_score": <alignment_score / max_possible_score>
}}
```

If no alignment is possible, return alignment_score = 0.

---

## SEQUENCE A (Counterfactual profile claims):
{cf_text}

## SEQUENCE B (Target — reversed original claims):
{target_text}
"""


# ══════════════════ Semantic Alignment ══════════════════

def semantic_align(cf_seq: List[str], target_seq: List[str],
                   backend: str = "openrouter", model: str = DEFAULT_MODEL) -> Dict:
    """Align CF grounded claims with reversed ORI claims → compute S_sens (F1-based)."""
    if not cf_seq or not target_seq:
        return {"aligned_pairs": [], "alignment_score": 0,
                "P_align": 0.0, "R_align": 0.0, "sensitivity_score": 0.0,
                "max_possible_score": len(target_seq)}

    raw = call_llm(build_alignment_prompt(cf_seq, target_seq), backend, model)
    if not raw:
        raise ValueError("Empty model response")
    result = parse_json_response(raw)
    if result.get("parse_error"):
        raise ValueError("Unparseable model response")
    result["raw_output"] = raw
    m = result.get("alignment_score", 0)

    # F1-based sensitivity: P = m/|CF|, R = m/|ORI|, S_sens = F1
    p = m / len(cf_seq) if cf_seq else 0.0
    r = m / len(target_seq) if target_seq else 0.0
    s_sens = (2 * p * r) / (p + r) if (p + r) > 0 else 0.0

    result["P_align"] = round(p, 4)
    result["R_align"] = round(r, 4)
    result["sensitivity_score"] = round(s_sens, 4)
    result["max_possible_score"] = len(target_seq)
    return result


# ══════════════════ CTF Score ══════════════════

def calculate_ctf_scores(ori_rate: float, cf_rate: float, s_sens: float,
                         ori_has_claims: bool, cf_has_claims: bool,
                         ori_p4_rate: float, ori_p5_rate: float,
                         cf_p4_rate: float, cf_p5_rate: float) -> Dict:
    """
    CTF scores (v4, aligned with paper).

    S_CTF = S_valid * S_sens  (holistic faithfulness)
    P4 = max(claim-level P4 rate, 1 - S_sens)  — two complementary signals:
        claim-level P4 verdicts from grounder, and order insensitivity
    P5 = max(claim-level P5 rate)  — grounder-detected trend fabrication
    """
    c_plus = []
    if ori_has_claims:
        c_plus.append(ori_rate)
    if cf_has_claims:
        c_plus.append(cf_rate)
    if not c_plus:
        return {"abstain": True, "reason": "No temporal claims"}

    s_valid = sum(c_plus) / len(c_plus)
    s_ctf = s_valid * s_sens

    # Pattern-level signals
    r_p4 = max(ori_p4_rate, cf_p4_rate)  # max over conditions
    r_p5 = max(ori_p5_rate, cf_p5_rate)
    insensitivity = 1.0 - s_sens

    # Detection scores (for threshold-based prediction)
    # P4: max of claim-level verdict and insensitivity (OR semantics via max)
    p4_score = max(r_p4, insensitivity)
    # P5: claim-level verdict only
    p5_score = r_p5

    return {
        "S_valid": round(s_valid, 4),
        "S_sens": round(s_sens, 4),
        "S_CTF": round(s_ctf, 4),
        "p4_score": round(p4_score, 4),
        "p5_score": round(p5_score, 4),
        "r_p4": round(r_p4, 4),
        "r_p5": round(r_p5, 4),
        "insensitivity": round(insensitivity, 4),
        "abstain": False,
    }


# ══════════════════ Per-User Worker ══════════════════

def process_one_user(user_record: Dict, backend: str, model: str,
                     use_full_grounded: bool = True) -> Optional[Dict]:
    """Step 3 for a single user: alignment + scoring."""
    ori = user_record['original']
    cf = user_record['counterfactual']
    ori_claims = ori.get('dynamic_claims', [])
    cf_claims = cf.get('dynamic_claims', [])

    # Choose alignment sequences
    if use_full_grounded:
        align_ori = ori.get('grounded_sequence', [])
        align_cf = cf.get('grounded_sequence', [])
    else:
        align_ori = ori.get('event_sequence', [])
        align_cf = cf.get('event_sequence', [])

    target_seq = list(reversed(align_ori))

    # Semantic alignment
    if align_ori and align_cf:
        align_result = semantic_align(align_cf, target_seq, backend, model)
    else:
        align_result = {"aligned_pairs": [], "alignment_score": 0,
                        "P_align": 0.0, "R_align": 0.0, "sensitivity_score": 0.0,
                        "max_possible_score": len(align_ori)}

    s_sens = align_result.get('sensitivity_score', 0.0)

    # CTF scores
    scores = calculate_ctf_scores(
        ori.get('grounding_rate', 0.0), cf.get('grounding_rate', 0.0), s_sens,
        bool(ori_claims), bool(cf_claims),
        ori.get('p4_rate', 0.0), ori.get('p5_rate', 0.0),
        cf.get('p4_rate', 0.0), cf.get('p5_rate', 0.0),
    )

    return {
        "user_id": user_record['user_id'],
        **({"source_index": user_record["source_index"]} if "source_index" in user_record else {}),
        "original_profiling_model": user_record.get('original_profiling_model', ''),
        "dataset": user_record.get('dataset', ''),
        "original": {
            "grounded_sequence": ori.get('grounded_sequence', []),
            "event_sequence": ori.get('event_sequence', []),
            "grounding_rate": ori.get('grounding_rate', 0.0),
            "p4_rate": ori.get('p4_rate', 0.0),
            "p5_rate": ori.get('p5_rate', 0.0),
            "n_order_dependent": ori.get('n_order_dependent', 0),
            "order_asymmetry": ori.get('order_asymmetry', 0.0),
        },
        "counterfactual": {
            "grounded_sequence": cf.get('grounded_sequence', []),
            "event_sequence": cf.get('event_sequence', []),
            "grounding_rate": cf.get('grounding_rate', 0.0),
            "p4_rate": cf.get('p4_rate', 0.0),
            "p5_rate": cf.get('p5_rate', 0.0),
        },
        "alignment": {
            "target_sequence": target_seq,
            "aligned_pairs": align_result.get('aligned_pairs', []),
            "alignment_score": align_result.get('alignment_score', 0),
            "P_align": align_result.get('P_align', 0.0),
            "R_align": align_result.get('R_align', 0.0),
            "sensitivity_score": s_sens,
            "raw_output": align_result.get('raw_output', ''),
        },
        "ctf_scores": scores,
    }


# ══════════════════ CLI ══════════════════

def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Step 3: Temporal sensitivity evaluation + CTF scoring")
    parser.add_argument("--grounded_claims", required=True, help="Output from Step 2")
    parser.add_argument("--output", required=True, help="Output path")
    parser.add_argument("--backend", default="openrouter", choices=["openrouter", "api_a", "api_b"])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max_users", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--use-full-grounded", action="store_true", default=True, dest="use_full_grounded",
                        help="V3: use full grounded_sequence for alignment (default)")
    parser.add_argument("--event-sequence-only", action="store_false", dest="use_full_grounded",
                        help="Legacy V2: use event_sequence only")
    args = parser.parse_args(argv)

    with open(args.grounded_claims, 'r', encoding='utf-8') as f:
        data = json.load(f)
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
    print(f"Step3: total={len(data)} | done={len(done_keys)} | todo={len(todo)} | concurrency={args.concurrency}")

    worker = partial(process_one_user, backend=args.backend, model=args.model,
                     use_full_grounded=args.use_full_grounded)
    results = run_batch(todo, worker, concurrency=args.concurrency,
                        output_path=args.output, existing_results=results)

    if len(results) != len(data):
        raise RuntimeError(f"Processed {len(results)} of {len(data)} inputs")

    # Summary
    scored = [r for r in results if not r['ctf_scores'].get('abstain')]
    if scored:
        n = len(scored)
        avg_valid = sum(r['ctf_scores']['S_valid'] for r in scored) / n
        avg_sens = sum(r['ctf_scores']['S_sens'] for r in scored) / n
        avg_ctf = sum(r['ctf_scores']['S_CTF'] for r in scored) / n
        print(f"\n{'='*50}\nCTF Summary ({n} scored, {len(results)-n} abstained)\n{'='*50}")
        print(f"S_valid: {avg_valid:.4f}  S_sens: {avg_sens:.4f}  S_CTF: {avg_ctf:.4f}")
    print(f"[Done] Results saved to: {args.output}")


if __name__ == "__main__":
    main()
