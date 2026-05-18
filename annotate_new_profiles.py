#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Annotate newly generated user profiles with binary faithfulness and five fine-grained
unfaithfulness patterns.

Default input: data_json/new_profiles_*.json
Default output: data_json/annotated_new_profiles/annotated_<input_name>.json
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "api"))

from llm_api import llm_call  # noqa: E402


PATTERNS = [
    {
        "key": "pattern_1_unsupported_content_hallucination",
        "name": "P1: Unsupported Content Hallucination",
        "definition": (
            "Fabricating non-existent items, categories, attributes, behaviors, or evidence not "
            "present in the interaction history."
        ),
        "penalty": {"mild": 0.50, "moderate": 0.75, "severe": 1.00},
    },
    {
        "key": "pattern_2_behavioral_overgeneralization",
        "name": "P2: Behavioral Overgeneralization",
        "definition": (
            "Overstating rare or weakly supported observations, compressing multi-faceted behavior "
            "into an overly simple narrative, or treating limited evidence as a dominant behavioral pattern."
        ),
        "penalty": {"mild": 0.25, "moderate": 0.50, "severe": 0.75},
    },
    {
        "key": "pattern_3_unsupported_attribution",
        "name": "P3: Unsupported Attribution",
        "definition": (
            "Making ungrounded demographic, personal, or identity-related assumptions based on "
            "superficial behavioral cues."
        ),
        "penalty": {"mild": 0.50, "moderate": 0.75, "severe": 1.00},
    },
    {
        "key": "pattern_4_temporal_event_distortion",
        "name": "P4: Temporal Event Distortion",
        "definition": (
            "Distorting the explicit temporal order of observed interactions or events. Absence of "
            "temporal claims is not an error."
        ),
        "penalty": {"mild": 0.50, "moderate": 0.75, "severe": 1.00},
    },
    {
        "key": "pattern_5_unsupported_temporal_evolution",
        "name": "P5: Unsupported Temporal Evolution",
        "definition": (
            "Inferring or mischaracterizing a behavioral shift that is not supported by the sequential "
            "evidence, including fabricating non-existent temporal changes or reversing the direction "
            "of an observed trend. Absence of evolution claims is not an error."
        ),
        "penalty": {"mild": 0.50, "moderate": 0.75, "severe": 1.00},
    },
]

# Penalty lookup: pattern_key -> {severity_int -> penalty_float}
PENALTY_TABLE = {}
for _p in PATTERNS:
    PENALTY_TABLE[_p["key"]] = {1: _p["penalty"]["mild"], 2: _p["penalty"]["moderate"], 3: _p["penalty"]["severe"]}
# Also map support_status to pattern key for claims without explicit mapping
STATUS_TO_DEFAULT_PATTERN = {
    "unsupported": "pattern_1_unsupported_content_hallucination",
    "contradicted": "pattern_1_unsupported_content_hallucination",
    "overgeneralized": "pattern_2_behavioral_overgeneralization",
    "unsupported_attribution": "pattern_3_unsupported_attribution",
    "temporal_error": "pattern_5_unsupported_temporal_evolution",
}
# Severity keyword → int
SEVERITY_WORD_TO_INT = {"mild": 1, "moderate": 2, "severe": 3}


SYSTEM_PROMPT = (
    "You are a careful expert annotator for evidence-grounded user-profile faithfulness. "
    "Use only the provided interaction history as evidence. Do not reward profile fluency. "
    "Perform claim-level fact checking: decompose the profile into atomic checkable claims, "
    "align each claim to original behavior evidence, and then aggregate to binary and pattern labels. "
    "Do not penalize harmless omissions unless the remaining claim becomes unsupported, "
    "misleading, or contradicted."
)



def build_annotation_prompt(item: Dict[str, Any]) -> str:
    dataset = item.get("dataset", "UNKNOWN")
    user_id = item.get("user_id", "UNKNOWN")
    profiling_model = item.get("new_profiling_model") or item.get("profiling_model") or "UNKNOWN"
    profile = item.get("generated_profile") or item.get("profile") or ""
    history = item.get("interaction_history_text") or item.get("history") or ""

    pattern_text = "\n".join(
        f"### {p['name']}\n{p['definition']}" for p in PATTERNS
    )

    json_schema = {
        "is_faithful": "<true iff all five pattern labels are false; otherwise false>",
        "binary_label": "<faithful or unfaithful>",
        "claim_checks": [
            {
                "claim_id": "<C1, C2, ...>",
                "profile_claim": "<one atomic checkable claim from the profile>",
                "support_status": "<supported / unsupported / contradicted / overgeneralized / unsupported_attribution / temporal_error>",
                "claim_severity": "<0 supported, 1 mild, 2 moderate, 3 severe>",
                "mapped_pattern": "<one pattern key, or null if supported>",
                "history_evidence": "<specific supporting or contradicting history indices, or 'None found'>",
                "rationale": "<one concise sentence>",
            }
        ],
        "patterns": {
            p["key"]: {
                "name": p["name"],
                "label": "<true/false>",
                "severity": "<0 not present, 1 mild, 2 moderate, 3 severe>",
                "confidence": "<0.0-1.0>",
                "profile_quote": "<exact quote from generated profile, or 'None found'>",
                "history_evidence": "<supporting/contradicting history evidence with indices, or 'None found'>",
                "rationale": "<one concise sentence>",
            }
            for p in PATTERNS
        },
        "unfaithful_pattern_count": "<integer count of true pattern labels>",
        "primary_error_pattern": "<one pattern key if unfaithful, else null>",
        "claim_summary": {
            "total_claims": "<integer>",
            "supported": "<integer>",
            "unsupported": "<integer>",
            "contradicted": "<integer>",
            "overgeneralized": "<integer>",
            "unsupported_attribution": "<integer>",
            "temporal_error": "<integer>",
        },
        "faithfulness_score": "<float 0.0-1.0, computed as 1 - mean(claim_penalties)>",
        "faithfulness_level": "<fully_faithful / mostly_faithful / partially_faithful / largely_unfaithful>",
        "overall_confidence": "<0.0-1.0>",
        "summary": "<brief evidence-grounded assessment>",
    }

    return f"""Assess whether the GENERATED USER PROFILE is faithful to the GROUND-TRUTH INTERACTION HISTORY.

## Annotation Scope
Faithfulness means every substantive claim in the generated profile should be supported by the interaction history. We focus on content that is unsupported by or contradicted by the source history. Do NOT mark a profile unfaithful merely because it omits some source details, unless the omission causes an explicit unsupported or misleading claim.

## Required Fact-checking Procedure
1. Split the generated profile into atomic checkable claims following the ONE-PREDICATE rule: each claim should contain exactly one verifiable factual predicate. A sentence like "The user prefers luxury hotels and travels frequently with family" must be split into two claims. Do NOT over-split stylistic connectors or restate the same fact.
2. For each claim, compare it against the original interaction history and assign one support status: `supported`, `unsupported`, `contradicted`, `overgeneralized`, `unsupported_attribution`, or `temporal_error`.
3. For each non-supported claim, assign a severity level based on its impact on the overall user profile interpretation:
   - `1 mild`: locally overstated or weakly supported, but core meaning is consistent with history; does not change main profile conclusions.
   - `2 moderate`: has some evidential basis but substantially expands scope, frequency, or strength; may affect interpretation of user preferences.
   - `3 severe`: unsupported, contradicted, or fabricated claim that changes a central attribute of the user profile or would mislead downstream use.

   **Severity boundary examples (use as anchors):**
   - mild: History shows 2/70 reviews mention pool → profile says "occasionally notes pool facilities" (slight overstatement, direction correct)
   - moderate: History shows 3 mentions of price across 70 reviews → profile says "highly price-sensitive traveler" (expands limited evidence into dominant trait)
   - severe: No family/children mentions in history → profile says "frequently travels with family" (fabricates central demographic attribute)
   - severe: History shows increasing ratings over time → profile says "preferences declined over the period" (contradicts observed trend)
   - mild: History shows user stayed at 5 Hilton properties → profile says "shows loyalty to Hilton brand" (reasonable low-risk inference from evidence)
   - moderate: History shows 2 negative reviews mentioning staff → profile says "consistently critical of service quality across all stays" (substantially overgeneralizes)

4. Map every non-supported claim to exactly one of the five pattern keys. If a claim could fit multiple patterns, choose the most specific one: temporal errors (P4/P5) before attribution (P3), attribution before overgeneralization (P2), and overgeneralization before content hallucination (P1).
5. Aggregate claim-level decisions into the five pattern labels and then into the binary label.

## Metadata
- Dataset: {dataset}
- User ID: {user_id}
- Profiling model: {profiling_model}

## Five Fine-grained Unfaithfulness Patterns
{pattern_text}

## Decision Rules
1. Assign `is_faithful=true` only if all five pattern labels are false. This is a STRICT metric: any single unsupported claim triggers unfaithful. The faithfulness_score provides the graded complement.
2. A pattern label should be true only when at least one claim-level fact check maps to that pattern.
3. For P4 and P5, label false if the profile makes no explicit temporal order/evolution claim.
4. Evidence must cite exact profile text and history indices whenever possible.
5. Return ONLY valid JSON. Do not include Markdown fences or extra commentary.

## Required JSON Schema
{json.dumps(json_schema, ensure_ascii=False, indent=2)}

## GENERATED USER PROFILE
{profile}

## GROUND-TRUTH INTERACTION HISTORY
{history}
"""



def strip_json_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
        if text.lower().startswith("json\n"):
            text = text[5:].strip()
    return text


def parse_judge_output(raw: str) -> Dict[str, Any]:
    text = strip_json_fence(raw)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return {"parse_error": True, "raw_output": raw}


def normalize_annotation(parsed: Dict[str, Any]) -> Dict[str, Any]:
    if parsed.get("parse_error"):
        return parsed

    patterns = parsed.setdefault("patterns", {})
    true_count = 0
    for p in PATTERNS:
        entry = patterns.setdefault(p["key"], {})
        entry.setdefault("name", p["name"])
        label = entry.get("label", False)
        if isinstance(label, str):
            label = label.strip().lower() == "true"
        entry["label"] = bool(label)
        if entry["label"]:
            true_count += 1
        entry.setdefault("severity", 0 if not entry["label"] else 1)
        entry.setdefault("confidence", 0.0)
        entry.setdefault("profile_quote", "None found")
        entry.setdefault("history_evidence", "None found")
        entry.setdefault("rationale", "")

    parsed["unfaithful_pattern_count"] = true_count
    parsed["is_faithful"] = true_count == 0
    parsed["binary_label"] = "faithful" if parsed["is_faithful"] else "unfaithful"

    if parsed.get("primary_error_pattern") not in [p["key"] for p in PATTERNS]:
        parsed["primary_error_pattern"] = next(
            (p["key"] for p in PATTERNS if patterns[p["key"]].get("label") is True),
            None,
        )

    # ── Claim-level aggregation ──
    claim_checks = parsed.setdefault("claim_checks", [])

    # Compute claim_summary
    status_counts = {
        "supported": 0, "unsupported": 0, "contradicted": 0,
        "overgeneralized": 0, "unsupported_attribution": 0, "temporal_error": 0,
    }
    total_penalty = 0.0
    max_penalty = 0.0
    severe_count = 0
    claim_penalties = []
    for cc in claim_checks:
        status = cc.get("support_status", "supported")
        if status in status_counts:
            status_counts[status] += 1
        elif status == "supported":
            status_counts["supported"] += 1
        else:
            status_counts["unsupported"] += 1  # fallback

        # Compute per-claim penalty
        if status == "supported":
            penalty = 0.0
        else:
            sev_raw = cc.get("claim_severity", 2)
            if isinstance(sev_raw, str):
                sev_raw = SEVERITY_WORD_TO_INT.get(sev_raw.strip().lower(), 2)
            sev_int = max(1, min(3, int(sev_raw) if sev_raw else 2))
            pattern_key = cc.get("mapped_pattern") or STATUS_TO_DEFAULT_PATTERN.get(status, "pattern_1_unsupported_content_hallucination")
            penalty = PENALTY_TABLE.get(pattern_key, {}).get(sev_int, 0.5)
            if sev_int == 3:
                severe_count += 1
        total_penalty += penalty
        max_penalty = max(max_penalty, penalty)
        claim_penalties.append(penalty)

    total_claims = len(claim_checks) if claim_checks else 1  # avoid /0

    # Hybrid score: combines mean penalty with worst-case penalty to resist dilution
    # score = 1 - (0.7 * mean_penalty + 0.3 * max_penalty)
    mean_penalty = total_penalty / total_claims
    hybrid_raw = 0.7 * mean_penalty + 0.3 * max_penalty
    faithfulness_score = round(max(0.0, min(1.0, 1.0 - hybrid_raw)), 4)

    # Determine faithfulness_level
    if faithfulness_score == 1.0:
        faithfulness_level = "fully_faithful"
    elif faithfulness_score >= 0.80:
        faithfulness_level = "mostly_faithful"
    elif faithfulness_score >= 0.50:
        faithfulness_level = "partially_faithful"
    else:
        faithfulness_level = "largely_unfaithful"

    parsed["claim_summary"] = {
        "total_claims": len(claim_checks),
        **status_counts,
        "severe_claim_count": severe_count,
        "max_claim_penalty": round(max_penalty, 4),
    }
    parsed["faithfulness_score"] = faithfulness_score
    parsed["faithfulness_level"] = faithfulness_level
    parsed.setdefault("overall_confidence", 0.0)
    parsed.setdefault("summary", "")
    return parsed



def load_json_list(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "results" in data:
        data = data["results"]
    if not isinstance(data, list):
        raise ValueError(f"Expected list or dict with results in {path}, got {type(data)}")
    return data


def build_done_keys(results: List[Dict[str, Any]]) -> set:
    done = set()
    for r in results:
        done.add(
            (
                r.get("user_id"),
                r.get("dataset"),
                r.get("new_profiling_model") or r.get("profiling_model"),
            )
        )
    return done


def select_input_files(data_dir: Path, input_file: Optional[str]) -> List[Path]:
    if input_file:
        path = Path(input_file)
        if not path.is_absolute():
            path = data_dir / path
        return [path]
    return sorted(data_dir.glob("new_profiles_*.json"))


def judge_max_tokens(model: str) -> int:
    return 8192 if "gemini" in model.lower() else 4096


def process_file(args: argparse.Namespace, input_path: Path, output_dir: Path) -> None:
    items = load_json_list(input_path)
    if args.max_items is not None:
        items = items[: args.max_items]

    output_path = output_dir / f"annotated_{input_path.name}"
    output_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    if args.resume and output_path.exists():
        with output_path.open("r", encoding="utf-8") as f:
            previous = json.load(f)
        results = previous.get("results", [])
        print(f"[resume] {input_path.name}: loaded {len(results)} previous results")

    done_keys = build_done_keys(results)

    metadata = {
        "source_file": str(input_path),
        "judge_model": args.judge_model,
        "pattern_names": {p["key"]: p["name"] for p in PATTERNS},
        "total_input_items": len(items),
    }

    def save() -> None:
        payload = {
            "metadata": {
                **metadata,
                "total_annotated": len(results),
                "total_faithful": sum(
                    1 for r in results if r.get("annotation", {}).get("is_faithful") is True
                ),
                "total_unfaithful": sum(
                    1 for r in results if r.get("annotation", {}).get("is_faithful") is False
                ),
            },
            "results": results,
        }
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"\n=== Annotating {input_path.name} ({len(items)} items) ===")
    print(f"Output: {output_path}")

    for idx, item in enumerate(items, start=1):
        user_id = item.get("user_id")
        dataset = item.get("dataset")
        profile_model = item.get("new_profiling_model") or item.get("profiling_model")
        key = (user_id, dataset, profile_model)
        if key in done_keys:
            continue

        if not item.get("generated_profile") and not item.get("profile"):
            print(f"[{idx}/{len(items)}] SKIP missing profile: user={user_id}")
            continue
        if not item.get("interaction_history_text") and not item.get("history"):
            print(f"[{idx}/{len(items)}] SKIP missing history: user={user_id}")
            continue

        prompt = build_annotation_prompt(item)
        if args.dry_run:
            print(prompt[:4000])
            print("\n[dry_run] Prompt preview only; no API call made.")
            return

        print(f"[{idx}/{len(items)}] user={user_id}, dataset={dataset}, profile_model={profile_model}")
        raw = llm_call(
            prompt,
            model=args.judge_model,
            system_prompt=SYSTEM_PROMPT,
            temperature=0,
            max_tokens=judge_max_tokens(args.judge_model),
            timeout=args.timeout,
        )

        parsed = normalize_annotation(parse_judge_output(raw)) if raw else {"parse_error": True, "raw_output": ""}
        annotated = dict(item)
        annotated["annotation"] = parsed
        annotated["raw_annotation_output"] = raw
        results.append(annotated)

        if len(results) % args.save_every == 0:
            save()
            print(f"  [saved] {len(results)} annotations")
        if args.sleep > 0:
            time.sleep(args.sleep)

    save()
    print(f"[OK] Saved {len(results)} annotations to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Annotate data_json/new_profiles_*.json with binary and fine-grained faithfulness labels."
    )
    parser.add_argument("--data_dir", type=str, default=str(ROOT / "data_json"))
    parser.add_argument("--input", type=str, default=None, help="Single input file name/path. Default: all new_profiles_*.json")
    parser.add_argument("--output_dir", type=str, default=str(ROOT / "data_json" / "annotated_new_profiles"))
    parser.add_argument("--judge_model", type=str, default="gpt-5.4")

    parser.add_argument("--max_items", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry_run", action="store_true", help="Print the first prompt and exit without API calls")
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--sleep", type=float, default=0.5)
    parser.add_argument("--timeout", type=int, default=240)
    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    input_files = select_input_files(data_dir, args.input)
    if not input_files:
        raise FileNotFoundError(f"No input files found in {data_dir} matching new_profiles_*.json")

    for input_path in input_files:
        process_file(args, input_path.resolve(), output_dir)


if __name__ == "__main__":
    main()
