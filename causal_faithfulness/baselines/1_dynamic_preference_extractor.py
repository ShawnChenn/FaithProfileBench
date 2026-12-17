#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Dynamic Preference Extractor
Extracts temporally-ordered preference claims from NL user profiles.
"""

import json
from typing import List, Dict, Optional
from pathlib import Path


# ──────────────────── Configuration ────────────────────
from openrouter_client import DEFAULT_MODEL, chat, require_api

MODEL = DEFAULT_MODEL


def call_llm_api_b(content: str, model: str = DEFAULT_MODEL, max_retries: int = 3, sleep_secs: int = 2) -> str:
    """Kept for backward compatibility; the same OpenRouter endpoint as call_llm_api."""
    return chat(content, model=model, max_retries=max_retries, sleep_secs=sleep_secs)


def call_llm_api(prompt: str, model=MODEL, max_retries: int = 3, sleep_secs: float = 2) -> str:
    """Call the model through the shared OpenRouter client."""
    return chat(prompt, model=model, max_retries=max_retries, sleep_secs=sleep_secs)


# ──────────────────── Extraction Prompt ────────────────────
def _profile_to_text(profile) -> str:
    """Convert profile payload to stable text for prompting."""
    if isinstance(profile, (dict, list)):
        return json.dumps(profile, ensure_ascii=False, indent=2)
    return str(profile)


def build_extraction_prompt(profile: str) -> str:
    """Build prompt for extracting temporal behavior summaries from one profile."""
    profile_text = _profile_to_text(profile)
    return f"""You are an expert at auditing whether a generated user profile is faithful to the temporal order of observed behavior.

## Task
Read the profile **sentence by sentence** and extract every statement that summarizes behavior using temporal information.

Do NOT extract all preference statements. Extract only statements whose truth depends on time/order/sequence/recency/consistency over the interaction history.

## What to Extract as `temporal_behavior_summaries`
Include statements about:
- Explicit changes or shifts: "initially X, later Y", "shifted from A to B", "recently stopped X"
- Chronological progression: "early reviews focused on X, later reviews focused on Y"
- Sequential or repeated behavior across time: "returned to X", "updated a review", "rating improved/dropped later"
- Recency/early/late claims: "recently", "initially", "later", "over time", "throughout the history"
- **Consistency/no-shift claims**: "behavior remains consistent", "no clear temporal shift", "stable over time"

Important: A sentence saying the behavior is stable or has no temporal shift is still temporal information. Do NOT skip it. It must be extracted and later checked against the interaction history.

Granularity requirement:
- Do not return only one broad umbrella sentence when the profile contains multiple temporal cues.
- Split into atomic, checkable summaries (each summary should contain one temporal assertion).
- If temporal information exists, aim for 3-6 summaries for this profile.
- If only one explicit temporal sentence exists (e.g., only a no-shift sentence), still try to extract 2-3 additional temporal summaries grounded in nearby wording (e.g., "throughout", "across", "early/late", "recent", "repeated").

Exclude purely static summaries that do not depend on time/order, such as "the user likes sushi" or "the user values clean rooms", unless the sentence also says this behavior is early/later/recent/throughout/consistent/no-shift.

## Output Format (strict JSON)
Return ONLY JSON:
```json
{{
  "temporal_behavior_summaries": [
    {{
      "summary": "atomic temporal behavior summary",
      "temporal_type": "shift|progression|recent_change|early_late_order|repeated_behavior|consistency|no_shift",
      "evidence_in_profile": "exact sentence fragment from the profile",
      "requires_temporal_grounding": true
    }}
  ],
  "has_temporal_information": true
}}
```

If there is no temporal behavior summary at all, return an empty list and `has_temporal_information: false`.

---

## USER PROFILE:
{profile_text}
"""


def build_pairwise_extraction_prompt(original_profile, counterfactual_profile) -> str:
    """Build the prompt for the verbatim temporal claims of an original / counterfactual pair.

    The prompt lists the kinds of temporal statements with examples (shifts,
    progression, recency, consistency, repeated behaviour), asks for a
    sentence-by-sentence and clause-by-clause pass and a final completeness
    check, and shows one illustrative example. The repository's earlier prompt
    skipped many consistency and repeated-behaviour statements.
    """
    original_text = _profile_to_text(original_profile)
    counterfactual_text = _profile_to_text(counterfactual_profile)
    return f"""You are an expert at auditing temporal faithfulness in generated user profiles.

## Task
You are given two generated profiles for the same user:
1. ORIGINAL_PROFILE: generated from the original chronological interaction history
2. COUNTERFACTUAL_PROFILE: generated from the same interactions in reversed temporal order

Read each profile sentence by sentence and clause by clause. For each side, identify and copy verbatim every sentence or clause whose truth depends on time, order, recency, or consistency over the interaction history.

## What Counts as a Temporal Claim (extract all of these)
- Changes and shifts: "initially", "later", "shifted from", "transitioned", "evolved", "recently stopped", "grew into", "expanded to", "broadened", "moved on to", "developed a taste for", "a growing interest in"
- Chronological progression: "early reviews", "later reviews", "over time", "gradually", "increasingly", "first ... then ...", "progressed from ... to ..."
- Recency: "recently", "most recent", "latest", "in the final entries", "by the end"
- Consistency and no-shift statements: "consistently", "remains", "throughout", "stable", "no clear change", "continues to", "has not changed", "always", "never", "a consistent interest in", "stays the dominant theme"
- Repeated or returning behaviour: "returns to", "repeatedly", "frequent", "often visits", "revisits", "a pattern of repeat visits"
- Statements that place a preference in time: "early", "late", "periodic", "from the beginning", "across the history"

A statement about a stable preference is a temporal claim when it says that the preference held over time. Extract it. Missing a temporal statement is worse than listing a borderline one.

## Rules
- One entry is one sentence or one independent clause. A sentence with two temporal clauses yields two entries.
- Do not merge, summarize or paraphrase: copy the exact words.
- Keep the order of appearance. "position" is the 1-based rank of the claim among that profile's temporal claims.
- Before you answer, re-read the profile once more and add every temporal statement that is not yet in your list.

## What to EXCLUDE
Only statements with no time-related meaning at all, such as "the user likes sushi" or "values clean rooms". The same statement with "always", "consistently", "early" or "later" added is temporal.

## Example (illustrative)
Profile excerpt: "The user consistently prefers seafood. Initially they reviewed only casual spots, but later shifted to fine dining, and they often return to their favourite oyster bar. They value attentive service."
Temporal claims: 1. "The user consistently prefers seafood." (consistency)  2. "Initially they reviewed only casual spots" (early_late_order)  3. "later shifted to fine dining" (shift)  4. "they often return to their favourite oyster bar" (repeated_behavior)
Not extracted: "They value attentive service." (no time-related meaning)

## Output Format (strict JSON)
Return ONLY JSON:
```json
{{
  "original": {{
    "temporal_claims": [
      {{"claim": "<EXACT verbatim sentence or clause copied from ORIGINAL_PROFILE>", "temporal_type": "shift|progression|recent_change|early_late_order|repeated_behavior|consistency|no_shift", "position": 1}}
    ],
    "has_temporal_information": true
  }},
  "counterfactual": {{
    "temporal_claims": [
      {{"claim": "<EXACT verbatim sentence or clause copied from COUNTERFACTUAL_PROFILE>", "temporal_type": "shift|progression|recent_change|early_late_order|repeated_behavior|consistency|no_shift", "position": 1}}
    ],
    "has_temporal_information": true
  }}
}}
```

- `claim`: the **exact** sentence from the profile, verbatim, no rewording.
- `temporal_type`: classify the temporal signal type.
- `position`: the ordinal position (1-indexed) of this claim in the profile (1 = first temporal sentence found).

If one profile contains no temporal claim at all, return an empty list for that side and `has_temporal_information: false`.

---
## ORIGINAL_PROFILE
{original_text}

---
## COUNTERFACTUAL_PROFILE
{counterfactual_text}
"""


# ──────────────────── Parse Extraction Output ────────────────────
def parse_extraction_output(raw: str) -> Dict:
    """Parse LLM output to extract temporal behavior summaries."""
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
        # Try to find JSON block
        import re
        match = re.search(r'\{[\s\S]*\}', text)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        
        # Fallback
        return {
            "temporal_behavior_summaries": [],
            "dynamic_claims": [],
            "has_temporal_information": False,
            "has_temporal_dynamics": False,
            "parse_error": True,
            "raw_output": raw
        }


def _claim_to_text(item) -> str:
    """Convert a temporal claim item to a backward-compatible text string."""
    if isinstance(item, dict):
        return str(item.get("claim") or item.get("summary") or "").strip()
    return str(item).strip()


def normalize_extraction_result(result: Dict) -> Dict:
    """Normalize extraction result supporting both new temporal_claims and legacy temporal_behavior_summaries."""
    # Support both new (temporal_claims) and old (temporal_behavior_summaries) field names
    claims = result.get("temporal_claims")
    if claims is None:
        claims = result.get("temporal_behavior_summaries")
    if claims is None:
        claims = result.get("dynamic_claims", [])
    if not isinstance(claims, list):
        claims = []

    claim_texts = [_claim_to_text(item) for item in claims]
    claim_texts = [c for c in claim_texts if c]

    result["temporal_claims"] = claims
    # Backward-compatible fields
    result["temporal_behavior_summaries"] = claims
    result["dynamic_claims"] = claim_texts
    result["has_temporal_information"] = bool(claim_texts)
    result["has_temporal_dynamics"] = bool(claim_texts)
    return result



# ──────────────────── Main Extraction Function ────────────────────
def extract_dynamic_preferences(
    profile: str,
    backend: str = "openrouter",
    model: str = DEFAULT_MODEL
) -> Dict:
    """
    Extract temporal behavior summaries from a user profile.
    
    Args:
        profile: NL user profile text
        backend: OpenRouter (api_a and api_b are legacy aliases)
        model: OpenRouter model identifier
    
    Returns:
        Dict containing:
            - temporal_behavior_summaries: List[Dict] - temporal behavior summaries
            - dynamic_claims: List[str] - backward-compatible summary texts
            - has_temporal_information: bool
    """
    prompt = build_extraction_prompt(profile)
    
    if backend == "api_b":
        raw_output = call_llm_api_b(prompt, model=model)
    else:
        raw_output = call_llm_api(prompt, model=model)
    
    if not raw_output:
        return {
            "temporal_behavior_summaries": [],
            "dynamic_claims": [],
            "has_temporal_information": False,
            "has_temporal_dynamics": False,
            "error": "Empty LLM response"
        }
    
    result = normalize_extraction_result(parse_extraction_output(raw_output))
    result["raw_output"] = raw_output
    return result


def extract_temporal_behavior_pair(
    original_profile,
    counterfactual_profile,
    backend: str = "openrouter",
    model: str = DEFAULT_MODEL
) -> Dict:
    """Extract temporal behavior summaries from original/counterfactual profiles in one paired prompt."""
    prompt = build_pairwise_extraction_prompt(original_profile, counterfactual_profile)

    if backend == "api_b":
        raw_output = call_llm_api_b(prompt, model=model)
    else:
        raw_output = call_llm_api(prompt, model=model)

    if not raw_output:
        empty = {
            "temporal_behavior_summaries": [],
            "dynamic_claims": [],
            "has_temporal_information": False,
            "has_temporal_dynamics": False,
            "error": "Empty LLM response"
        }
        return {"original": empty.copy(), "counterfactual": empty.copy(), "raw_output": ""}

    result = parse_extraction_output(raw_output)
    if not {"original", "counterfactual"}.issubset(result):
        raise ValueError("Invalid pair extraction response")
    original = normalize_extraction_result(result.get("original", {}))
    counterfactual = normalize_extraction_result(result.get("counterfactual", {}))
    return {
        "original": original,
        "counterfactual": counterfactual,
        "raw_output": raw_output
    }



# ──────────────────── Batch Processing ────────────────────
def process_profile_pairs(
    original_profiles_path: str,
    counterfactual_profiles_path: str,
    output_path: str,
    backend: str = "openrouter",
    model: str = DEFAULT_MODEL,
    max_users: Optional[int] = None
):
    """
    Process pairs of original and counterfactual profiles.
    
    Args:
        original_profiles_path: Path to original profiles JSON
        counterfactual_profiles_path: Path to counterfactual profiles JSON
        output_path: Path to save extracted claims
        backend: OpenRouter (api_a and api_b are legacy aliases)
        model: model name
        max_users: Maximum number of users to process
    """
    print(f"Loading profiles...")
    from bench_data_loader import SHORT_P, read_rows
    def profiles(path):
        if Path(path).suffix == ".jsonl":
            return list(read_rows(path))
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))

    def index(rows):
        result = {}
        for row in rows:
            key = int(row["source_index"]) if "source_index" in row else (
                row["user_id"], row["original_profiling_model"])
            if key in result or not row["profile"].strip():
                raise ValueError(f"Duplicate key or empty profile: {key}")
            result[key] = row
        return result

    if not Path(counterfactual_profiles_path).is_file():
        raise FileNotFoundError("Provide counterfactual profiles generated from reversed histories. See README.")
    if Path(original_profiles_path).resolve() == Path(counterfactual_profiles_path).resolve():
        raise ValueError("Use a separate file of profiles generated from reversed histories")
    ori_dict = index(profiles(original_profiles_path))
    cf_dict = index(profiles(counterfactual_profiles_path))
    common_keys = set(cf_dict)
    if not common_keys or not common_keys.issubset(ori_dict):
        raise ValueError("Counterfactual profiles must match originals by source_index")
    require_api()
    print(f"Found {len(common_keys)} common profile pairs")
    
    if max_users:
        common_keys = list(sorted(common_keys))[:max_users]
        print(f"Processing {max_users} profile pairs")
    
    results = []
    
    for idx, key in enumerate(sorted(common_keys), 1):
        user_id = ori_dict[key]["user_id"]
        profiling_model = ori_dict[key].get("profiling_model") or ori_dict[key]["original_profiling_model"]
        print(f"\n[{idx}/{len(common_keys)}] Processing user: {user_id} | model: {profiling_model}")
        
        ori_record = ori_dict[key]
        cf_record = cf_dict[key]
        ori_profile = ori_record.get('profile', '')
        cf_profile = cf_record.get('profile', '')
        
        print(f"  Extracting temporal behavior summaries from original/counterfactual pair...")
        pair_result = extract_temporal_behavior_pair(ori_profile, cf_profile, backend, model)
        if not pair_result.get("raw_output"):
            raise ValueError(f"Empty response for {key}")
        ori_result = pair_result.get("original", {})
        cf_result = pair_result.get("counterfactual", {})
        
        result = {
            **({"source_index": key} if isinstance(key, int) else {}),
            "user_id": user_id,
            "dataset": ori_record.get("dataset"),
            "original_profiling_model": profiling_model,
            "generation_model": ori_record.get("generation_model"),
            "active_patterns": ([p for p in SHORT_P if ori_record[p]] if "P1" in ori_record
                                else ori_record.get("active_patterns", [])),
            "original": {
                "profile": ori_profile,
                "temporal_claims": ori_result.get("temporal_claims", []),
                "dynamic_claims": ori_result.get("dynamic_claims", []),
                "has_temporal_information": ori_result.get("has_temporal_information", False),
            },
            "counterfactual": {
                "profile": cf_profile,
                "temporal_claims": cf_result.get("temporal_claims", []),
                "dynamic_claims": cf_result.get("dynamic_claims", []),
                "has_temporal_information": cf_result.get("has_temporal_information", False),
            },
            "raw_output": pair_result.get("raw_output", "")
        }
        
        results.append(result)
        
        print(f"    Original: {len(ori_result.get('dynamic_claims', []))} temporal claims (verbatim)")
        print(f"    Counterfactual: {len(cf_result.get('dynamic_claims', []))} temporal claims (verbatim)")
        
        # Periodic save
        if idx % 10 == 0:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"  Saved {len(results)} results")

    
    # Final save
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\nExtraction complete. Results saved to: {output_path}")
    return results


# ──────────────────── CLI ────────────────────
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Extract temporal behavior summaries from original/counterfactual profiles")
    parser.add_argument("--original", type=str, required=True,
                        help="Path to original profiles JSON")
    parser.add_argument("--counterfactual", type=str, required=True,
                        help="Path to counterfactual profiles JSON")
    parser.add_argument("--output", type=str, required=True,
                        help="Path to save extracted claims")
    parser.add_argument("--backend", type=str, default="openrouter", choices=["openrouter", "api_a", "api_b"],
                        help="LLM backend")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help="OpenRouter model identifier")
    parser.add_argument("--max_users", type=int, default=None,
                        help="Maximum number of users to process")
    
    args = parser.parse_args()
    
    process_profile_pairs(
        original_profiles_path=args.original,
        counterfactual_profiles_path=args.counterfactual,
        output_path=args.output,
        backend=args.backend,
        model=args.model,
        max_users=args.max_users
    )


# Example usage:
# python 1_dynamic_preference_extractor.py \
#   --original ../user_profiles/amazon_profiles_original.json \
#   --counterfactual ../user_profiles/amazon_profiles_counterfactual.json \
#   --output extracted_claims.json \
#   --max_users 100
