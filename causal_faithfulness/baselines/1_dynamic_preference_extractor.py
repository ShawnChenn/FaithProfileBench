#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Dynamic Preference Extractor
Extracts temporally-ordered preference claims from NL user profiles.
"""

import json
import hashlib
import time
import requests
from typing import List, Dict, Optional
from pathlib import Path
import os


# ──────────────────── Configuration ────────────────────
TOKEN = os.environ.get("LLM_API_TOKEN", "")
URL = os.getenv("LLM_API_URL", "")
HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {TOKEN}",
}
MODEL = "deepseek-v3.1-terminus"

# LLM API B credentials
APP = os.environ.get("LLM_API_APP", "default")
SECRET = os.environ.get("LLM_API_SECRET", "")
API_URL = f'https://YOUR_LLM_API_URL/pub_api.access?api=chatgpt.completions_api&app={APP}'


# ──────────────────── LLM Call ────────────────────
def call_llm_api_b(content: str, model: str = "gpt-4.1", max_retries: int = 3, sleep_secs: int = 2) -> str:
    """Call LLM API B with retry logic."""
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
            src_str = f"{timestamp}{SECRET}{param_str}{timestamp}"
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


def call_llm_api(prompt: str, model=MODEL, max_retries: int = 3, sleep_secs: float = 2) -> str:
    """Call LLM API with retry logic."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
    }
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(URL, headers=HEADERS, data=json.dumps(payload), timeout=180)
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]["content"].strip()
            else:
                print(f"[warn] API status {resp.status_code} (attempt {attempt})")
        except Exception as e:
            print(f"[warn] API error {e} (attempt {attempt})")
        time.sleep(sleep_secs)
    return ""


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
    """Build prompt for extracting verbatim temporal claims from original/counterfactual profile pair."""
    original_text = _profile_to_text(original_profile)
    counterfactual_text = _profile_to_text(counterfactual_profile)
    return f"""You are an expert at auditing temporal faithfulness in generated user profiles.

## Task
You are given two generated profiles for the same user:
1. ORIGINAL_PROFILE: generated from the original chronological interaction history
2. COUNTERFACTUAL_PROFILE: generated from the same interactions in reversed temporal order

Read **each profile sentence by sentence**. For each side, identify and **copy verbatim** every sentence (or clause) whose truth depends on temporal order, sequence, recency, or consistency over the interaction history.

## CRITICAL: Verbatim Extraction Rules
- **DO NOT summarize or paraphrase.** Copy the exact original sentence from the profile.
- **DO NOT merge multiple sentences into one.** Each sentence that contains temporal information should be a separate entry.
- **Preserve the order of appearance** in the profile. The first temporal claim in the profile should be the first entry in your output list.
- **One claim = one sentence or one independent clause.** If a single sentence contains two distinct temporal assertions joined by "and" or ";", you may split them into two entries, but each must still be verbatim text from the profile.

## What Qualifies as a Temporal Claim
A sentence qualifies if it contains any of the following temporal signals:
- Explicit changes or shifts: "initially", "later", "shifted from", "transitioned", "evolved", "recently stopped"
- Chronological progression: "early reviews", "later reviews", "over time", "gradually"
- Recency markers: "recently", "most recent", "latest"
- Temporal scope: "throughout", "across all reviews", "consistently over time", "from the beginning"
- **Consistency/no-shift assertions**: "remains consistent", "no clear temporal shift", "stable throughout", "has not changed"
- Sequential or repeated behavior: "returned to", "repeated", "continued to"

Important: A sentence saying the behavior is stable or has no temporal shift IS temporal information. Do NOT skip it.

## What to EXCLUDE
- Pure static preference statements with NO temporal signal: "the user likes sushi", "values clean rooms", "prefers Italian restaurants"
- These are excluded because they make no claim about when/how the behavior occurred over time.

## Granularity Requirement
- Each profile typically contains 3-8 sentences with temporal signals. Extract ALL of them, not just one.
- If you find yourself returning fewer than 3 claims for a side that has multiple paragraphs, re-read the profile -- you are likely missing sentences with "throughout", "consistently", "across", "over time", etc.
- Do NOT collapse multiple temporal sentences into one umbrella claim.

## Output Format (strict JSON)
Return ONLY JSON:
```json
{{
  "original": {{
    "temporal_claims": [
      {{
        "claim": "<EXACT verbatim sentence copied from ORIGINAL_PROFILE>",
        "temporal_type": "shift|progression|recent_change|early_late_order|repeated_behavior|consistency|no_shift",
        "position": 1
      }}
    ],
    "has_temporal_information": true
  }},
  "counterfactual": {{
    "temporal_claims": [
      {{
        "claim": "<EXACT verbatim sentence copied from COUNTERFACTUAL_PROFILE>",
        "temporal_type": "shift|progression|recent_change|early_late_order|repeated_behavior|consistency|no_shift",
        "position": 1
      }}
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
    backend: str = "api_a",
    model: str = "gpt-4.1"
) -> Dict:
    """
    Extract temporal behavior summaries from a user profile.
    
    Args:
        profile: NL user profile text
        backend: "api_a" or "api_b"
        model: model name (for api_b)
    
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
    backend: str = "api_a",
    model: str = "gpt-4.1"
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
    backend: str = "api_a",
    model: str = "gpt-4.1",
    max_users: Optional[int] = None
):
    """
    Process pairs of original and counterfactual profiles.
    
    Args:
        original_profiles_path: Path to original profiles JSON
        counterfactual_profiles_path: Path to counterfactual profiles JSON
        output_path: Path to save extracted claims
        backend: "api_a" or "api_b"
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
    if backend == "api_a" and not (URL and TOKEN):
        raise ValueError("Set LLM_API_URL and LLM_API_TOKEN")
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
    parser.add_argument("--backend", type=str, default="api_a", choices=["api_a", "api_b"],
                        help="LLM backend")
    parser.add_argument("--model", type=str, default="gpt-4.1",
                        help="Model name (for API-B backend)")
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
