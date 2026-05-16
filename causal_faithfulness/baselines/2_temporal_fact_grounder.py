#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Temporal Fact Grounder
Verifies dynamic claims against interaction history and validates temporal evolution.
"""

import json
import hashlib
import time
import requests
from typing import List, Dict, Optional, Tuple
from pathlib import Path


# ──────────────────── Configuration ────────────────────
TOKEN = "DfOhowWRfhy6gigEo7V6uK31@1"
URL = "http://v2.open.venus.oa.com/llmproxy/chat/completions"
HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {TOKEN}",
}
MODEL = "deepseek-v3.1-terminus"

# xdata API credentials
APP = "xdata"
SECRET = "xdata#2023"
API_URL = f'http://api-skynetyu.woa.com/api/pub_api.access?api=chatgpt.completions_api&app={APP}'


# ──────────────────── LLM Call ────────────────────
def llm_call_xdata(content: str, model: str = "gpt-4.1", max_retries: int = 3, sleep_secs: int = 2) -> str:
    """Call xdata API with retry logic."""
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


def venus_call_llm(prompt: str, max_retries: int = 3, sleep_secs: float = 2) -> str:
    """Call Venus API with retry logic."""
    payload = {
        "model": MODEL,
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


# ──────────────────── History Formatting ────────────────────
def load_interaction_histories(path: str) -> Dict:
    """Load JSONL interaction histories, keyed by user_id."""
    user_data = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            user_data[record["user_id"]] = record
    return user_data


def format_interaction_history(record: dict) -> str:
    """Format a user's raw interaction history into a readable string."""
    titles = record.get("historyList", [])
    reviews = record.get("reviewList", [])
    categories = record.get("categoryList", [])
    ratings = record.get("ratingList", [])

    lines = []
    for i, title in enumerate(titles):
        rating = ratings[i] if i < len(ratings) else "N/A"
        review = reviews[i] if i < len(reviews) else ""
        cats = categories[i] if i < len(categories) else []
        cat_str = " > ".join(cats) if isinstance(cats, list) and cats else "N/A"

        # Map rating to sentiment label
        if isinstance(rating, (int, float)):
            if rating >= 4:
                sentiment = "like"
            elif rating <= 2:
                sentiment = "dislike"
            else:
                sentiment = "neutral"
        else:
            sentiment = "unknown"

        entry = f"[{i+1}] Title: {title} | Category: {cat_str} | Rating: {rating}/5 ({sentiment})"
        if review:
            entry += f" | Review: {review}"
        lines.append(entry)

    return "\n".join(lines)


# ──────────────────── Grounding Prompt ────────────────────
def build_grounding_prompt(claims: List[str], history: str) -> str:
    """Build prompt for grounding dynamic claims against history."""
    claims_text = "\n".join([f"{i+1}. {claim}" for i, claim in enumerate(claims)])
    
    return f"""You are an expert fact-checker verifying temporal preference claims against sequential interaction history.

## Task
Given a list of **dynamic preference claims** extracted from a user profile and the user's **chronological interaction history**, verify each claim to determine:
1. Whether the claimed preference/behavior is supported by the history
2. Whether the described **temporal evolution** (order, direction, progression) strictly aligns with the chronological sequence in the history

## Verification Criteria
A claim is **GROUNDED** if and only if:
- **Existence**: The mentioned items, preferences, or behaviors appear in the history
- **Temporal Alignment**: The described temporal order/evolution matches the actual chronological sequence
  - If the claim says "initially X, then Y", history must show X appearing before Y
  - If the claim says "shifted from A to B", history must show this directional change
  - The intensity/frequency described must match the actual pattern

A claim is **NOT GROUNDED** if:
- Mentioned items/preferences don't exist in history (hallucination)
- Temporal order is reversed or distorted
- Evolution direction contradicts the data (e.g., claims increasing interest when history shows decline)
- Exaggerates the significance of rare events

## Output Format (strict JSON)
For each claim, return:
```json
{{
  "grounded_claims": [
    {{
      "claim_id": 1,
      "claim": "original claim text",
      "is_grounded": true/false,
      "evidence": "specific evidence from history (cite interaction indices) or reason for rejection",
      "temporal_alignment": "correct/incorrect/not_applicable"
    }},
    ...
  ],
  "summary": {{
    "total_claims": <number>,
    "grounded_count": <number>,
    "grounding_rate": <grounded/total>
  }}
}}
```

---

## DYNAMIC PREFERENCE CLAIMS:
{claims_text}

## GROUND-TRUTH INTERACTION HISTORY (chronologically ordered, index = temporal position):
{history}
"""


# ──────────────────── Parse Grounding Output ────────────────────
def parse_grounding_output(raw: str) -> Dict:
    """Parse LLM output for grounding results."""
    text = raw.strip()
    
    # Remove markdown code fences
    if text.startswith("```"):
        lines = text.split("\n")
        start = 1 if lines[0].startswith("```") else 0
        end = len(lines) - 1 if lines[-1].strip() == "```" else len(lines)
        text = "\n".join(lines[start:end])
    
    try:
        result = json.loads(text)
        return result
    except json.JSONDecodeError:
        # Try to find JSON block
        import re
        match = re.search(r'\{[\s\S]*\}', text)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        
        return {
            "grounded_claims": [],
            "summary": {"total_claims": 0, "grounded_count": 0, "grounding_rate": 0.0},
            "parse_error": True,
            "raw_output": raw
        }


# ──────────────────── Main Grounding Function ────────────────────
def ground_dynamic_claims(
    claims: List[str],
    history: str,
    backend: str = "venus",
    model: str = "gpt-4.1"
) -> Dict:
    """
    Ground dynamic claims against interaction history.
    
    Args:
        claims: List of dynamic preference claims
        history: Formatted interaction history
        backend: "venus" or "xdata"
        model: model name
    
    Returns:
        Dict containing grounded claims and validation results
    """
    if not claims:
        return {
            "grounded_claims": [],
            "summary": {"total_claims": 0, "grounded_count": 0, "grounding_rate": 0.0}
        }
    
    prompt = build_grounding_prompt(claims, history)
    
    if backend == "xdata":
        raw_output = llm_call_xdata(prompt, model=model)
    else:
        raw_output = venus_call_llm(prompt)
    
    if not raw_output:
        return {
            "grounded_claims": [],
            "summary": {"total_claims": len(claims), "grounded_count": 0, "grounding_rate": 0.0},
            "error": "Empty LLM response"
        }
    
    result = parse_grounding_output(raw_output)
    result["raw_output"] = raw_output
    return result


# ──────────────────── Batch Processing ────────────────────
def process_extracted_claims(
    extracted_claims_path: str,
    history_path: str,
    output_path: str,
    backend: str = "venus",
    model: str = "gpt-4.1",
    max_users: Optional[int] = None
):
    """
    Process extracted claims and ground them against history.
    
    Args:
        extracted_claims_path: Output from step 1 (dynamic preference extractor)
        history_path: Path to interaction history JSONL
        output_path: Path to save grounding results
        backend: "venus" or "xdata"
        model: model name
        max_users: Maximum number of users to process
    """
    print(f"Loading extracted claims from: {extracted_claims_path}")
    with open(extracted_claims_path, 'r', encoding='utf-8') as f:
        extracted_data = json.load(f)
    
    print(f"Loading interaction histories from: {history_path}")
    history_data = load_interaction_histories(history_path)
    
    if max_users:
        extracted_data = extracted_data[:max_users]
        print(f"Processing {max_users} users")
    
    results = []
    
    for idx, user_record in enumerate(extracted_data, 1):
        user_id = user_record['user_id']
        print(f"\n[{idx}/{len(extracted_data)}] Processing user: {user_id}")
        
        if user_id not in history_data:
            print(f"  [warn] No history found for user {user_id}, skipping")
            continue
        
        history_str = format_interaction_history(history_data[user_id])
        
        # Ground original profile claims
        ori_claims = user_record['original'].get('dynamic_claims', [])
        print(f"  Grounding {len(ori_claims)} original claims...")
        ori_grounding = ground_dynamic_claims(ori_claims, history_str, backend, model)
        
        # Ground counterfactual profile claims (against REVERSED history)
        cf_claims = user_record['counterfactual'].get('dynamic_claims', [])
        print(f"  Grounding {len(cf_claims)} counterfactual claims...")
        
        # For counterfactual, we need to reverse the history for validation
        cf_history_record = history_data[user_id].copy()
        # Reverse all lists
        for key in ['historyList', 'reviewList', 'categoryList', 'ratingList']:
            if key in cf_history_record and isinstance(cf_history_record[key], list):
                cf_history_record[key] = list(reversed(cf_history_record[key]))
        cf_history_str = format_interaction_history(cf_history_record)
        
        cf_grounding = ground_dynamic_claims(cf_claims, cf_history_str, backend, model)
        
        # Extract grounded claims in order
        ori_grounded = [
            c['claim'] for c in ori_grounding.get('grounded_claims', [])
            if c.get('is_grounded', False)
        ]
        cf_grounded = [
            c['claim'] for c in cf_grounding.get('grounded_claims', [])
            if c.get('is_grounded', False)
        ]
        
        result = {
            "user_id": user_id,
            "original": {
                "dynamic_claims": ori_claims,
                "grounding_result": ori_grounding.get('grounded_claims', []),
                "grounded_sequence": ori_grounded,
                "grounding_rate": ori_grounding.get('summary', {}).get('grounding_rate', 0.0),
                "raw_output": ori_grounding.get('raw_output', '')
            },
            "counterfactual": {
                "dynamic_claims": cf_claims,
                "grounding_result": cf_grounding.get('grounded_claims', []),
                "grounded_sequence": cf_grounded,
                "grounding_rate": cf_grounding.get('summary', {}).get('grounding_rate', 0.0),
                "raw_output": cf_grounding.get('raw_output', '')
            }
        }
        
        results.append(result)
        
        print(f"    Original: {len(ori_grounded)}/{len(ori_claims)} grounded")
        print(f"    Counterfactual: {len(cf_grounded)}/{len(cf_claims)} grounded")
        
        # Periodic save
        if idx % 10 == 0:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"  Saved {len(results)} results")
    
    # Final save
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    # Calculate overall statistics
    ori_rates = [r['original']['grounding_rate'] for r in results]
    cf_rates = [r['counterfactual']['grounding_rate'] for r in results]
    
    print(f"\n{'='*60}")
    print(f"Grounding Summary ({len(results)} users)")
    print(f"{'='*60}")
    print(f"Original profiles - Avg grounding rate: {sum(ori_rates)/len(ori_rates):.3f}")
    print(f"Counterfactual profiles - Avg grounding rate: {sum(cf_rates)/len(cf_rates):.3f}")
    print(f"\n✓ Grounding complete. Results saved to: {output_path}")
    
    return results


# ──────────────────── CLI ────────────────────
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Ground dynamic claims against interaction history")
    parser.add_argument("--extracted_claims", type=str, required=True,
                        help="Path to extracted claims JSON (output from step 1)")
    parser.add_argument("--history", type=str, required=True,
                        help="Path to interaction history JSONL")
    parser.add_argument("--output", type=str, required=True,
                        help="Path to save grounding results")
    parser.add_argument("--backend", type=str, default="venus", choices=["venus", "xdata"],
                        help="LLM backend")
    parser.add_argument("--model", type=str, default="gpt-4.1",
                        help="Model name (for xdata backend)")
    parser.add_argument("--max_users", type=int, default=None,
                        help="Maximum number of users to process")
    
    args = parser.parse_args()
    
    process_extracted_claims(
        extracted_claims_path=args.extracted_claims,
        history_path=args.history,
        output_path=args.output,
        backend=args.backend,
        model=args.model,
        max_users=args.max_users
    )


# Example usage:
# python 2_temporal_fact_grounder.py \
#   --extracted_claims extracted_claims.json \
#   --history ../datasets/Amazon/MoviesAndTV/train_with_labels_len70.jsonl \
#   --output grounded_claims.json \
#   --backend venus \
#   --max_users 100
