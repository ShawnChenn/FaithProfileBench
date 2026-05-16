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


# ──────────────────── Extraction Prompt ────────────────────
def build_extraction_prompt(profile: str) -> str:
    """Build prompt for extracting dynamic preference claims."""
    return f"""You are an expert at analyzing user profiles to identify **temporal dynamics** and **preference evolution**.

## Task
Given the NL user profile below, extract ALL **dynamic preference claims** that describe temporal changes, evolution, or chronological progression in user interests.

## What to Extract
**Include:**
- Claims describing preference shifts (e.g., "initially liked X, then moved to Y")
- Temporal progression statements (e.g., "started with A, gradually explored B")
- Evolution patterns (e.g., "early interest in X evolved into Y")
- Sequential behavior descriptions (e.g., "first watched A-type movies, later switched to B-type")
- Any statement containing temporal markers (e.g., "initially", "later", "over time", "recently", "early", "eventually")

**Exclude:**
- Static preference statements without temporal indicators (e.g., "likes action movies")
- General summaries without temporal order (e.g., "enjoys diverse genres")
- Demographic or personality traits (e.g., "is an adventurous person")

## Output Format (strict JSON)
Return ONLY a JSON object with an ordered list of dynamic claims. Each claim should be extracted as-is from the profile, preserving the original wording. The order should reflect the chronological sequence described in the profile (earliest → latest).

```json
{{
  "dynamic_claims": [
    "claim describing earliest preference or behavior",
    "claim describing subsequent change",
    "claim describing later evolution",
    ...
  ],
  "has_temporal_dynamics": true/false
}}
```

If the profile contains NO temporal dynamics, return:
```json
{{
  "dynamic_claims": [],
  "has_temporal_dynamics": false
}}
```

---

## USER PROFILE:
{profile}
"""


# ──────────────────── Parse Extraction Output ────────────────────
def parse_extraction_output(raw: str) -> Dict:
    """Parse LLM output to extract dynamic claims."""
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
        
        # Fallback
        return {
            "dynamic_claims": [],
            "has_temporal_dynamics": False,
            "parse_error": True,
            "raw_output": raw
        }


# ──────────────────── Main Extraction Function ────────────────────
def extract_dynamic_preferences(
    profile: str,
    backend: str = "venus",
    model: str = "gpt-4.1"
) -> Dict:
    """
    Extract dynamic preference claims from a user profile.
    
    Args:
        profile: NL user profile text
        backend: "venus" or "xdata"
        model: model name (for xdata)
    
    Returns:
        Dict containing:
            - dynamic_claims: List[str] - ordered temporal claims
            - has_temporal_dynamics: bool
    """
    prompt = build_extraction_prompt(profile)
    
    if backend == "xdata":
        raw_output = llm_call_xdata(prompt, model=model)
    else:
        raw_output = venus_call_llm(prompt)
    
    if not raw_output:
        return {
            "dynamic_claims": [],
            "has_temporal_dynamics": False,
            "error": "Empty LLM response"
        }
    
    result = parse_extraction_output(raw_output)
    result["raw_output"] = raw_output
    return result


# ──────────────────── Batch Processing ────────────────────
def process_profile_pairs(
    original_profiles_path: str,
    counterfactual_profiles_path: str,
    output_path: str,
    backend: str = "venus",
    model: str = "gpt-4.1",
    max_users: Optional[int] = None
):
    """
    Process pairs of original and counterfactual profiles.
    
    Args:
        original_profiles_path: Path to original profiles JSON
        counterfactual_profiles_path: Path to counterfactual profiles JSON
        output_path: Path to save extracted claims
        backend: "venus" or "xdata"
        model: model name
        max_users: Maximum number of users to process
    """
    print(f"Loading profiles...")
    with open(original_profiles_path, 'r', encoding='utf-8') as f:
        ori_profiles = json.load(f)
    
    with open(counterfactual_profiles_path, 'r', encoding='utf-8') as f:
        cf_profiles = json.load(f)
    
    # Build lookup by user_id
    ori_dict = {p['user_id']: p for p in ori_profiles if 'user_id' in p}
    cf_dict = {p['user_id']: p for p in cf_profiles if 'user_id' in p}
    
    common_users = set(ori_dict.keys()) & set(cf_dict.keys())
    print(f"Found {len(common_users)} common users")
    
    if max_users:
        common_users = list(common_users)[:max_users]
        print(f"Processing {max_users} users")
    
    results = []
    
    for idx, user_id in enumerate(sorted(common_users), 1):
        print(f"\n[{idx}/{len(common_users)}] Processing user: {user_id}")
        
        ori_profile = ori_dict[user_id].get('profile', '')
        cf_profile = cf_dict[user_id].get('profile', '')
        
        print(f"  Extracting from original profile...")
        ori_result = extract_dynamic_preferences(ori_profile, backend, model)
        
        print(f"  Extracting from counterfactual profile...")
        cf_result = extract_dynamic_preferences(cf_profile, backend, model)
        
        result = {
            "user_id": user_id,
            "original": {
                "profile": ori_profile,
                "dynamic_claims": ori_result.get("dynamic_claims", []),
                "has_temporal_dynamics": ori_result.get("has_temporal_dynamics", False),
                "raw_output": ori_result.get("raw_output", "")
            },
            "counterfactual": {
                "profile": cf_profile,
                "dynamic_claims": cf_result.get("dynamic_claims", []),
                "has_temporal_dynamics": cf_result.get("has_temporal_dynamics", False),
                "raw_output": cf_result.get("raw_output", "")
            }
        }
        
        results.append(result)
        
        print(f"    Original: {len(ori_result.get('dynamic_claims', []))} claims")
        print(f"    Counterfactual: {len(cf_result.get('dynamic_claims', []))} claims")
        
        # Periodic save
        if idx % 10 == 0:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"  Saved {len(results)} results")
    
    # Final save
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\n✓ Extraction complete. Results saved to: {output_path}")
    return results


# ──────────────────── CLI ────────────────────
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Extract dynamic preference claims from profiles")
    parser.add_argument("--original", type=str, required=True,
                        help="Path to original profiles JSON")
    parser.add_argument("--counterfactual", type=str, required=True,
                        help="Path to counterfactual profiles JSON")
    parser.add_argument("--output", type=str, required=True,
                        help="Path to save extracted claims")
    parser.add_argument("--backend", type=str, default="venus", choices=["venus", "xdata"],
                        help="LLM backend")
    parser.add_argument("--model", type=str, default="gpt-4.1",
                        help="Model name (for xdata backend)")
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
#   --backend venus \
#   --max_users 100
