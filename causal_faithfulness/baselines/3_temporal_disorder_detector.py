#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Temporal Disorder Detector
Computes temporal sensitivity score by comparing counterfactual sequence with reversed original.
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


# ──────────────────── Semantic Alignment ────────────────────
def build_alignment_prompt(cf_sequence: List[str], target_sequence: List[str]) -> str:
    """Build prompt for semantic alignment."""
    cf_text = "\n".join([f"{i+1}. {claim}" for i, claim in enumerate(cf_sequence)])
    target_text = "\n".join([f"{i+1}. {claim}" for i, claim in enumerate(target_sequence)])
    
    return f"""You are an expert at semantic entailment and sequence alignment.

## Task
Given two sequences of preference claims:
- **Sequence A (Counterfactual)**: Claims extracted from a counterfactual profile
- **Sequence B (Target)**: Expected claims (reversed from original)

Identify the **maximal subsequence** of claims in Sequence A that:
1. Chronologically and semantically **entail** the corresponding claims in Sequence B
2. Preserve the relative order (don't need to be consecutive, but order matters)
3. Are semantically equivalent even if phrased differently (robust to paraphrasing)

## Alignment Criteria
Two claims are **semantically aligned** if:
- They describe the same preference/behavior
- They convey the same temporal relationship (e.g., both describe "early interest in X")
- The core meaning is preserved despite wording differences

## Output Format (strict JSON)
```json
{{
  "aligned_pairs": [
    {{
      "cf_index": <index in counterfactual sequence (0-based)>,
      "target_index": <index in target sequence (0-based)>,
      "cf_claim": "claim from counterfactual",
      "target_claim": "claim from target",
      "semantic_similarity": <0.0-1.0>,
      "explanation": "why they align"
    }},
    ...
  ],
  "alignment_score": <number of aligned pairs>,
  "max_possible_score": <length of target sequence>,
  "sensitivity_score": <alignment_score / max_possible_score>
}}
```

If no alignment is possible, return alignment_score = 0.

---

## SEQUENCE A (Counterfactual - from reversed history profile):
{cf_text}

## SEQUENCE B (Target - reversed original grounded claims):
{target_text}
"""


def parse_alignment_output(raw: str) -> Dict:
    """Parse LLM output for alignment results."""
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
            "aligned_pairs": [],
            "alignment_score": 0,
            "max_possible_score": 0,
            "sensitivity_score": 0.0,
            "parse_error": True,
            "raw_output": raw
        }


def semantic_align(
    cf_sequence: List[str],
    target_sequence: List[str],
    backend: str = "venus",
    model: str = "gpt-4.1"
) -> Dict:
    """
    Perform semantic alignment between counterfactual and target sequences.
    
    Args:
        cf_sequence: Grounded claims from counterfactual profile
        target_sequence: Reversed grounded claims from original profile
        backend: "venus" or "xdata"
        model: model name
    
    Returns:
        Dict containing alignment results and sensitivity score
    """
    if not cf_sequence or not target_sequence:
        return {
            "aligned_pairs": [],
            "alignment_score": 0,
            "max_possible_score": len(target_sequence),
            "sensitivity_score": 0.0
        }
    
    prompt = build_alignment_prompt(cf_sequence, target_sequence)
    
    if backend == "xdata":
        raw_output = llm_call_xdata(prompt, model=model)
    else:
        raw_output = venus_call_llm(prompt)
    
    if not raw_output:
        return {
            "aligned_pairs": [],
            "alignment_score": 0,
            "max_possible_score": len(target_sequence),
            "sensitivity_score": 0.0,
            "error": "Empty LLM response"
        }
    
    result = parse_alignment_output(raw_output)
    result["raw_output"] = raw_output
    
    # Ensure max_possible_score is set correctly
    if "max_possible_score" not in result or result["max_possible_score"] == 0:
        result["max_possible_score"] = len(target_sequence)
    
    # Recalculate sensitivity score
    if result["max_possible_score"] > 0:
        result["sensitivity_score"] = result["alignment_score"] / result["max_possible_score"]
    else:
        result["sensitivity_score"] = 0.0
    
    return result


# ──────────────────── Score Calculation ────────────────────
def calculate_ctf_scores(
    ori_grounding_rate: float,
    cf_grounding_rate: float,
    sensitivity_score: float
) -> Dict[str, float]:
    """
    Calculate final CTF (Causal Temporal Faithfulness) scores.
    
    Args:
        ori_grounding_rate: |V^ori| / |T^ori|
        cf_grounding_rate: |V^cf| / |T^cf|
        sensitivity_score: |Align(V^cf, Rev(V^ori))| / |V^ori|
    
    Returns:
        Dict with S_valid, S_sens, and S_CTF scores
    """
    # S_valid: average of original and counterfactual grounding rates
    s_valid = (ori_grounding_rate + cf_grounding_rate) / 2.0
    
    # S_sens: sensitivity score
    s_sens = sensitivity_score
    
    # S_CTF: harmonic mean (F1-like)
    if s_valid + s_sens > 0:
        s_ctf = (2 * s_valid * s_sens) / (s_valid + s_sens)
    else:
        s_ctf = 0.0
    
    return {
        "S_valid": round(s_valid, 4),
        "S_sens": round(s_sens, 4),
        "S_CTF": round(s_ctf, 4)
    }


# ──────────────────── Batch Processing ────────────────────
def process_grounded_claims(
    grounded_claims_path: str,
    output_path: str,
    backend: str = "venus",
    model: str = "gpt-4.1",
    max_users: Optional[int] = None
):
    """
    Process grounded claims to detect temporal disorder and calculate CTF scores.
    
    Args:
        grounded_claims_path: Output from step 2 (temporal fact grounder)
        output_path: Path to save final results with CTF scores
        backend: "venus" or "xdata"
        model: model name
        max_users: Maximum number of users to process
    """
    print(f"Loading grounded claims from: {grounded_claims_path}")
    with open(grounded_claims_path, 'r', encoding='utf-8') as f:
        grounded_data = json.load(f)
    
    if max_users:
        grounded_data = grounded_data[:max_users]
        print(f"Processing {max_users} users")
    
    results = []
    
    for idx, user_record in enumerate(grounded_data, 1):
        user_id = user_record['user_id']
        print(f"\n[{idx}/{len(grounded_data)}] Processing user: {user_id}")
        
        # Get grounded sequences
        ori_grounded = user_record['original']['grounded_sequence']
        cf_grounded = user_record['counterfactual']['grounded_sequence']
        
        # Get grounding rates
        ori_rate = user_record['original']['grounding_rate']
        cf_rate = user_record['counterfactual']['grounding_rate']
        
        # Reverse original sequence to get target
        target_sequence = list(reversed(ori_grounded))
        
        print(f"  Original grounded: {len(ori_grounded)}, CF grounded: {len(cf_grounded)}")
        print(f"  Computing semantic alignment...")
        
        # Compute semantic alignment
        alignment_result = semantic_align(cf_grounded, target_sequence, backend, model)
        
        alignment_score = alignment_result.get('alignment_score', 0)
        sensitivity_score = alignment_result.get('sensitivity_score', 0.0)
        
        print(f"  Alignment: {alignment_score}/{len(target_sequence)}, Sensitivity: {sensitivity_score:.3f}")
        
        # Calculate CTF scores
        ctf_scores = calculate_ctf_scores(ori_rate, cf_rate, sensitivity_score)
        
        print(f"  S_valid={ctf_scores['S_valid']:.3f}, S_sens={ctf_scores['S_sens']:.3f}, S_CTF={ctf_scores['S_CTF']:.3f}")
        
        result = {
            "user_id": user_id,
            "original": {
                "grounded_sequence": ori_grounded,
                "grounding_rate": ori_rate,
                "num_grounded": len(ori_grounded),
                "num_total": user_record['original'].get('dynamic_claims', [])
            },
            "counterfactual": {
                "grounded_sequence": cf_grounded,
                "grounding_rate": cf_rate,
                "num_grounded": len(cf_grounded),
                "num_total": user_record['counterfactual'].get('dynamic_claims', [])
            },
            "alignment": {
                "target_sequence": target_sequence,
                "aligned_pairs": alignment_result.get('aligned_pairs', []),
                "alignment_score": alignment_score,
                "max_possible_score": len(target_sequence),
                "sensitivity_score": sensitivity_score,
                "raw_output": alignment_result.get('raw_output', '')
            },
            "ctf_scores": ctf_scores
        }
        
        results.append(result)
        
        # Periodic save
        if idx % 10 == 0:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"  Saved {len(results)} results")
    
    # Final save
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    # Calculate overall statistics
    s_valid_scores = [r['ctf_scores']['S_valid'] for r in results]
    s_sens_scores = [r['ctf_scores']['S_sens'] for r in results]
    s_ctf_scores = [r['ctf_scores']['S_CTF'] for r in results]
    
    print(f"\n{'='*60}")
    print(f"Temporal Faithfulness Evaluation Summary ({len(results)} users)")
    print(f"{'='*60}")
    print(f"Average S_valid (Validity Score):     {sum(s_valid_scores)/len(s_valid_scores):.4f}")
    print(f"Average S_sens (Sensitivity Score):   {sum(s_sens_scores)/len(s_sens_scores):.4f}")
    print(f"Average S_CTF (Overall CTF Score):    {sum(s_ctf_scores)/len(s_ctf_scores):.4f}")
    print(f"\n✓ Evaluation complete. Results saved to: {output_path}")
    
    return results


# ──────────────────── CLI ────────────────────
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Detect temporal disorder and compute CTF scores")
    parser.add_argument("--grounded_claims", type=str, required=True,
                        help="Path to grounded claims JSON (output from step 2)")
    parser.add_argument("--output", type=str, required=True,
                        help="Path to save final CTF evaluation results")
    parser.add_argument("--backend", type=str, default="venus", choices=["venus", "xdata"],
                        help="LLM backend")
    parser.add_argument("--model", type=str, default="gpt-4.1",
                        help="Model name (for xdata backend)")
    parser.add_argument("--max_users", type=int, default=None,
                        help="Maximum number of users to process")
    
    args = parser.parse_args()
    
    process_grounded_claims(
        grounded_claims_path=args.grounded_claims,
        output_path=args.output,
        backend=args.backend,
        model=args.model,
        max_users=args.max_users
    )


# Example usage:
# python 3_temporal_disorder_detector.py \
#   --grounded_claims grounded_claims.json \
#   --output ctf_scores.json \
#   --backend venus \
#   --max_users 100
