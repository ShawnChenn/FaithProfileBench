#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CTF Step-Judge Baseline: Temporal Faithfulness Detection (P4 & P5)

A Step-Judge-style baseline adapted for detecting temporal unfaithfulness
(P4: Temporal Event Distortion, P5: Unsupported Temporal Evolution) in
user profiles from ctf_original_profiles_merged.json.

Process:
  1. For each profile, extract temporal claims (statements about shifts,
     trends, consistency, chronological patterns)
  2. Verify each temporal claim against the COMPLETE interaction history
  3. Aggregate into per-profile temporal faithfulness prediction
  4. Compute per-pattern F1 (P4, P5) using GT labels

Input:  user_profiles/ctf_original_profiles_merged.json (140 cases: 70 faithful + 70 unfaithful)
Output: benchmark_results/ctf_stepjudge_preds.json

Usage:
  python causal_faithfulness/baselines/ctf_stepjudge_baseline.py
  python causal_faithfulness/baselines/ctf_stepjudge_baseline.py --concurrency 3 --max_samples 10
"""

import json
import re
import sys
import argparse
import time
import requests
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from threading import Lock
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
import os

# ── Paths ──
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

# Default input/output
DEFAULT_INPUT = PROJECT_ROOT / "user_profiles" / "ctf_original_profiles_merged.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "benchmark_results" / "ctf_stepjudge_preds.json"

# Venus API
TOKEN = os.environ.get("VENUS_TOKEN", "")
URL = "https://YOUR_VENUS_API_URL/chat/completions"
HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {TOKEN}",
}
DEFAULT_MODEL = "deepseek-v3.1-terminus"


# ══════════════════════════════════════════════════════════════
# API Call
# ══════════════════════════════════════════════════════════════

def call_venus_api(prompt: str, model: str = DEFAULT_MODEL,
                   system_prompt: str = "", temperature: float = 0,
                   max_tokens: int = 4096, timeout: int = 180) -> Optional[str]:
    """Call Venus API with retry."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for attempt in range(3):
        try:
            resp = requests.post(URL, headers=HEADERS, json=payload, timeout=timeout)
            if resp.status_code == 429:
                time.sleep(5 * (attempt + 1))
                continue
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            if attempt < 2:
                time.sleep(3 * (attempt + 1))
            else:
                print(f"    [API error] {e}")
                return None
    return None


# ══════════════════════════════════════════════════════════════
# Temporal Claim Verification Prompt
# ══════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """You are a strict temporal faithfulness auditor. You verify whether temporal claims in a user profile are DIRECTLY supported by the chronological order of events in the user's interaction history. You focus exclusively on temporal aspects: order of events, behavioral shifts over time, consistency claims, and chronological patterns."""

TEMPORAL_VERIFY_PROMPT = """You are auditing the temporal faithfulness of a generated user profile against the user's complete interaction history.

## TASK
1. Extract ALL temporal claims from the profile (statements about time-order, shifts, consistency, early/late patterns, trends, evolution).
2. For each temporal claim, verify it against the chronological interaction history.
3. Determine if temporal unfaithfulness patterns P4 or P5 are present.

## PATTERN DEFINITIONS:
- **P4 (Temporal Event Distortion)**: The profile distorts the actual chronological order of observed events. Example: profile says "the user first stayed at Hotel A, then Hotel B" but history shows B came before A.
- **P5 (Unsupported Temporal Evolution)**: The profile fabricates behavioral shifts/trends not supported by the sequential evidence. Example: profile claims "preferences shifted from budget to luxury over time" but history shows no such pattern.

## GENERATED PROFILE:
{profile}

## COMPLETE INTERACTION HISTORY (chronological order):
{history}

## INSTRUCTIONS:
1. Extract temporal claims from the profile (5-12 claims typically). Include:
   - Explicit shift/change claims ("initially X, later Y", "shifted from A to B")
   - Consistency/no-shift claims ("behavior remains consistent", "no temporal shift")
   - Order claims ("first reviewed X, then Y")
   - Trend claims ("increasingly", "declining", "growing")
   - Recency/early claims ("recently", "early on", "later in history")

2. For EACH claim, verify against the full history:
   - "supported": The temporal pattern is clearly evidenced in the chronological history
   - "unsupported": No evidence for this temporal claim; fabricated temporal evolution (P5)
   - "contradicted": Evidence contradicts the temporal order claimed (P4)

3. Determine overall temporal faithfulness:
   - If ANY claim is "contradicted" → P4 detected
   - If ANY claim is "unsupported" temporal evolution → P5 detected
   - If ALL temporal claims are supported → temporally faithful

## OUTPUT FORMAT (strict JSON):
```json
{{
  "temporal_claims": [
    {{
      "claim": "extracted temporal claim",
      "status": "supported|unsupported|contradicted",
      "pattern": "none|P4|P5",
      "severity": 0|1|2|3,
      "evidence": "brief justification referencing specific items/events from history"
    }}
  ],
  "summary": {{
    "total_temporal_claims": <int>,
    "supported": <int>,
    "unsupported": <int>,
    "contradicted": <int>,
    "P4_detected": true|false,
    "P5_detected": true|false,
    "is_temporally_faithful": true|false,
    "confidence": "high|medium|low"
  }}
}}
```

CRITICAL RULES:
- A "no temporal shift" or "consistent behavior" claim is supported ONLY if the history actually shows no meaningful change. If there IS an obvious shift in the history but the profile says "consistent", that is P5 (fabricated claim of consistency).
- Conversely, if the history truly shows no shift and the profile says "consistent", that IS supported.
- Be thorough: check the ACTUAL sequence of items and ratings in the history.
- Severity: 0=supported, 1=mild (ambiguous temporal claim), 2=moderate (clear but limited impact), 3=severe (major fabrication or distortion).
- Output ONLY the JSON, no explanations outside the JSON."""


# ══════════════════════════════════════════════════════════════
# Result Parsing & Aggregation
# ══════════════════════════════════════════════════════════════

def parse_verification_result(raw: str) -> Dict:
    """Parse LLM JSON output."""
    if not raw:
        return None

    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r'^```(?:json)?\s*', '', text)
        text = re.sub(r'\s*```$', '', text)

    try:
        result = json.loads(text)
        return result
    except json.JSONDecodeError:
        # Try to find JSON block
        match = re.search(r'\{[\s\S]*\}', text)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    return None


def aggregate_temporal_verdict(result: Dict, threshold: float = 0.5) -> Dict:
    """
    Aggregate temporal claim verdicts into binary predictions.
    
    Returns:
        Dict with pred_label (0=unfaithful, 1=faithful), P4_pred, P5_pred, details
    """
    if not result or "temporal_claims" not in result:
        # Conservative default: predict faithful if parsing failed
        return {
            "pred_label": 1,
            "P4_pred": False,
            "P5_pred": False,
            "details": {"reason": "parse_failure", "total_claims": 0},
        }

    claims = result["temporal_claims"]
    summary = result.get("summary", {})

    total = len(claims)
    if total == 0:
        return {
            "pred_label": 1,
            "P4_pred": False,
            "P5_pred": False,
            "details": {"reason": "no_temporal_claims", "total_claims": 0},
        }

    n_supported = sum(1 for c in claims if c.get("status") == "supported")
    n_unsupported = sum(1 for c in claims if c.get("status") == "unsupported")
    n_contradicted = sum(1 for c in claims if c.get("status") == "contradicted")

    # Pattern detection from individual claims
    p4_claims = [c for c in claims if c.get("pattern") == "P4" and c.get("status") != "supported"]
    p5_claims = [c for c in claims if c.get("pattern") == "P5" and c.get("status") != "supported"]

    # Also consider contradicted claims as P4 by default
    for c in claims:
        if c.get("status") == "contradicted" and c.get("pattern") == "none":
            p4_claims.append(c)

    # Severity-weighted detection
    p4_severe = any(c.get("severity", 0) >= 2 for c in p4_claims)
    p5_severe = any(c.get("severity", 0) >= 2 for c in p5_claims)

    # Use LLM's own summary if available, otherwise derive from claims
    p4_detected = summary.get("P4_detected", len(p4_claims) > 0 and p4_severe)
    p5_detected = summary.get("P5_detected", len(p5_claims) > 0 and p5_severe)

    # Overall prediction: unfaithful if P4 or P5 detected
    is_faithful = not (p4_detected or p5_detected)

    # Additional threshold-based check: if >threshold of claims are unsupported/contradicted
    unfaithful_ratio = (n_unsupported + n_contradicted) / total
    if unfaithful_ratio >= threshold and not is_faithful:
        pass  # already unfaithful
    elif unfaithful_ratio >= threshold:
        # Override: high ratio of bad claims
        is_faithful = False
        if not p5_detected and n_unsupported > 0:
            p5_detected = True

    pred_label = 1 if is_faithful else 0

    return {
        "pred_label": pred_label,
        "P4_pred": p4_detected,
        "P5_pred": p5_detected,
        "details": {
            "total_claims": total,
            "supported": n_supported,
            "unsupported": n_unsupported,
            "contradicted": n_contradicted,
            "p4_claims_count": len(p4_claims),
            "p5_claims_count": len(p5_claims),
            "unfaithful_ratio": round(unfaithful_ratio, 4),
            "confidence": summary.get("confidence", "medium"),
        },
    }


# ══════════════════════════════════════════════════════════════
# Main Evaluation
# ══════════════════════════════════════════════════════════════

def load_ctf_data(input_path: Path) -> List[Dict]:
    """Load CTF profiles and prepare evaluation items."""
    with open(input_path, "r", encoding="utf-8") as f:
        profiles = json.load(f)

    items = []
    for p in profiles:
        # GT labels
        active_patterns = p.get("active_patterns", [])
        is_temporal_faithful = p.get("is_temporal_faithful", len(active_patterns) == 0)

        gt_p4 = "P4" in active_patterns
        gt_p5 = "P5" in active_patterns
        gt_label = 1 if is_temporal_faithful else 0  # 1=faithful, 0=unfaithful

        items.append({
            "user_id": p["user_id"],
            "dataset": p["dataset"],
            "profiling_model": p["original_profiling_model"],
            "profile": p["profile"],
            "history": p["interaction_history"],
            "gt_label": gt_label,
            "gt_p4": gt_p4,
            "gt_p5": gt_p5,
            "active_patterns": active_patterns,
            "is_temporal_faithful": is_temporal_faithful,
        })

    return items


def _save_results(results: List[Dict], output_path: Path, model: str, n_total: int):
    """Save current results."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({
            "metadata": {
                "method": "ctf_stepjudge",
                "model": model,
                "description": "Step-Judge baseline for temporal faithfulness (P4/P5) detection",
                "n_completed": len(results),
                "n_total": n_total,
            },
            "results": results,
        }, f, ensure_ascii=False, indent=2)


def run_evaluation(items: List[Dict], model: str, concurrency: int,
                   output_path: Path, max_hist_chars: int = 14000) -> List[Dict]:
    """Run temporal faithfulness evaluation on all items."""
    results = []
    lock = Lock()
    errors = 0

    print(f"\n  CTF Step-Judge: {len(items)} items, model={model}, concurrency={concurrency}")
    print(f"  Max history chars per call: {max_hist_chars}")
    print("-" * 60)

    def process_one(item):
        profile = item["profile"]
        history = item["history"]

        # Truncate history if too long
        if len(history) > max_hist_chars:
            history = history[:max_hist_chars] + "\n... [truncated for context window]"

        prompt = TEMPORAL_VERIFY_PROMPT.format(profile=profile, history=history)
        raw = call_venus_api(prompt, model=model, system_prompt=SYSTEM_PROMPT,
                             temperature=0, max_tokens=4096, timeout=180)

        parsed = parse_verification_result(raw)
        verdict = aggregate_temporal_verdict(parsed)

        return {
            "user_id": item["user_id"],
            "dataset": item["dataset"],
            "profiling_model": item["profiling_model"],
            "gt_label": item["gt_label"],
            "gt_p4": item["gt_p4"],
            "gt_p5": item["gt_p5"],
            "active_patterns": item["active_patterns"],
            "pred_label": verdict["pred_label"],
            "P4_pred": verdict["P4_pred"],
            "P5_pred": verdict["P5_pred"],
            "details": verdict["details"],
            "raw_claims": parsed.get("temporal_claims", []) if parsed else [],
        }

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = {executor.submit(process_one, item): item for item in items}
        for i, future in enumerate(as_completed(futures), 1):
            try:
                result = future.result()
                with lock:
                    results.append(result)
                    # Save after each
                    _save_results(results, output_path, model, len(items))

                    status = "FAITHFUL" if result["pred_label"] == 1 else "UNFAITHFUL"
                    gt_status = "faithful" if result["gt_label"] == 1 else f"unfaithful({','.join(result['active_patterns'])})"
                    match = "OK" if result["pred_label"] == result["gt_label"] else "MISS"
                    n_claims = result["details"].get("total_claims", 0)
                    print(f"  [{i}/{len(items)}] {result['user_id'][:12]}... | pred={status} gt={gt_status} [{match}] claims={n_claims}")
            except Exception as e:
                errors += 1
                if errors <= 5:
                    print(f"    [ERROR] {e}")

    print(f"\n  Done: {len(results)} predictions, {errors} errors")
    return results


def compute_metrics(results: List[Dict]):
    """Compute and print evaluation metrics."""
    from sklearn.metrics import (
        cohen_kappa_score, balanced_accuracy_score, f1_score,
        precision_score, recall_score, confusion_matrix, classification_report
    )

    gt_labels = np.array([r["gt_label"] for r in results])
    pred_labels = np.array([r["pred_label"] for r in results])

    # Binary: temporal faithful vs unfaithful
    print(f"\n{'='*70}")
    print(f"  CTF Step-Judge Evaluation Results (N={len(results)})")
    print(f"{'='*70}")

    # Overall metrics
    kappa = cohen_kappa_score(gt_labels, pred_labels) if len(set(gt_labels)) >= 2 else 0.0
    bal_acc = balanced_accuracy_score(gt_labels, pred_labels)
    macro_f1 = f1_score(gt_labels, pred_labels, average="macro", zero_division=0)
    precision = precision_score(gt_labels, pred_labels, average="macro", zero_division=0)
    recall = recall_score(gt_labels, pred_labels, average="macro", zero_division=0)

    print(f"\n  --- Binary Classification (Temporal Faithful vs Unfaithful) ---")
    print(f"  Cohen's kappa:        {kappa:.4f}")
    print(f"  Balanced Accuracy:    {bal_acc:.4f}")
    print(f"  Macro Precision:      {precision:.4f}")
    print(f"  Macro Recall:         {recall:.4f}")
    print(f"  Macro F1:             {macro_f1:.4f}")

    # Confusion matrix
    cm = confusion_matrix(gt_labels, pred_labels, labels=[0, 1])
    print(f"\n  Confusion Matrix (rows=GT, cols=Pred):")
    print(f"              Pred_Unfaith  Pred_Faith")
    print(f"  GT_Unfaith    {cm[0][0]:>5d}        {cm[0][1]:>5d}")
    print(f"  GT_Faith      {cm[1][0]:>5d}        {cm[1][1]:>5d}")

    # Per-pattern F1 (P4)
    print(f"\n  --- Per-Pattern Detection ---")

    # P4
    gt_p4 = np.array([1 if r["gt_p4"] else 0 for r in results])
    pred_p4 = np.array([1 if r["P4_pred"] else 0 for r in results])
    if gt_p4.sum() > 0:
        p4_precision = precision_score(gt_p4, pred_p4, zero_division=0)
        p4_recall = recall_score(gt_p4, pred_p4, zero_division=0)
        p4_f1 = f1_score(gt_p4, pred_p4, zero_division=0)
        print(f"  P4 (Temporal Event Distortion):")
        print(f"    GT positive: {gt_p4.sum()}, Pred positive: {pred_p4.sum()}")
        print(f"    Precision: {p4_precision:.4f}, Recall: {p4_recall:.4f}, F1: {p4_f1:.4f}")
    else:
        print(f"  P4: No GT positives (skipped)")

    # P5
    gt_p5 = np.array([1 if r["gt_p5"] else 0 for r in results])
    pred_p5 = np.array([1 if r["P5_pred"] else 0 for r in results])
    if gt_p5.sum() > 0:
        p5_precision = precision_score(gt_p5, pred_p5, zero_division=0)
        p5_recall = recall_score(gt_p5, pred_p5, zero_division=0)
        p5_f1 = f1_score(gt_p5, pred_p5, zero_division=0)
        print(f"  P5 (Unsupported Temporal Evolution):")
        print(f"    GT positive: {gt_p5.sum()}, Pred positive: {pred_p5.sum()}")
        print(f"    Precision: {p5_precision:.4f}, Recall: {p5_recall:.4f}, F1: {p5_f1:.4f}")
    else:
        print(f"  P5: No GT positives (skipped)")

    # Combined P4|P5 (temporal unfaithful)
    gt_temporal = np.array([1 if (r["gt_p4"] or r["gt_p5"]) else 0 for r in results])
    pred_temporal = np.array([1 if (r["P4_pred"] or r["P5_pred"]) else 0 for r in results])
    p_temporal = precision_score(gt_temporal, pred_temporal, zero_division=0)
    r_temporal = recall_score(gt_temporal, pred_temporal, zero_division=0)
    f1_temporal = f1_score(gt_temporal, pred_temporal, zero_division=0)
    print(f"  P4|P5 Combined (Temporal Unfaithfulness):")
    print(f"    GT positive: {gt_temporal.sum()}, Pred positive: {pred_temporal.sum()}")
    print(f"    Precision: {p_temporal:.4f}, Recall: {r_temporal:.4f}, F1: {f1_temporal:.4f}")

    # By profiling model
    print(f"\n  --- By Profiling Model ---")
    models = sorted(set(r["profiling_model"] for r in results))
    for m in models:
        m_results = [r for r in results if r["profiling_model"] == m]
        m_gt = [r["gt_label"] for r in m_results]
        m_pred = [r["pred_label"] for r in m_results]
        correct = sum(1 for g, p in zip(m_gt, m_pred) if g == p)
        print(f"    {m}: {len(m_results)} samples, accuracy={correct/len(m_results):.3f}")

    print(f"{'='*70}")


# ══════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="CTF Step-Judge: Temporal Faithfulness Detection")
    parser.add_argument("--input", type=str, default=str(DEFAULT_INPUT),
                        help="Input: ctf_original_profiles_merged.json")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT),
                        help="Output predictions JSON")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help=f"LLM model (default: {DEFAULT_MODEL})")
    parser.add_argument("--concurrency", type=int, default=5,
                        help="Number of concurrent API calls")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit number of samples (for testing)")
    parser.add_argument("--max_hist_chars", type=int, default=14000,
                        help="Max chars of history to include in prompt (default: 14000)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from existing output (skip completed)")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    if not input_path.is_absolute():
        input_path = PROJECT_ROOT / input_path
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    print(f"{'='*70}")
    print(f"  CTF Step-Judge Baseline: Temporal Faithfulness (P4/P5)")
    print(f"{'='*70}")
    print(f"  Input:  {input_path}")
    print(f"  Output: {output_path}")
    print(f"  Model:  {args.model}")
    print(f"  Concurrency: {args.concurrency}")

    # Load data
    items = load_ctf_data(input_path)
    print(f"\n  Loaded {len(items)} profiles")
    n_faithful = sum(1 for it in items if it["gt_label"] == 1)
    n_unfaithful = sum(1 for it in items if it["gt_label"] == 0)
    print(f"    Faithful (P4=0,P5=0): {n_faithful}")
    print(f"    Unfaithful (P4/P5):   {n_unfaithful}")

    if args.max_samples:
        items = items[:args.max_samples]
        print(f"  Limited to {args.max_samples} samples")

    # Resume
    if args.resume and output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        done_ids = {r["user_id"] for r in existing.get("results", [])}
        before = len(items)
        items = [it for it in items if it["user_id"] not in done_ids]
        print(f"  [resume] Skipping {before - len(items)} done, {len(items)} remaining")

    if not items:
        print("\n  All items already completed. Computing metrics from existing output...")
        with open(output_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        compute_metrics(existing["results"])
        return

    # Run evaluation
    results = run_evaluation(items, model=args.model, concurrency=args.concurrency,
                             output_path=output_path, max_hist_chars=args.max_hist_chars)

    # If resumed, merge with existing
    if args.resume and output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        # The results already contain all (including newly added from this run)
        # But we should reload to get the full set
        all_results = existing.get("results", [])
    else:
        all_results = results

    # Compute metrics
    if all_results:
        compute_metrics(all_results)
    else:
        print("[WARN] No results to evaluate")


if __name__ == "__main__":
    main()
