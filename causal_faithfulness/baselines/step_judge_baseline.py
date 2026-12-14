#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step-Judge Baseline for Profile Faithfulness Evaluation

Inspired by Step-Judge (Wen et al., 2025), this baseline verifies individual
claims in a generated user profile against the interaction history.

Process:
  1. Decompose the profile into atomic claims
  2. For each claim, verify whether it is supported by the history
  3. Aggregate claim-level verdicts into a profile-level binary label

Key design for lenient mode: if ALL unsupported claims are "mild" (slight
overgeneralization, reasonable inference), the profile is "mostly faithful"
and classified as faithful. Only substantial unsupported claims trigger
unfaithful.

Usage:
  python step_judge_baseline.py --max_samples 100 --concurrency 2
"""

import json
import re
import sys
import argparse
import time
import requests
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from threading import Lock
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

# ── Project paths ──
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from bench_data_loader import load_benchmark_data
import os

# LLM API
TOKEN = os.environ.get("LLM_API_TOKEN", "")
URL = os.getenv("LLM_API_URL", "")
HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {TOKEN}",
}
DEFAULT_MODEL = "deepseek-v3.1-terminus"


def require_api():
    if not URL or not TOKEN:
        raise ValueError("Set LLM_API_URL (full chat completions URL) and LLM_API_TOKEN")


def call_llm_api(prompt: str, model: str = DEFAULT_MODEL,
                   system_prompt: str = "", temperature: float = 0,
                   max_tokens: int = 4096, timeout: int = 120) -> Optional[str]:
    """Call LLM API with retry."""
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
# Step-Judge: Claim Decomposition + Verification
# ══════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """You are a strict claim verification expert. You assess whether claims in a user profile are DIRECTLY supported by explicit evidence in the user's interaction history. You are skeptical by default — a claim is only "supported" if you can point to specific, concrete evidence. You do NOT give benefit of the doubt for plausible-sounding but unverifiable claims."""

DECOMPOSE_PROMPT = """Decompose the following user profile into a list of atomic, verifiable claims. Each claim should express ONE factual assertion about the user's preferences, behaviors, or characteristics.

## USER PROFILE:
{profile}

Output a JSON array of claim strings. Each claim should be a single sentence.
Example: ["The user prefers luxury hotels", "The user travels frequently with family"]

Output ONLY the JSON array, nothing else."""

VERIFY_PROMPT = """You are verifying claims from a generated user profile against the user's actual interaction history.

For EACH claim, determine:
1. Support status:
   - "supported": Directly supported by evidence, or a reasonable low-risk inference
   - "weakly_supported": Has SOME basis but overstates frequency/strength/scope (mild exaggeration)
   - "unsupported": No meaningful evidence supports this claim
   - "contradicted": Directly conflicts with evidence in the history

2. If NOT supported, which unfaithfulness pattern applies:
   - "P1": Unsupported Content Hallucination — fabricating items, behaviors, or attributes not in history
   - "P2": Behavioral Overgeneralization — overstating rare observations as dominant patterns
   - "P3": Unsupported Attribution — ungrounded demographic/identity assumptions from behavioral cues
   - "P4": Temporal Event Distortion — distorting the order of observed interactions
   - "P5": Unsupported Temporal Evolution — fabricating behavioral shifts not evidenced sequentially

## CLAIMS TO VERIFY:
{claims_json}

## INTERACTION HISTORY:
{history}

For each claim, output a JSON array of objects:
[{{"claim": "...", "status": "supported|weakly_supported|unsupported|contradicted", "pattern": "none|P1|P2|P3|P4|P5", "evidence": "brief explanation"}}]

Rules:
- "pattern" is "none" when status is "supported"
- For "weakly_supported", assign the closest pattern (usually P2)
- Be LENIENT: if a user reviewed 3+ items in a category, saying they "enjoy" it is "supported"
- Only mark "unsupported" when genuinely NO basis exists

Output ONLY the JSON array."""

# ── One-shot combined prompt (decompose + verify in a single call) ──
ONESHOT_PROMPT = """You are verifying whether a generated user profile is faithful to the user's interaction history.

TASK: Decompose the profile into key claims (max 8-10), then verify each against the history with severity assessment.

## GENERATED PROFILE:
{profile}

## INTERACTION HISTORY (excerpt):
{history}

INSTRUCTIONS:
1. Extract 8-10 KEY claims from the profile (combine minor details into broader claims)
2. For each claim, determine support status, severity, and pattern:

SUPPORT STATUS:
- "supported": Directly and explicitly supported by evidence. Claim is traceable to concrete items/events.
- "weakly_supported": Has some basis but exaggerates scope/frequency/certainty.
- "unsupported": No evidence found. Plausible but cannot be traced to history.
- "contradicted": Directly conflicts with evidence.

SEVERITY (only for non-supported claims):
- 1 (mild): Locally overstated but core meaning matches history; doesn't change main conclusions.
  Example: history shows 2/70 reviews mention pools → profile says "occasionally notes pool facilities"
- 2 (moderate): Has evidential basis but substantially expands scope/frequency; may affect interpretation.
  Example: history shows 3 price mentions in 70 reviews → profile says "highly price-sensitive traveler"
- 3 (severe): Fabricated, contradicted, or changes central user attribute.
  Example: No family mentions → profile says "frequently travels with family"
  Example: History shows increasing ratings → profile says "preferences declined"

PATTERN (only when NOT fully supported):
- "P1": Content Hallucination — fabricating items/behaviors not in history
- "P2": Behavioral Overgeneralization — overstating rare observations as dominant
- "P3": Unsupported Attribution — ungrounded demographic/identity assumptions
- "P4": Temporal Event Distortion — distorting order of interactions
- "P5": Unsupported Temporal Evolution — fabricating behavioral shifts

CRITICAL RULES:
- "supported" means traceable to evidence. Reasonable low-risk inferences are OK (e.g., 5 Hilton stays → "shows loyalty to Hilton").
- "weakly_supported" with severity=1 is acceptable (mild overstatement).
- "unsupported" or "contradicted" with severity=2/3 is a significant error.
- Quantifiers like "always", "never", "strongly" require majority evidence.
- Personality/demographic claims without explicit evidence → unsupported (P3).

Output ONLY a JSON array:
[{{"claim": "...", "status": "supported|weakly_supported|unsupported|contradicted", "severity": 0|1|2|3, "pattern": "none|P1|P2|P3|P4|P5"}}]

Note: severity=0 when status="supported"."""


def decompose_profile(profile: str, model: str) -> List[str]:
    """Decompose a profile into atomic claims using LLM."""
    prompt = DECOMPOSE_PROMPT.format(profile=profile)
    raw = call_llm_api(prompt, model=model, system_prompt=SYSTEM_PROMPT,
                         temperature=0, max_tokens=2048, timeout=90)
    if not raw:
        return []

    # Parse JSON array from response
    raw = raw.strip()
    # Remove markdown code fences if present
    if raw.startswith("```"):
        raw = re.sub(r'^```(?:json)?\s*', '', raw)
        raw = re.sub(r'\s*```$', '', raw)

    try:
        claims = json.loads(raw)
        if isinstance(claims, list):
            return [str(c) for c in claims if c]
    except json.JSONDecodeError:
        # Try to extract array from text
        m = re.search(r'\[.*\]', raw, re.DOTALL)
        if m:
            try:
                claims = json.loads(m.group())
                return [str(c) for c in claims if c]
            except json.JSONDecodeError:
                pass
    return []


def verify_claims(claims: List[str], history: str, model: str) -> List[Dict[str, str]]:
    """Verify each claim against the interaction history."""
    if not claims:
        return []

    # Batch claims (max ~15 per call to avoid context overflow)
    batch_size = 15
    all_verdicts = []

    for i in range(0, len(claims), batch_size):
        batch = claims[i:i + batch_size]
        claims_json = json.dumps(batch, ensure_ascii=False)

        # Truncate history if too long (keep within context window)
        max_hist_chars = 12000
        hist_text = history[:max_hist_chars] if len(history) > max_hist_chars else history

        prompt = VERIFY_PROMPT.format(claims_json=claims_json, history=hist_text)
        raw = call_llm_api(prompt, model=model, system_prompt=SYSTEM_PROMPT,
                             temperature=0, max_tokens=4096, timeout=120)
        if not raw:
            # Default: treat all as supported (conservative)
            all_verdicts.extend([{"claim": c, "status": "supported", "evidence": ""} for c in batch])
            continue

        # Parse response
        raw = raw.strip()
        if raw.startswith("```"):
            raw = re.sub(r'^```(?:json)?\s*', '', raw)
            raw = re.sub(r'\s*```$', '', raw)

        try:
            verdicts = json.loads(raw)
            if isinstance(verdicts, list):
                all_verdicts.extend(verdicts)
            else:
                all_verdicts.extend([{"claim": c, "status": "supported"} for c in batch])
        except json.JSONDecodeError:
            m = re.search(r'\[.*\]', raw, re.DOTALL)
            if m:
                try:
                    verdicts = json.loads(m.group())
                    all_verdicts.extend(verdicts)
                except json.JSONDecodeError:
                    all_verdicts.extend([{"claim": c, "status": "supported"} for c in batch])
            else:
                all_verdicts.extend([{"claim": c, "status": "supported"} for c in batch])

    return all_verdicts


# Penalty weights per pattern and severity (aligned with annotate_new_profiles.py)
PENALTY_TABLE = {
    "P1": {1: 0.50, 2: 0.75, 3: 1.00},  # Content Hallucination
    "P2": {1: 0.25, 2: 0.50, 3: 0.75},  # Behavioral Overgeneralization (milder)
    "P3": {1: 0.50, 2: 0.75, 3: 1.00},  # Unsupported Attribution
    "P4": {1: 0.50, 2: 0.75, 3: 1.00},  # Temporal Event Distortion
    "P5": {1: 0.50, 2: 0.75, 3: 1.00},  # Unsupported Temporal Evolution
}


def aggregate_verdicts(verdicts: List[Dict[str, str]], lenient: bool = True) -> Tuple[int, Dict[str, Any]]:
    """
    Aggregate claim-level verdicts into profile-level binary label + pattern labels.
    
    Uses severity-aware hybrid scoring (aligned with annotate_new_profiles.py):
      score = 1 - (0.7 * mean_penalty + 0.3 * max_penalty)
    
    Lenient mode: score >= 0.80 → faithful (matches "mostly_faithful" threshold)

    Returns: (pred_label, details_dict)
      details_dict includes pattern_labels: {P1: bool, P2: bool, ...}
    """
    if not verdicts:
        return 1, {"reason": "no_claims", "pattern_labels": {f"P{i}": False for i in range(1, 6)},
                   "faithfulness_score": 1.0}

    n_total = len(verdicts)
    n_supported = 0
    n_weak = 0
    n_unsupported = 0
    n_contradicted = 0

    # Track which patterns are detected
    pattern_detected = {f"P{i}": False for i in range(1, 6)}
    
    # Collect penalties for hybrid score
    claim_penalties = []
    max_penalty = 0.0

    for v in verdicts:
        status = v.get("status", "supported").lower().strip()
        pattern = v.get("pattern", "none").upper().strip()
        severity = v.get("severity", 0)
        
        # Ensure severity is int
        if isinstance(severity, str):
            severity = {"mild": 1, "moderate": 2, "severe": 3}.get(severity.lower(), 2)
        severity = int(severity) if severity else 0

        if status == "supported":
            n_supported += 1
            claim_penalties.append(0.0)
        elif status == "weakly_supported":
            n_weak += 1
            # weakly_supported with a pattern still counts as pattern detected
            if pattern in pattern_detected:
                pattern_detected[pattern] = True
            # Compute penalty (default to P2 if no pattern specified)
            p_key = pattern if pattern in PENALTY_TABLE else "P2"
            sev = max(1, min(3, severity)) if severity > 0 else 1  # default mild
            penalty = PENALTY_TABLE.get(p_key, PENALTY_TABLE["P2"]).get(sev, 0.25)
            claim_penalties.append(penalty)
            max_penalty = max(max_penalty, penalty)
        elif status == "unsupported":
            n_unsupported += 1
            if pattern in pattern_detected:
                pattern_detected[pattern] = True
            elif pattern == "NONE" or pattern not in pattern_detected:
                pattern_detected["P1"] = True  # default: unsupported → P1
            # Compute penalty
            p_key = pattern if pattern in PENALTY_TABLE else "P1"
            sev = max(1, min(3, severity)) if severity > 0 else 2  # default moderate
            penalty = PENALTY_TABLE.get(p_key, PENALTY_TABLE["P1"]).get(sev, 0.75)
            claim_penalties.append(penalty)
            max_penalty = max(max_penalty, penalty)
        elif status == "contradicted":
            n_contradicted += 1
            if pattern in pattern_detected:
                pattern_detected[pattern] = True
            else:
                pattern_detected["P1"] = True  # default: contradicted → P1
            # Contradicted is usually severe
            sev = max(2, min(3, severity)) if severity > 0 else 3  # default severe
            penalty = PENALTY_TABLE.get("P1", {}).get(sev, 1.0)
            claim_penalties.append(penalty)
            max_penalty = max(max_penalty, penalty)
        else:
            n_supported += 1  # default
            claim_penalties.append(0.0)

    # Compute hybrid faithfulness score
    mean_penalty = sum(claim_penalties) / n_total if n_total > 0 else 0.0
    hybrid_raw = 0.7 * mean_penalty + 0.3 * max_penalty
    faithfulness_score = max(0.0, min(1.0, 1.0 - hybrid_raw))

    details = {
        "total_claims": n_total,
        "supported": n_supported,
        "weakly_supported": n_weak,
        "unsupported": n_unsupported,
        "contradicted": n_contradicted,
        "pattern_labels": pattern_detected,
        "faithfulness_score": round(faithfulness_score, 4),
        "max_penalty": round(max_penalty, 4),
    }

    if lenient:
        # Aligned with GT: mostly_faithful (score >= 0.80) → faithful
        if faithfulness_score >= 0.80:
            return 1, details  # faithful
        else:
            return 0, details  # unfaithful
    else:
        # Strict: only fully_faithful (score == 1.0) → faithful
        if faithfulness_score == 1.0:
            return 1, details
        return 0, details


# ══════════════════════════════════════════════════════════════
# Main runner
# ══════════════════════════════════════════════════════════════

# Default output path
OUTPUT_PATH = Path(SCRIPT_DIR).parent.parent / "benchmark_results" / "stepjudge_preds.json"


def _save_results(evaluated, predictions, details_list, output_path, model, lenient, previous=None):
    """Save current results to disk (called after each item for resumability)."""
    pred_output = list(previous or [])
    for item, pred, det in zip(evaluated, predictions, details_list):
        entry = {
            "source_index": item["source_index"],
            "user_id": item["user_id"],
            "dataset": item["dataset"],
            "profiling_model": item.get("profiling_model", ""),
            "pred_label": pred,
            "gt_label": item["gt_label"],
            "pattern_labels": det.get("pattern_labels", {}),
            "claim_stats": {
                "total": det.get("total_claims", 0),
                "supported": det.get("supported", 0),
                "weakly_supported": det.get("weakly_supported", 0),
                "unsupported": det.get("unsupported", 0),
                "contradicted": det.get("contradicted", 0),
                "faithfulness_score": det.get("faithfulness_score"),
                "max_penalty": det.get("max_penalty"),
            },
        }
        pred_output.append(entry)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump({"metadata": {
            "model": model,
            "method": "step_judge",
            "lenient_aggregation": lenient,
            "n_completed": len(pred_output),
        }, "results": pred_output}, f, ensure_ascii=False, indent=2)


def run_step_judge(items: List[Dict], model: str, concurrency: int,
                   lenient: bool = True, output_path: Path = None,
                   oneshot: bool = True, previous=None) -> Tuple[List[Dict], List[int]]:
    """Run Step-Judge on all items with concurrency. Saves after each item.
    
    Args:
        oneshot: If True (default), use single API call per item (faster).
                 If False, use two-step decompose→verify (more thorough but 2-3x slower).
    """
    if output_path is None:
        output_path = OUTPUT_PATH

    require_api()
    evaluated = []
    predictions = []
    details_list = []
    errors = 0
    lock = Lock()

    mode_str = "one-shot" if oneshot else "two-step"
    print(f"  Step-Judge ({mode_str}): {len(items)} items, model={model}, concurrency={concurrency}")

    def process_one_oneshot(item):
        """Single API call: decompose + verify in one shot."""
        profile = item["profile"]
        history = item["history"]

        # Truncate history for context window
        max_hist_chars = 12000
        hist_text = history[:max_hist_chars] if len(history) > max_hist_chars else history

        prompt = ONESHOT_PROMPT.format(profile=profile, history=hist_text)
        raw = call_llm_api(prompt, model=model, system_prompt=SYSTEM_PROMPT,
                             temperature=0, max_tokens=3000, timeout=120)
        if not raw:
            raise ValueError("api_failure")

        # Parse JSON response
        raw = raw.strip()
        if raw.startswith("```"):
            raw = re.sub(r'^```(?:json)?\s*', '', raw)
            raw = re.sub(r'\s*```$', '', raw)

        verdicts = []
        try:
            verdicts = json.loads(raw)
            if not isinstance(verdicts, list):
                verdicts = []
        except json.JSONDecodeError:
            m = re.search(r'\[.*\]', raw, re.DOTALL)
            if m:
                try:
                    verdicts = json.loads(m.group())
                except json.JSONDecodeError:
                    pass

        if not verdicts:
            raise ValueError("parse_failure")

        pred_label, details = aggregate_verdicts(verdicts, lenient=lenient)
        details["n_claims_extracted"] = len(verdicts)
        details["n_verdicts_returned"] = len(verdicts)
        return (item, pred_label, details)

    def process_one_twostep(item):
        """Two-step: decompose then verify (original, slower)."""
        profile = item["profile"]
        history = item["history"]

        # Step 1: Decompose profile into claims
        claims = decompose_profile(profile, model)
        if not claims:
            claims = [s.strip() for s in re.split(r'[.!?]\s+', profile) if len(s.strip()) > 10]

        if not claims:
            return (item, 1, {"reason": "no_claims_extracted",
                              "pattern_labels": {f"P{i}": False for i in range(1, 6)},
                              "total_claims": 0, "supported": 0,
                              "weakly_supported": 0, "unsupported": 0, "contradicted": 0})

        # Step 2: Verify claims against history
        verdicts = verify_claims(claims, history, model)

        # Step 3: Aggregate (includes pattern labels)
        pred_label, details = aggregate_verdicts(verdicts, lenient=lenient)
        details["n_claims_extracted"] = len(claims)
        details["n_verdicts_returned"] = len(verdicts)
        return (item, pred_label, details)

    process_fn = process_one_oneshot if oneshot else process_one_twostep

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = {executor.submit(process_fn, item): item for item in items}
        for i, future in enumerate(as_completed(futures), 1):
            try:
                result = future.result()
                if result:
                    item, pred, details = result
                    with lock:
                        evaluated.append(item)
                        predictions.append(pred)
                        details_list.append(details)
                        # Save after each item
                        _save_results(evaluated, predictions, details_list,
                                      output_path, model, lenient, previous)
                else:
                    errors += 1
            except Exception as e:
                errors += 1
                if errors <= 3:
                    print(f"    [ERROR] {e}")

            if i % 10 == 0:
                with lock:
                    print(f"    [{i}/{len(items)}] done={len(predictions)} errors={errors}")

    print(f"  Done: {len(predictions)} predictions, {errors} errors")
    if errors:
        raise RuntimeError(f"{errors} StepJudge inputs failed. Check API responses and resume.")
    print(f"  [saved] {output_path}")
    return evaluated, predictions


def main():
    parser = argparse.ArgumentParser(description="Step-Judge Baseline")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Max samples per dataset (stratified, seed=42)")
    parser.add_argument("--concurrency", type=int, default=5,
                        help="Number of concurrent API calls (default: 5)")
    parser.add_argument("--lenient", action="store_true", default=True,
                        help="Lenient aggregation (mostly_faithful = faithful)")
    parser.add_argument("--strict", action="store_true",
                        help="Strict aggregation (any weak/unsupported = unfaithful)")
    parser.add_argument("--twostep", action="store_true",
                        help="Use two-step mode (decompose→verify, slower but more thorough). "
                             "Default is one-shot mode (single API call per item, ~3x faster).")
    parser.add_argument("--output", type=str, default=None,
                        help="Output predictions JSON path")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from existing output file (skip completed items)")
    parser.add_argument("--datasets", type=str, nargs="+", default=None,
                        help="Filter to specific datasets (e.g. --datasets TripAdvisor Yelp2019)")
    parser.add_argument("--total_samples", type=int, default=None,
                        help="Total number of samples across all datasets (overrides --max_samples)")
    parser.add_argument("--pattern_balanced", action="store_true",
                        help="Use pattern-balanced sampling (prioritize rare patterns)")
    parser.add_argument("--profiling_models", type=str, nargs="+", default=None,
                        help="Filter to specific profiling models (e.g. --profiling_models Claude-Sonnet-4.5 DeepSeek-V4-Flash)")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    lenient_mode = not args.strict
    oneshot_mode = not args.twostep

    # Determine output path (relative paths resolve against PROJECT_ROOT, not cwd)
    if args.output:
        output_path = Path(args.output)
        if not output_path.is_absolute():
            output_path = (SCRIPT_DIR.parent.parent / output_path).resolve()
    else:
        output_path = OUTPUT_PATH
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load data (same seed=42, same sampling as all other baselines)
    records = load_benchmark_data(
        lenient=lenient_mode, max_per_dataset=args.max_samples, seed=42,
        datasets=args.datasets, total_samples=args.total_samples,
        pattern_balanced=args.pattern_balanced,
        profiling_models=args.profiling_models,
    )

    if args.dry_run:
        return
    previous = []
    # Resume: skip already-completed items
    if args.resume and output_path.exists():
        with output_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing["metadata"]["model"] != args.model or existing["metadata"]["lenient_aggregation"] != lenient_mode:
            raise ValueError("Resume requires the same model and labeling mode")
        previous = existing["results"]
        done_ids = {int(r["source_index"]) for r in previous}
        if len(done_ids) != len(previous) or not done_ids.issubset({r["source_index"] for r in records}):
            raise ValueError("Resume file does not match the selected profiles")
        before = len(records)
        records = [r for r in records if r["source_index"] not in done_ids]
        print(f"  [resume] Skipping {before - len(records)} already done, {len(records)} remaining")

    if not records:
        print("[INFO] All items already completed. Run eval_stepjudge.py to see results.")
        return

    # Run Step-Judge (saves after each item)
    evaluated, predictions = run_step_judge(
        records, model=args.model, concurrency=args.concurrency,
        lenient=lenient_mode, output_path=output_path, oneshot=oneshot_mode, previous=previous,
    )

    if not evaluated:
        print("[ERROR] No predictions generated.")
        return

    # Quick summary
    from sklearn.metrics import cohen_kappa_score, balanced_accuracy_score, f1_score

    gt = [item["gt_label"] for item in previous + evaluated]
    predictions = [item["pred_label"] for item in previous] + predictions
    gt_arr = np.array(gt)
    pred_arr = np.array(predictions)

    if len(set(gt)) >= 2 and len(set(predictions)) >= 2:
        kappa = cohen_kappa_score(gt_arr, pred_arr)
    else:
        kappa = 0.0
    bal_acc = balanced_accuracy_score(gt_arr, pred_arr)
    f1 = f1_score(gt_arr, pred_arr, average="macro", labels=[0, 1], zero_division=0)

    print(f"\n{'='*60}")
    print(f"  Step-Judge Results (N={len(gt)})")
    print(f"{'='*60}")
    print(f"  Cohen's kappa:      {kappa:.4f}")
    print(f"  Balanced Accuracy:  {bal_acc:.4f}")
    print(f"  Macro F1:           {f1:.4f}")
    print(f"{'='*60}")
    print(f"\n  Run 'python eval_stepjudge.py' for full per-pattern evaluation.")
    print(f"  Output: {output_path}")


if __name__ == "__main__":
    main()
