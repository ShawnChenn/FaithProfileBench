#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Temporal Perturbation Ablation Experiment (CORRECT version)

Correct approach:
  For each perturbation type:
    1. Perturb the original interaction history
    2. Generate user profiles from PERTURBED history (via skynet LLM API B)
    3. Run the full 3-step CTF pipeline:
       Step 1: Extract temporal claims from original + perturbed-profile pairs
       Step 2: Ground claims against histories
       Step 3: Compute temporal sensitivity & CTF scores
    4. Apply hybrid_p4valid thresholds to predict P4/P5
    5. Report Macro F1

This replaces the previous (incorrect) ablation which only varied perturbation at Step 2
while sharing the same Step 1 claims.

Usage:
    python run_perturbation_ablation.py --max_users 20 --concurrency 3
"""

import argparse
import json
import hashlib
import time
import random
import os
import sys
import requests
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# Add parent path for imports
sys.path.append(str(Path(__file__).resolve().parent))
from importlib import import_module

step1_mod = import_module("1_dynamic_preference_extractor")
step2_mod = import_module("2_temporal_fact_grounder")
step3_mod = import_module("3_temporal_disorder_detector")

# ──────────────────── Configuration ────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# LLM API B (skynet) credentials
APP = os.environ.get("LLM_API_APP", "default")
SECRET = os.environ.get("LLM_API_SECRET", "")
API_URL = f'https://YOUR_LLM_API_URL/pub_api.access?api=chatgpt.completions_api&app={APP}'

# LLM API (fallback when skynet is down)
LLM_API_TOKEN = os.environ.get("LLM_API_TOKEN", "")
LLM_API_URL = "https://YOUR_LLM_API_URL/chat/completions"
LLM_API_HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {LLM_API_TOKEN}",
}
LLM_DEFAULT_MODEL = "deepseek-v3.1-terminus"

# Model for profile generation (skynet-supported)
PROFILING_MODEL = "gpt-4.1"

# Model for CTF pipeline evaluation (steps 1-3)
EVAL_MODEL = "gpt-4.1"
EVAL_BACKEND = "api_b"  # "api_b" or "api_a"

# CTF hybrid_p4valid thresholds (from memory)
T_P4 = 0.51
T_P5 = 0.67

# Perturbation types to ablate
PERTURBATION_TYPES = ["none", "reverse", "shuffle", "recency", "local_swap"]

# Dataset paths
DATASET_PATHS = {
    "TripAdvisor": PROJECT_ROOT / "datasets" / "TripAdvisor" / "train_with_labels_len70.jsonl",
    "Yelp2019": PROJECT_ROOT / "datasets" / "Yelp2019" / "train_with_labels_len70.jsonl",
}

# GT file
GT_FILE = PROJECT_ROOT / "data_json" / "adjudicated_annotations.json"


# ──────────────────── LLM Call ────────────────────
def call_llm_api_b(content: str, model: str = "gpt-4.1", max_retries: int = 3, sleep_secs: int = 3) -> str:
    """Call API-B with retry logic."""
    params = {
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": 1024,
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

            # Handle non-200 responses gracefully
            if response.status_code != 200:
                print(f"  [warn] API HTTP {response.status_code} (attempt {attempt}): {response.text[:80]}")
                if attempt < max_retries:
                    time.sleep(sleep_secs * attempt)  # exponential backoff
                continue

            ret = json.loads(response.text)

            if "choices" in ret:
                return ret["choices"][0]["message"]["content"].strip()
            else:
                print(f"  [warn] API no choices (attempt {attempt}): {str(ret)[:100]}")
        except json.JSONDecodeError:
            print(f"  [warn] API returned non-JSON (attempt {attempt}): {response.text[:80]}")
        except requests.exceptions.ConnectionError as e:
            print(f"  [warn] Connection error (attempt {attempt}): {e}")
        except requests.exceptions.Timeout:
            print(f"  [warn] Request timed out (attempt {attempt})")
        except Exception as e:
            if attempt == max_retries:
                print(f"  [error] API failed after {max_retries} attempts: {e}")

        if attempt < max_retries:
            time.sleep(sleep_secs * attempt)  # exponential backoff

    return ""


def call_llm_api(content: str, max_retries: int = 3, sleep_secs: float = 3) -> str:
    """Call LLM API with retry logic (fallback when skynet is down)."""
    payload = {
        "model": LLM_DEFAULT_MODEL,
        "messages": [{"role": "user", "content": content}],
    }
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(LLM_API_URL, headers=LLM_API_HEADERS,
                                 data=json.dumps(payload), timeout=180)
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]["content"].strip()
            else:
                print(f"  [warn] LLM API status {resp.status_code} (attempt {attempt})")
        except Exception as e:
            print(f"  [warn] LLM API error (attempt {attempt}): {e}")
        if attempt < max_retries:
            time.sleep(sleep_secs * attempt)
    return ""


def llm_call(content: str, backend: str = "api_b", model: str = "gpt-4.1") -> str:
    """Unified LLM call dispatcher. Supports 'api_b' and 'api_a' backends."""
    if backend == "api_a":
        return call_llm_api(content)
    else:
        return call_llm_api_b(content, model=model)


# ──────────────────── Profile Generation ────────────────────
def profile_generation_prompt(interaction_history: str) -> str:
    """Standard profile generation prompt used throughout the project."""
    return f"""You will serve as an assistant to generate a natural language user profile based on the user's sequential interaction history to understand their interests.

Given USER HISTORY: {interaction_history}, where each interaction includes item attributes (like title, category), the user's sentiment (like, dislike, or neutral), and review text, analyze the history chronologically and summarize the user's preferences and behavior patterns.

Generate the profile with these rules:
1. a textual description of shifts in content and category focus over the sequence.
2. Do NOT hallucinate items, item details, or preferences not revealed in the input.
3. Keep the total length to a maximum of 200 words.
"""


def format_interaction_history(record: dict) -> str:
    """Format a user's raw interaction history into a readable string for profile generation."""
    titles = record.get("historyList", [])
    reviews = record.get("reviewList", [])
    ratings = record.get("ratingList", [])

    lines = []
    for i, title in enumerate(titles):
        rating = ratings[i] if i < len(ratings) else "N/A"
        review = reviews[i] if i < len(reviews) else ""

        if isinstance(rating, (int, float)):
            if rating >= 4:
                sentiment = "like"
            elif rating <= 2:
                sentiment = "dislike"
            else:
                sentiment = "neutral"
        else:
            sentiment = "unknown"

        entry = f"[{i+1}] Title: {title} | Rating: {rating}/5 ({sentiment})"
        if review:
            entry += f" | Review: {review}"
        lines.append(entry)

    return "\n".join(lines)


def perturb_history(record: dict, perturbation: str, user_id: str = "") -> dict:
    """Apply a temporal perturbation to the interaction history record.
    
    Returns a new record dict with perturbed parallel lists.
    """
    result = record.copy()
    parallel_keys = ['historyList', 'reviewList', 'ratingList']
    # Add categoryList if present
    if 'categoryList' in result:
        parallel_keys.append('categoryList')

    if perturbation == "none":
        return result
    elif perturbation == "reverse":
        for key in parallel_keys:
            if key in result and isinstance(result[key], list):
                result[key] = list(reversed(result[key]))
    elif perturbation == "shuffle":
        rng = random.Random(hash(user_id) & 0xFFFFFFFF)
        n = len(result.get('historyList', []))
        if n > 1:
            perm = list(range(n))
            rng.shuffle(perm)
            for key in parallel_keys:
                v = result.get(key)
                if isinstance(v, list) and len(v) == n:
                    result[key] = [v[i] for i in perm]
    elif perturbation == "recency":
        for key in parallel_keys:
            v = result.get(key)
            if isinstance(v, list) and len(v) > 2:
                mid = len(v) // 2
                result[key] = v[:mid] + list(reversed(v[mid:]))
    elif perturbation == "local_swap":
        for key in parallel_keys:
            v = result.get(key)
            if isinstance(v, list) and len(v) > 1:
                new_v = list(v)
                for i in range(0, len(new_v) - 1, 2):
                    new_v[i], new_v[i + 1] = new_v[i + 1], new_v[i]
                result[key] = new_v
    else:
        raise ValueError(f"Unknown perturbation: {perturbation}")

    return result


# ──────────────────── Data Loading ────────────────────
def load_gt_labels() -> Dict[Tuple[str, str], Dict]:
    """Load ground-truth pattern labels from adjudicated annotations.
    
    Returns: {(user_id, dataset): {"P4": bool, "P5": bool, ...}}
    """
    if not GT_FILE.exists():
        raise FileNotFoundError(f"GT file not found: {GT_FILE}")

    with GT_FILE.open("r", encoding="utf-8") as f:
        gt_data = json.load(f)

    PATTERN_KEYS_LONG = [
        "pattern_1_unsupported_content_hallucination",
        "pattern_2_behavioral_overgeneralization",
        "pattern_3_unsupported_attribution",
        "pattern_4_temporal_event_distortion",
        "pattern_5_unsupported_temporal_evolution",
    ]
    SHORT_P = ["P1", "P2", "P3", "P4", "P5"]

    gt_patterns = {}
    for r in gt_data.get("results", []):
        ann = r.get("adjudicated_annotation", {})
        pats = ann.get("patterns", {})
        entry = {}
        for pk, sp in zip(PATTERN_KEYS_LONG, SHORT_P):
            val = pats.get(pk, False)
            if isinstance(val, dict):
                val = val.get("label", False)
                if isinstance(val, str):
                    val = val.lower() == "true"
            entry[sp] = bool(val)

        uid = r.get("user_id")
        ds = r.get("dataset")
        # OR-merge across profiling models (we want per-user GT)
        key = (uid, ds)
        if key in gt_patterns:
            for sp in SHORT_P:
                if entry[sp]:
                    gt_patterns[key][sp] = True
        else:
            gt_patterns[key] = entry

    return gt_patterns


def select_ablation_users(max_users: int = 20, seed: int = 42) -> List[Dict]:
    """Select a stratified subset of users for the ablation.
    
    Strategy: include all P4+ users, then proportional P5+, fill with negatives.
    Returns list of {user_id, dataset, gt_patterns} dicts.
    """
    gt_patterns = load_gt_labels()

    p4_users = []
    p5_users = []
    neg_users = []

    for (uid, ds), pats in gt_patterns.items():
        item = {"user_id": uid, "dataset": ds, "gt_patterns": pats}
        if pats.get("P4"):
            p4_users.append(item)
        elif pats.get("P5"):
            p5_users.append(item)
        else:
            neg_users.append(item)

    rng = random.Random(seed)

    # Include ALL P4 users (rare)
    selected = list(p4_users)

    # Include proportional P5 users
    p5_budget = min(len(p5_users), max(5, max_users // 3))
    rng.shuffle(p5_users)
    selected.extend(p5_users[:p5_budget])

    # Fill remaining with negatives
    remaining_budget = max_users - len(selected)
    if remaining_budget > 0:
        rng.shuffle(neg_users)
        selected.extend(neg_users[:remaining_budget])

    # Only keep users from datasets we have
    available_datasets = set()
    for ds, path in DATASET_PATHS.items():
        if path.exists():
            available_datasets.add(ds)

    selected = [u for u in selected if u["dataset"] in available_datasets]

    print(f"Selected {len(selected)} users for ablation:")
    p4_cnt = sum(1 for u in selected if u["gt_patterns"].get("P4"))
    p5_cnt = sum(1 for u in selected if u["gt_patterns"].get("P5") and not u["gt_patterns"].get("P4"))
    neg_cnt = len(selected) - p4_cnt - p5_cnt
    print(f"  P4+: {p4_cnt}, P5+ (no P4): {p5_cnt}, Negative: {neg_cnt}")
    ds_dist = Counter(u["dataset"] for u in selected)
    print(f"  Datasets: {dict(ds_dist)}")

    return selected


def load_histories_for_users(users: List[Dict]) -> Dict[Tuple[str, str], dict]:
    """Load raw interaction history records for selected users.
    
    Returns: {(user_id, dataset): raw_record}
    """
    # Group users by dataset
    by_ds = {}
    for u in users:
        by_ds.setdefault(u["dataset"], set()).add(u["user_id"])

    history_map = {}
    for ds, user_ids in by_ds.items():
        path = DATASET_PATHS.get(ds)
        if not path or not path.exists():
            print(f"  [warn] Dataset {ds} not found at {path}")
            continue
        print(f"  Loading {ds} histories from {path}...")
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                uid = record.get("user_id")
                if uid in user_ids:
                    history_map[(uid, ds)] = record

    found = len(history_map)
    total = sum(len(ids) for ids in by_ds.values())
    print(f"  Loaded {found}/{total} user histories")
    return history_map


# ──────────────────── Main Ablation Pipeline ────────────────────
def run_single_perturbation(
    perturbation: str,
    users: List[Dict],
    history_map: Dict[Tuple[str, str], dict],
    output_dir: Path,
    concurrency: int = 1,
) -> Dict:
    """Run the full pipeline for one perturbation type.
    
    Returns: {
        "perturbation": str,
        "results": list of per-user CTF results,
        "predictions": {(user_id, dataset): {"p4_pred": bool, "p5_pred": bool}}
    }
    """
    print(f"\n{'='*70}")
    print(f"  PERTURBATION: {perturbation}")
    print(f"{'='*70}")

    perturb_dir = output_dir / perturbation
    perturb_dir.mkdir(parents=True, exist_ok=True)

    # Check for existing final results (resume support)
    final_path = perturb_dir / "step3_ctf_scores.json"
    if final_path.exists():
        print(f"  [resume] Found existing results at {final_path}, loading...")
        with open(final_path, "r", encoding="utf-8") as f:
            results = json.load(f)
        predictions = {}
        for r in results:
            cs = r.get("ctf_scores", {})
            if cs.get("abstain"):
                predictions[(r["user_id"], r["dataset"])] = {"p4_pred": False, "p5_pred": False}
            else:
                s_valid = cs.get("S_valid", 1.0)
                p5_score = cs.get("p5_score", 0.0)
                p4_pred = (1.0 - s_valid) > T_P4
                p5_pred = p5_score > T_P5
                predictions[(r["user_id"], r["dataset"])] = {"p4_pred": p4_pred, "p5_pred": p5_pred}
        return {"perturbation": perturbation, "results": results, "predictions": predictions}

    # Phase 1: Generate profiles from perturbed histories
    print(f"\n  Phase 1: Generate profiles from {perturbation}-perturbed histories...")
    profiles_path = perturb_dir / "generated_profiles.json"

    if profiles_path.exists():
        print(f"    [resume] Loading existing profiles from {profiles_path}")
        with open(profiles_path, "r", encoding="utf-8") as f:
            profiles_data = json.load(f)
    else:
        profiles_data = []
        for idx, user in enumerate(users, 1):
            uid = user["user_id"]
            ds = user["dataset"]
            key = (uid, ds)

            if key not in history_map:
                print(f"    [{idx}/{len(users)}] SKIP {uid[:16]}... (no history)")
                continue

            raw_record = history_map[key]

            # Apply perturbation to get the "counterfactual" history
            perturbed_record = perturb_history(raw_record, perturbation, uid)
            perturbed_history_str = format_interaction_history(perturbed_record)

            # Original history (always unperturbed)
            original_history_str = format_interaction_history(raw_record)

            # Generate original profile
            ori_prompt = profile_generation_prompt(original_history_str)
            ori_profile = llm_call(ori_prompt, backend=EVAL_BACKEND, model=PROFILING_MODEL)

            # Generate profile from perturbed history
            perturb_prompt = profile_generation_prompt(perturbed_history_str)
            perturb_profile = llm_call(perturb_prompt, backend=EVAL_BACKEND, model=PROFILING_MODEL)

            profiles_data.append({
                "user_id": uid,
                "dataset": ds,
                "original_profiling_model": PROFILING_MODEL,
                "perturbation": perturbation,
                "original_profile": ori_profile,
                "counterfactual_profile": perturb_profile,
                "gt_patterns": user["gt_patterns"],
            })

            print(f"    [{idx}/{len(users)}] {uid[:16]}... ori={len(ori_profile)}c cf={len(perturb_profile)}c")

            # Periodic save
            if idx % 5 == 0:
                with open(profiles_path, "w", encoding="utf-8") as f:
                    json.dump(profiles_data, f, ensure_ascii=False, indent=2)

        # Final save
        with open(profiles_path, "w", encoding="utf-8") as f:
            json.dump(profiles_data, f, ensure_ascii=False, indent=2)
        print(f"    Saved {len(profiles_data)} profiles to {profiles_path}")

    # Phase 2: Step 1 — Extract temporal claims from profile pairs
    print(f"\n  Phase 2: Extract temporal claims (Step 1)...")
    step1_path = perturb_dir / "step1_extracted_claims.json"

    if step1_path.exists():
        print(f"    [resume] Loading existing step1 from {step1_path}")
        with open(step1_path, "r", encoding="utf-8") as f:
            step1_data = json.load(f)
    else:
        step1_data = []
        for idx, p in enumerate(profiles_data, 1):
            ori_profile = p["original_profile"]
            cf_profile = p["counterfactual_profile"]

            if not ori_profile or not cf_profile:
                print(f"    [{idx}/{len(profiles_data)}] SKIP (empty profile)")
                continue

            # Use pairwise extraction
            pair_result = step1_mod.extract_temporal_behavior_pair(
                ori_profile, cf_profile, backend=EVAL_BACKEND, model=EVAL_MODEL
            )
            ori_result = pair_result.get("original", {})
            cf_result = pair_result.get("counterfactual", {})

            result = {
                "user_id": p["user_id"],
                "dataset": p["dataset"],
                "original_profiling_model": p["original_profiling_model"],
                "perturbation": perturbation,
                "active_patterns": [k for k, v in p.get("gt_patterns", {}).items() if v],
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
            }
            step1_data.append(result)

            ori_n = len(ori_result.get("dynamic_claims", []))
            cf_n = len(cf_result.get("dynamic_claims", []))
            print(f"    [{idx}/{len(profiles_data)}] {p['user_id'][:16]}... ori_claims={ori_n} cf_claims={cf_n}")

            if idx % 5 == 0:
                with open(step1_path, "w", encoding="utf-8") as f:
                    json.dump(step1_data, f, ensure_ascii=False, indent=2)

        with open(step1_path, "w", encoding="utf-8") as f:
            json.dump(step1_data, f, ensure_ascii=False, indent=2)
        print(f"    Saved {len(step1_data)} step1 results to {step1_path}")

    # Phase 3: Step 2 — Ground claims against history
    print(f"\n  Phase 3: Ground claims against history (Step 2)...")
    step2_path = perturb_dir / "step2_grounded_claims.json"

    if step2_path.exists():
        print(f"    [resume] Loading existing step2 from {step2_path}")
        with open(step2_path, "r", encoding="utf-8") as f:
            step2_data = json.load(f)
    else:
        # Use step2 module's process_extracted_claims
        # It needs base_dir to find dataset JSONL files
        step2_mod.process_extracted_claims(
            extracted_claims_path=str(step1_path),
            output_path=str(step2_path),
            backend=EVAL_BACKEND,
            model=EVAL_MODEL,
            base_dir=str(PROJECT_ROOT),
            concurrency=concurrency,
            resume=True,
            perturbation=perturbation,  # This perturbation is applied to cf_history in grounding
        )
        with open(step2_path, "r", encoding="utf-8") as f:
            step2_data = json.load(f)
        print(f"    Saved {len(step2_data)} step2 results")

    # Phase 4: Step 3 — Compute CTF scores
    print(f"\n  Phase 4: Compute CTF scores (Step 3)...")

    if final_path.exists():
        with open(final_path, "r", encoding="utf-8") as f:
            results = json.load(f)
    else:
        step3_mod.process_grounded_claims(
            grounded_claims_path=str(step2_path),
            output_path=str(final_path),
            backend=EVAL_BACKEND,
            model=EVAL_MODEL,
            concurrency=concurrency,
            resume=True,
        )
        with open(final_path, "r", encoding="utf-8") as f:
            results = json.load(f)
        print(f"    Saved {len(results)} step3 results")

    # Phase 5: Apply thresholds and predict
    predictions = {}
    for r in results:
        cs = r.get("ctf_scores", {})
        uid = r["user_id"]
        ds = r.get("dataset", "")
        if cs.get("abstain"):
            predictions[(uid, ds)] = {"p4_pred": False, "p5_pred": False}
        else:
            s_valid = cs.get("S_valid", 1.0)
            p5_score = cs.get("p5_score", 0.0)
            p4_pred = (1.0 - s_valid) > T_P4
            p5_pred = p5_score > T_P5
            predictions[(uid, ds)] = {"p4_pred": p4_pred, "p5_pred": p5_pred}

    return {"perturbation": perturbation, "results": results, "predictions": predictions}


# ──────────────────── Evaluation Metrics ────────────────────
def compute_f1(tp: int, fp: int, fn: int) -> float:
    """Compute F1 from TP/FP/FN."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def evaluate_predictions(
    predictions: Dict[Tuple[str, str], Dict],
    gt_patterns: Dict[Tuple[str, str], Dict],
) -> Dict:
    """Evaluate P4/P5 predictions against GT.
    
    Returns: {p4_f1, p5_f1, macro_f1, details}
    """
    p4_tp = p4_fp = p4_fn = 0
    p5_tp = p5_fp = p5_fn = 0

    for key, pred in predictions.items():
        gt = gt_patterns.get(key, {})
        gt_p4 = gt.get("P4", False)
        gt_p5 = gt.get("P5", False)
        pred_p4 = pred.get("p4_pred", False)
        pred_p5 = pred.get("p5_pred", False)

        if pred_p4 and gt_p4:
            p4_tp += 1
        elif pred_p4 and not gt_p4:
            p4_fp += 1
        elif not pred_p4 and gt_p4:
            p4_fn += 1

        if pred_p5 and gt_p5:
            p5_tp += 1
        elif pred_p5 and not gt_p5:
            p5_fp += 1
        elif not pred_p5 and gt_p5:
            p5_fn += 1

    p4_f1 = compute_f1(p4_tp, p4_fp, p4_fn)
    p5_f1 = compute_f1(p5_tp, p5_fp, p5_fn)
    macro_f1 = (p4_f1 + p5_f1) / 2

    return {
        "p4_f1": round(p4_f1, 4),
        "p5_f1": round(p5_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "p4_detail": {"tp": p4_tp, "fp": p4_fp, "fn": p4_fn},
        "p5_detail": {"tp": p5_tp, "fp": p5_fp, "fn": p5_fn},
    }


# ──────────────────── Main ────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Temporal Perturbation Ablation (correct: perturb history -> generate profiles -> 3-step CTF)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--max_users", type=int, default=20,
                        help="Maximum number of users in ablation subset (default: 20)")
    parser.add_argument("--backend", type=str, default="api_b", choices=["api_b", "api_a"],
                        help="LLM backend: 'api_b' or 'api_a' (default: api_b)")
    parser.add_argument("--concurrency", type=int, default=3,
                        help="Concurrent LLM workers for steps 2/3 (default: 3)")
    parser.add_argument("--perturbations", type=str, nargs="+", default=PERTURBATION_TYPES,
                        choices=PERTURBATION_TYPES,
                        help="Perturbation types to test (default: all)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory (default: benchmark_results/perturbation_ablation_v2)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for user selection (default: 42)")

    args = parser.parse_args()

    # Update global backend setting
    global EVAL_BACKEND
    EVAL_BACKEND = args.backend

    output_dir = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / "benchmark_results" / "perturbation_ablation_v2"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("="*70)
    print("  TEMPORAL PERTURBATION ABLATION EXPERIMENT (v2 - CORRECT)")
    print("="*70)
    print(f"  Max users:       {args.max_users}")
    print(f"  Perturbations:   {args.perturbations}")
    print(f"  Profiling model: {PROFILING_MODEL} (skynet)")
    print(f"  Eval model:      {EVAL_MODEL} ({EVAL_BACKEND})")
    print(f"  Thresholds:      T_P4={T_P4}, T_P5={T_P5}")
    print(f"  Output dir:      {output_dir}")
    print(f"  Concurrency:     {args.concurrency}")
    print("="*70)

    # Step 1: Select users
    print("\n[1/4] Selecting ablation users...")
    users = select_ablation_users(max_users=args.max_users, seed=args.seed)

    # Step 2: Load interaction histories
    print("\n[2/4] Loading interaction histories...")
    history_map = load_histories_for_users(users)

    # Filter users to those with loaded histories
    users = [u for u in users if (u["user_id"], u["dataset"]) in history_map]
    print(f"  Final user count (with histories): {len(users)}")

    # Build GT lookup for evaluation
    gt_patterns = {(u["user_id"], u["dataset"]): u["gt_patterns"] for u in users}

    # Step 3: Run each perturbation
    print("\n[3/4] Running perturbation ablation...")
    all_results = {}

    for perturb in args.perturbations:
        result = run_single_perturbation(
            perturbation=perturb,
            users=users,
            history_map=history_map,
            output_dir=output_dir,
            concurrency=args.concurrency,
        )
        all_results[perturb] = result

    # Step 4: Evaluate and report
    print("\n[4/4] Computing evaluation metrics...")
    print("\n" + "="*70)
    print("  ABLATION RESULTS")
    print("="*70)

    report_rows = []
    header = f"{'Perturbation':<15} | {'P4 F1':>7} | {'P5 F1':>7} | {'Macro F1':>8} | {'P4 TP/FP/FN':>12} | {'P5 TP/FP/FN':>12}"
    print(header)
    print("-" * len(header))

    for perturb in args.perturbations:
        if perturb not in all_results:
            continue
        preds = all_results[perturb]["predictions"]
        metrics = evaluate_predictions(preds, gt_patterns)
        p4d = metrics["p4_detail"]
        p5d = metrics["p5_detail"]
        row = (
            f"{perturb:<15} | {metrics['p4_f1']:>7.3f} | {metrics['p5_f1']:>7.3f} | "
            f"{metrics['macro_f1']:>8.3f} | {p4d['tp']}/{p4d['fp']}/{p4d['fn']:>8} | "
            f"{p5d['tp']}/{p5d['fp']}/{p5d['fn']:>8}"
        )
        print(row)
        report_rows.append({"perturbation": perturb, **metrics})

    # Save summary report
    summary_path = output_dir / "ablation_summary.json"
    summary = {
        "experiment": "Temporal Perturbation Ablation (v2 - correct)",
        "description": "Perturb interaction history -> generate profiles -> run full 3-step CTF pipeline",
        "config": {
            "max_users": args.max_users,
            "profiling_model": PROFILING_MODEL,
            "eval_model": EVAL_MODEL,
            "eval_backend": EVAL_BACKEND,
            "T_P4": T_P4,
            "T_P5": T_P5,
            "seed": args.seed,
            "n_users": len(users),
        },
        "user_distribution": {
            "P4+": sum(1 for u in users if u["gt_patterns"].get("P4")),
            "P5+ (no P4)": sum(1 for u in users if u["gt_patterns"].get("P5") and not u["gt_patterns"].get("P4")),
            "Negative": sum(1 for u in users if not u["gt_patterns"].get("P4") and not u["gt_patterns"].get("P5")),
        },
        "results": report_rows,
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nSummary saved to: {summary_path}")

    # Also generate LaTeX table
    print("\n  LaTeX table:")
    print(r"  \begin{tabular}{l c c c}")
    print(r"  \toprule")
    print(r"  Perturbation & P4 F1 & P5 F1 & Macro F1 \\")
    print(r"  \midrule")
    for row in report_rows:
        p = row["perturbation"]
        label = {"none": "None (control)", "reverse": "Reverse", "shuffle": "Shuffle",
                 "recency": "Recency", "local_swap": "Local Swap"}.get(p, p)
        print(f"  {label} & {row['p4_f1']:.3f} & {row['p5_f1']:.3f} & {row['macro_f1']:.3f} \\\\")
    print(r"  \bottomrule")
    print(r"  \end{tabular}")

    print("\n" + "="*70)
    print("  ABLATION COMPLETE")
    print("="*70)


if __name__ == "__main__":
    main()
