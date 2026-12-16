#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Shared LLM utilities for the CTF pipeline (Steps 1–3).
Provides LLM API calls, JSON parsing, dataset loading, and history formatting.
"""

import json
import re
import threading
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import os

from openrouter_client import DEFAULT_MODEL, chat


# ══════════════════ LLM Calls ══════════════════
# Every request goes through the shared OpenRouter client (openrouter_client.py).
LLM_DEFAULT_MODEL = DEFAULT_MODEL


def call_llm(prompt: str, backend: str = "openrouter", model: str = DEFAULT_MODEL,
             max_retries: int = 3, sleep_secs: float = 2) -> str:
    """One chat completion. ``backend`` is accepted for backward compatibility and ignored."""
    return chat(prompt, model=model, max_tokens=4096, timeout=180,
                max_retries=max_retries, sleep_secs=sleep_secs)


# ══════════════════ JSON Parsing ══════════════════

def parse_json_response(raw: str) -> Dict:
    """Parse LLM response that may be wrapped in markdown code fences."""
    text = raw.strip()
    # Strip code fences
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r'\{[\s\S]*\}', text)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    return {"parse_error": True, "raw_output": raw}


# ══════════════════ Dataset Loading ══════════════════

DATASET_PATHS = {
    "TripAdvisor": "datasets/TripAdvisor/train_with_labels_len70.jsonl",
    "Yelp2019": "datasets/Yelp2019/train_with_labels_len70.jsonl",
    "Amazon Movies&TV": "datasets/Amazon/MoviesAndTV/train_with_labels_len70.jsonl",
    "Amazon": "datasets/Amazon/MoviesAndTV/train_with_labels_len70.jsonl",
}


def load_all_histories(base_dir: str = ".") -> Dict[str, Dict]:
    """Load interaction histories from all known datasets. Returns {dataset: {user_id: record}}."""
    all_h = {}
    for ds, rel_path in DATASET_PATHS.items():
        p = Path(base_dir) / rel_path
        if p.exists():
            print(f"  Loading {ds} from {p}")
            data = {}
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        data[rec["user_id"]] = rec
            all_h[ds] = data
        else:
            print(f"  [warn] {ds} not found at {p}")
    return all_h


def format_history(record: dict) -> str:
    """Format a user's raw interaction history into readable text."""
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
        sentiment = ("like" if rating >= 4 else "dislike" if rating <= 2 else "neutral") \
            if isinstance(rating, (int, float)) else "unknown"
        entry = f"[{i+1}] Title: {title} | Category: {cat_str} | Rating: {rating}/5 ({sentiment})"
        if review:
            entry += f" | Review: {review}"
        lines.append(entry)
    return "\n".join(lines)


# ══════════════════ Batch Runner ══════════════════

def run_batch(items: List, worker_fn, concurrency: int = 1,
              output_path: str = None, resume_key_fn=None,
              existing_results: List = None) -> List[Dict]:
    """
    Generic batch runner with concurrency, resume, and periodic save.

    Args:
        items: list of inputs to process
        worker_fn: callable(item) -> Optional[Dict]
        concurrency: parallel workers
        output_path: path for periodic JSON saves
        resume_key_fn: callable(result) -> hashable key for dedup
        existing_results: previously completed results (for resume)
    Returns:
        List of result dicts
    """
    results = list(existing_results or [])
    save_lock = threading.Lock()
    completed = [0]

    def _persist():
        if output_path:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

    if concurrency <= 1:
        for idx, item in enumerate(items, 1):
            try:
                res = worker_fn(item)
            except Exception as e:
                print(f"[error] item {idx}: {e}")
                continue
            if res is None:
                continue
            results.append(res)
            if idx % 5 == 0:
                _persist()
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = {ex.submit(worker_fn, item): item for item in items}
            for fut in as_completed(futs):
                try:
                    res = fut.result()
                except Exception as e:
                    print(f"[error] {e}")
                    continue
                if res is None:
                    continue
                with save_lock:
                    results.append(res)
                    completed[0] += 1
                    if completed[0] % 5 == 0:
                        _persist()

    _persist()
    return results
