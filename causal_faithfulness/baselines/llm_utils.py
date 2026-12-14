#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Shared LLM utilities for the CTF pipeline (Steps 1–3).
Provides LLM API calls, JSON parsing, dataset loading, and history formatting.
"""

import json
import hashlib
import re
import time
import requests
import threading
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import os


# ══════════════════ API Configuration ══════════════════

TOKEN = os.environ.get("LLM_API_TOKEN", "")
LLM_API_URL = os.getenv("LLM_API_URL", "")
LLM_API_HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {TOKEN}",
}
LLM_DEFAULT_MODEL = "deepseek-v3.1-terminus"

LLM_API_APP = os.environ.get("LLM_API_APP", "default")
LLM_API_SECRET = os.environ.get("LLM_API_SECRET", "")
LLM_API_URL_2 = f"https://YOUR_LLM_API_URL/pub_api.access?api=chatgpt.completions_api&app={LLM_API_APP}"


# ══════════════════ LLM Calls ══════════════════

def call_llm(prompt: str, backend: str = "api_a", model: str = "gpt-4.1",
             max_retries: int = 3, sleep_secs: float = 2) -> str:
    """Unified LLM call — routes to API-A or API-B based on backend."""
    if backend == "api_b":
        return _call_api_b(prompt, model, max_retries, sleep_secs)
    if not (LLM_API_URL and TOKEN):
        raise ValueError("Set LLM_API_URL and LLM_API_TOKEN")
    return _call_api_a(prompt, model, max_retries, sleep_secs)


def _call_api_a(prompt: str, model, max_retries: int = 3, sleep_secs: float = 2) -> str:
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(LLM_API_URL, headers=LLM_API_HEADERS,
                                 data=json.dumps(payload), timeout=180)
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]["content"].strip()
            print(f"[warn] API status {resp.status_code} (attempt {attempt})")
        except Exception as e:
            print(f"[warn] API error {e} (attempt {attempt})")
        time.sleep(sleep_secs)
    return ""


def _call_api_b(prompt: str, model: str = "gpt-4.1",
                max_retries: int = 3, sleep_secs: float = 2) -> str:
    params = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": 2048, "n": 1,
        "presence_penalty": 0, "frequency_penalty": 0,
        "stream": False, "model": model,
    }
    for attempt in range(1, max_retries + 1):
        try:
            ts = int(time.time())
            param_str = json.dumps({"params": params})
            sig = hashlib.sha256(f"{ts}{LLM_API_SECRET}{param_str}{ts}".encode()).hexdigest().upper()
            headers = {"TIMESTAMP": str(ts), "SIGNATURE": sig}
            resp = requests.post(LLM_API_URL_2, data=param_str, headers=headers, timeout=120)
            ret = json.loads(resp.text)
            if "choices" in ret:
                return ret["choices"][0]["message"]["content"].strip()
        except Exception as e:
            if attempt == max_retries:
                print(f"[error] API-B failed after {max_retries} attempts: {e}")
        if attempt < max_retries:
            time.sleep(sleep_secs)
    return ""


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
