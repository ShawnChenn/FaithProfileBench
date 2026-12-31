#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate counterfactual profiles from reversed interaction histories.

CTF pairs each released profile (written from the original history) with a
profile written from the same interactions in reverse order. This script builds
the reversed history with the repository's own functions (the same reversal that
step 2 applies), renumbers the entries from [1], and asks the model for a new
profile with the project's standard profiling prompt. Profiles that share an
interaction history share one counterfactual profile.

The counterfactual profiles are inputs for run_ctf_evaluation.py and are not part
of the release; keep them outside the repository.

Usage:
    export OPENROUTER_API_KEY="xxxx"
    python causal_faithfulness/baselines/generate_counterfactual_profiles.py \
        --gt_file data/faithprofile_1021.jsonl --output counterfactual_profiles.jsonl
    python causal_faithfulness/baselines/generate_counterfactual_profiles.py --indices_file ids.json --output cf.jsonl
"""

import argparse
import json
import os
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from openrouter_client import DEFAULT_MODEL, chat, require_api
from bench_data_loader import GT_FILE, inference_fields, read_rows, render_history, split_history

PROFILE_PROMPT = """You will serve as an assistant to generate a natural language user profile based on the user's sequential interaction history to understand their interests.

Given USER HISTORY: {history}, where each interaction includes item attributes (like title, category), the user's sentiment (like, dislike, or neutral), and review text, analyze the history chronologically and summarize the user's preferences and behavior patterns.

Generate the profile with these rules:
1. a textual description of shifts in content and category focus over the sequence.
2. Do NOT hallucinate items, item details, or preferences not revealed in the input.
3. Keep the total length to a maximum of 200 words.
"""
MAX_PROFILE_WORDS = 400


def reversed_history(text):
    """The numbered entries of one history in reverse order, renumbered from [1]."""
    return render_history(list(reversed(split_history(text))))


def main():
    parser = argparse.ArgumentParser(description="Generate counterfactual profiles from reversed histories")
    parser.add_argument("--gt_file", type=Path, default=GT_FILE, help="Release JSONL")
    parser.add_argument("--indices_file", default=None, help="JSON list of source_index values (default: every profile)")
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL of counterfactual profiles")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--resume", action="store_true", help="Skip histories already present in the output")
    args = parser.parse_args()
    require_api()

    rows = [inference_fields(r) for r in read_rows(args.gt_file)]
    if args.indices_file:
        wanted = set(json.loads(Path(args.indices_file).read_text(encoding="utf-8")))
        rows = [r for r in rows if r["source_index"] in wanted]
    reversed_text = {}
    for row in rows:  # profiles on one history must share the same history text
        text = reversed_history(row["interaction_history_text"])
        if reversed_text.setdefault(row["history_id"], text) != text:
            raise ValueError(f"history_id {row['history_id']} maps to two histories")
    by_history = {}
    for row in rows:
        by_history.setdefault(row["history_id"], []).append(row)
    print(f"{len(rows)} profiles share {len(by_history)} distinct histories")

    done = {}
    if args.resume and args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if "profile" in r:
                    done[r["source_index"]] = inference_fields(r)
    selected = {r["source_index"]: r["history_id"] for r in rows}
    if not selected or any(selected.get(k) != v["history_id"] or v.get("generation_model") != args.model
                           for k, v in done.items()):
        raise ValueError("Empty selection or incompatible checkpoint. Use a fresh output path.")
    finished = {h for h, group in by_history.items() if all(r["source_index"] in done for r in group)}
    todo = [h for h in by_history if h not in finished]
    print(f"histories to generate: {len(todo)} (already done: {len(finished)})")

    lock = threading.Lock()

    def work(history_id):
        try:
            profile = chat(PROFILE_PROMPT.format(history=reversed_text[history_id]), model=args.model, max_tokens=1500)
            if not profile:
                raise ValueError("Empty model response")
            if len(profile.split()) > MAX_PROFILE_WORDS:
                raise ValueError(f"profile too long ({len(profile.split())} words)")
            return history_id, profile, None
        except Exception as exc:  # noqa: BLE001 - reported per history
            return history_id, None, f"{type(exc).__name__}: {exc}"

    failures = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        for i, future in enumerate(as_completed([executor.submit(work, h) for h in todo]), 1):
            history_id, profile, error = future.result()
            with lock:
                if profile:
                    for row in by_history[history_id]:
                        done[row["source_index"]] = {
                            "source_index": row["source_index"], "dataset": row["dataset"],
                            "profiling_model": row["profiling_model"], "generation_model": args.model,
                            "history_id": history_id, "profile": profile}
                else:
                    failures += 1
            if i % 25 == 0 or i == len(todo):
                print(f"  [{i}/{len(todo)}] histories done, {failures} failed", flush=True)

    fd, tmp = tempfile.mkstemp(dir=args.output.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for source_index in sorted(done):
            f.write(json.dumps(done[source_index], ensure_ascii=False) + "\n")
    os.replace(tmp, args.output)
    missing = [r["source_index"] for r in rows if r["source_index"] not in done]
    print(f"counterfactual profiles: {len(done)}/{len(rows)} written to {args.output}")
    if missing:
        raise SystemExit(f"{len(missing)} profiles missing; re-run with --resume to retry")


if __name__ == "__main__":
    main()
