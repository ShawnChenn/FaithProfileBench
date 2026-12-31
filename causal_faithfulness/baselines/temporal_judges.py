#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""LLM judges for temporal unfaithfulness (P4, P5) in generated user profiles.

Three judges, all through the shared OpenRouter client:

  Direct-Judge  one question and a JSON answer {"P4": .., "P5": ..}
  CoT-Judge     the same question after explicit step-by-step reasoning
  Step-Judge    the temporal Step-Judge of ctf_stepjudge_baseline.py: temporal
                claims are extracted and verified against the whole history,
                then aggregated into P4 / P5 with a severity gate

Each judge labels every profile of the release (or of a JSON list of
``source_index`` values). The output is a JSON file with one row per profile:
``source_index``, ``dataset``, and the predicted ``P4`` / ``P5``.

Usage:
    export OPENROUTER_API_KEY="xxxx"
    python causal_faithfulness/baselines/temporal_judges.py --methods direct cot step
    python causal_faithfulness/baselines/temporal_judges.py --methods direct --indices_file ids.json
    python causal_faithfulness/baselines/temporal_judges.py --evaluate judges.json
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
from bench_data_loader import GT_FILE, inference_fields, read_rows

import ctf_stepjudge_baseline as temporal_step

SYSTEM = (
    "You are an expert annotator for user-profile faithfulness evaluation. "
    "You assess whether a generated profile is grounded in the interaction history "
    "by checking for five unfaithfulness patterns: content hallucination, behavioral "
    "overgeneralization, unsupported attribution, temporal event distortion, and "
    "unsupported temporal evolution. Reply concisically."
)
TEMPORAL_PATTERNS = """1. **Temporal Event Distortion (P4)**: A statement in the profile asserts a temporal order or direction that the interaction history contradicts: it says that one thing came before or after another, or was early or recent, where the history shows the opposite.
2. **Unsupported Temporal Evolution (P5)**: A statement asserts a shift, trend or progression that the sequential evidence does not support.

Keep the two patterns apart. P4 requires that the order a statement asserts is contradicted by the history. A statement that describes a shift the history does not support is P5, not P4, even when the shift is exaggerated or fabricated; if the order it states still matches the history, P4 does not apply."""

FINAL_LINE = 'Final answer: {{"P4": true or false, "P5": true or false}}'


def _prompt(row, reasoning):
    """The two-pattern question for one profile, with or without the reasoning steps."""
    steps = ""
    if reasoning:
        steps = """
Think step by step:
1. List the statements in the profile that make a claim about time or order: shifts, trends, progressions, what happened early or recently, or claims that behaviour stayed consistent.
2. For each statement, check it against the chronological order of the numbered history entries and say whether the order it asserts matches (cite the entries you rely on).
3. Decide the two flags separately. Set P4 to true only if some statement asserts an order that Step 2 found contradicted by the history; a statement that is merely unsupported is not P4. Set P5 to true if some statement asserts a shift or trend that the history does not support. The two flags are independent: either, both or neither may be true.
"""
    return f"""Assess whether the GENERATED PROFILE exhibits either of the two temporal unfaithfulness patterns below, judged against the INTERACTION HISTORY.

{TEMPORAL_PATTERNS}

## GENERATED PROFILE:
{row['profile']}

## INTERACTION HISTORY:
{row['history']}
{steps}
{"End your reply with exactly one line:" if reasoning else "Reply with ONLY one JSON object:"}
{FINAL_LINE if reasoning else '{"P4": true or false, "P5": true or false}'}"""


def _as_flag(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1")
    raise ValueError("P4 / P5 flags must be booleans")


def _objects(text):
    """Complete JSON objects in a model answer, in order of appearance."""
    for start in (m.start() for m in __import__("re").finditer(r"\{", text)):
        depth = 0
        for i in range(start, len(text)):
            depth += (text[i] == "{") - (text[i] == "}")
            if depth == 0:
                try:
                    obj = json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    break
                if isinstance(obj, dict):
                    yield obj
                break


def judge(method, row, model):
    """Predicted P4 / P5 flags for one profile."""
    if method == "step":
        prompt = temporal_step.TEMPORAL_VERIFY_PROMPT.format(profile=row["profile"], history=row["history"])
        raw = chat(prompt, model=model, system_prompt=temporal_step.SYSTEM_PROMPT, max_tokens=4096)
        parsed = temporal_step.parse_verification_result(raw)
        if parsed is None:
            raise ValueError("Unparseable model response")
        verdict = temporal_step.aggregate_temporal_verdict(parsed)
        return {"P4": bool(verdict["P4_pred"]), "P5": bool(verdict["P5_pred"])}
    raw = chat(_prompt(row, reasoning=(method == "cot")), model=model, system_prompt=SYSTEM, max_tokens=8192)
    answers = [o for o in _objects(raw) if {"P4", "P5"} <= set(o)]
    if not answers:
        raise ValueError("Unparseable model response")
    # CoT: the final-answer line is the last object; Direct: the only object
    final = answers[-1] if method == "cot" else answers[0]
    return {"P4": _as_flag(final["P4"]), "P5": _as_flag(final["P5"])}


def evaluate(path, gt_file=GT_FILE):
    """P4 / P5 / Temporal F1 of the positive class for each judge output file."""
    from sklearn.metrics import f1_score
    release = {r["source_index"]: r for r in read_rows(gt_file)}
    rows = json.loads(Path(path).read_text(encoding="utf-8"))["results"]
    print(f"{'Method':<14}{'P4':>7}{'P5':>7}{'Temporal':>10}")
    print(f"{'judged':<14}", end="")
    for key, y in (("P4", [int(release[r["source_index"]]["P4"]) for r in rows]),
                   ("P5", [int(release[r["source_index"]]["P5"]) for r in rows]),
                   ("Temporal", [int(release[r["source_index"]]["P4"] or release[r["source_index"]]["P5"]) for r in rows])):
        predicted = [int(bool(r[key])) if key != "Temporal" else int(r["P4"] or r["P5"]) for r in rows]
        print(f"{f1_score(y, predicted):>{7 if key != 'Temporal' else 10}.3f}", end="")
    print(f"   ({len(rows)} profiles)")


def main():
    parser = argparse.ArgumentParser(description="LLM judges for temporal unfaithfulness (P4, P5)")
    parser.add_argument("--methods", nargs="+", default=["direct", "cot", "step"], choices=["direct", "cot", "step"])
    parser.add_argument("--indices_file", default=None, help="JSON list of source_index values to judge")
    parser.add_argument("--gt_file", type=Path, default=GT_FILE, help="Release JSONL")
    parser.add_argument("--output_dir", type=Path, default=Path("benchmark_results/temporal_judges"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--evaluate", nargs="+", default=None, help="Judge output files to evaluate")
    parser.add_argument("--resume", action="store_true", help="Skip profiles already in the output file")
    args = parser.parse_args()
    if args.evaluate:
        for path in args.evaluate:
            print(Path(path).name)
            evaluate(path, args.gt_file)
        return
    require_api()

    rows = [dict(inference_fields(r), history=r["interaction_history_text"]) for r in read_rows(args.gt_file)]
    if args.indices_file:
        wanted = set(json.loads(Path(args.indices_file).read_text(encoding="utf-8")))
        rows = [r for r in rows if r["source_index"] in wanted]
    selected = {row["source_index"] for row in rows}
    if not selected:
        raise ValueError("No matching profiles")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    for method in args.methods:
        out = args.output_dir / f"{method}.json"
        done = {}
        if args.resume and out.exists():
            saved = json.loads(out.read_text(encoding="utf-8"))
            done = {r["source_index"]: r for r in saved["results"]}
            if not done.keys() <= selected or saved["metadata"]["model"] != args.model:
                raise ValueError("Checkpoint contains a different model or profile set")
        for previous in done.values():
            previous.pop("gt_label", None)
        todo = [r for r in rows if r["source_index"] not in done]

        def work(row):
            try:
                flags = judge(method, row, args.model)
                return {"source_index": row["source_index"], "dataset": row["dataset"],
                        "P4": flags["P4"], "P5": flags["P5"]}, None
            except Exception as exc:  # noqa: BLE001 - reported per profile
                return None, f"{type(exc).__name__}: {exc}"

        failures = 0
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            for i, future in enumerate(as_completed([executor.submit(work, r) for r in todo]), 1):
                result, error = future.result()
                with lock:
                    if result:
                        done[result["source_index"]] = result
                    else:
                        failures += 1
                if i % 50 == 0 or i == len(todo):
                    print(f"  [{method}] {i}/{len(todo)} done={len(done)} failed={failures}", flush=True)
        results = [done[s] for s in sorted(done)]
        # atomic write: the output is always a complete file
        fd, tmp = tempfile.mkstemp(dir=args.output_dir, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"metadata": {"method": method, "model": args.model}, "results": results}, f, indent=1)
        os.replace(tmp, out)
        print(f"[saved] {out} ({len(results)} profiles, {failures} failures; re-run with --resume to retry)")
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
