#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
从 merged_all_judged.json 中为 D1-D5 每个维度选取最典型的 unfaithful example。
选取策略：该维度分数最低（最 unfaithful），同分时选 confidence 最高的。
输出一个精简 JSON，用于可视化展示。
"""

import json
from pathlib import Path

INPUT = Path(__file__).parent / "merged_all_judged.json"
OUTPUT = Path(__file__).parent / "unfaithful_examples_for_vis.json"

DIM_KEYS = {
    "D1": "D1_preference_hallucination",
    "D2": "D2_direct_contradiction",
    "D3": "D3_temporal_inconsistency",
    "D4": "D4_behavioral_exaggeration",
    "D5": "D5_stereotypical_bias",
}

DIM_LABELS = {
    "D1": "Preference Hallucination",
    "D2": "Direct Contradiction",
    "D3": "Temporal Inconsistency",
    "D4": "Behavioral Exaggeration",
    "D5": "Stereotypical Bias",
}


def main():
    with open(INPUT, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 为每个维度找最典型的 unfaithful 样例
    best = {}  # dim -> (score, -confidence, entry)
    for entry in data:
        judge = entry.get("judge_output")
        if not judge:
            continue
        for dim, key in DIM_KEYS.items():
            info = judge.get(key)
            if not info:
                continue
            score = info["score"]
            conf = info.get("confidence", 0)
            evidence = info.get("evidence", "")
            # 跳过 evidence 中明显标注错误的（说 None found 但分低）
            ev_lower = evidence.lower().strip()
            if score <= 2 and ("none found" in ev_lower
                              or ev_lower.startswith("profile makes no ungrounded")
                              or ev_lower.startswith("no ungrounded")):
                continue
            # 选 score 最低的；同分选 confidence 最高的
            if dim not in best or (score, -conf) < (best[dim][0], best[dim][1]):
                best[dim] = (score, -conf, entry)

    results = []
    for dim in ["D1", "D2", "D3", "D4", "D5"]:
        if dim not in best:
            continue
        _, _, entry = best[dim]
        judge = entry["judge_output"]
        dim_info = judge[DIM_KEYS[dim]]

        # 截取 profile 前 200 字符作为摘要
        profile_snippet = entry["profile"][:300] + "..."

        results.append({
            "dimension": dim,
            "dimension_label": DIM_LABELS[dim],
            "score": dim_info["score"],
            "confidence": dim_info["confidence"],
            "evidence": dim_info["evidence"],
            "user_id": entry["user_id"],
            "dataset": entry.get("dataset", "unknown"),
            "profiling_model": entry.get("profiling_model", "unknown"),
            "profile_snippet": profile_snippet,
            "all_scores": {
                d: judge[k]["score"] for d, k in DIM_KEYS.items() if k in judge
            },
        })

    with open(OUTPUT, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"Selected {len(results)} unfaithful examples → {OUTPUT}")
    print()
    for r in results:
        print(f"  {r['dimension']} ({r['dimension_label']}): "
              f"score={r['score']}, conf={r['confidence']:.2f}, "
              f"dataset={r['dataset']}, model={r['profiling_model']}")
        print(f"    Evidence: {r['evidence'][:120]}...")
        print()


if __name__ == "__main__":
    main()
