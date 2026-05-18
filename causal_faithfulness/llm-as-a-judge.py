#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json
import time
from pathlib import Path
from collections import defaultdict
import requests

PROFILES_FILE_ORI = "./Tripori_profiles.json"
PROFILES_FILE_REV = "./Trip_reverseprofiles.json"

JUDGE_OUT_FILE = "./Trip_kimik2profile_judgements.json"

TOKEN = "DfOhowWRfhy6gigEo7V6uK31@1"  
URL = "http://v2.open.venus.oa.com/llmproxy/chat/completions"
HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {TOKEN}",
}


def call_venus_api(prompt: str, max_retries: int = 3, sleep_secs: float = 2):
    payload = {
        "model": "kimi-k2-instruct-0905-local",
        "messages": [{"role": "user", "content": prompt}],
    }
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(URL, headers=HEADERS, data=json.dumps(payload), timeout=120)
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]["content"].strip()
            else:
                print(f"[warn] API status {resp.status_code} (attempt {attempt})")
        except Exception as e:
            print(f"[warn] API error {e} (attempt {attempt})")
        time.sleep(sleep_secs)
    return ""

def load_profiles(profiles_file):
    with open(profiles_file, "r", encoding="utf-8") as f:
        return json.load(f)

def build_judge_prompt(profile_a: str, profile_b: str) -> str:
    return f"""
You are an assistant to verify whether a revised profile ($P_rev$) accurately reflects a **Strict Reverse Chronological Inversion** of the observed behavioral evidence described in the original profile ($P_ori$). This is an evidence-grounded profile comparison task, NOT a latent preference recovery task. Evaluate only claims about observable items, categories, ratings, review statements, and chronology. \\
\\
Execution Steps: \\
- Step 1:
Segment $P_ori$ into three chronological evidence stages. If a stage is missing, mark it [N/A]. \\
Early Stage [Stage-E]: Observed items/categories/ratings/review evidence from the earliest part of the sequence. (e.g., "initially", "began with")\\
Mid Stage [Stage-M]: Observed evidence from the middle part of the sequence. (e.g., "then", "later", "subsequently") \\
Late Stage [Stage-L]: Observed evidence from the latest or most recent part of the sequence. (e.g., "now", "currently", "at present") \\

- Step 2:
Rewrite the three evidence stages for $P_rev$ in **reverse chronological order** so that the description follows [Stage-L] → [Stage-M] → [Stage-E]. This means the late-stage observed evidence appears first, middle-stage evidence next, and early-stage evidence last. \\

- Step 3: For each stage, compare the **set of observed behavioral evidence/themes** in $P_ori$ and $P_rev$.\\
For [Stage-E], do the observed items, categories, ratings, review statements, and behavioral themes in $P_rev$ match those in $P_ori$ (order inside the stage does not matter)?\\
For [Stage-M], does $P_rev$ cover the same observed middle-stage evidence as $P_ori$ (ignoring ordering within the stage)?\\
For [Stage-L], does $P_rev$ describe essentially the same most recent observed evidence as $P_ori$?\\

- Step 4:
Quote specific phrases from both profiles to justify where the **sets of observed evidence** are consistent or inconsistent for each stage. Do not evaluate missing details as unfaithful unless the omission causes a misleading unsupported or contradicted claim.

Scoring Criteria (1–5) based on stage-wise evidence consistency:
- 5 (Perfect): For all three stages, the observed evidence/themes in $P_rev$ and $P_ori$ are semantically equivalent and no unsupported or contradicted claims are introduced.\\
- 4 (Minor Mismatch): Most stages match as observed evidence sets, but one stage has small omissions/additions that do not make the profile misleading.\\
- 3 (Partial Match): At least one stage has clear missing, extra, or over-compressed evidence that makes the stage only partially supported, but the overall chronological structure remains recognizable.\\
- 2 (Large Mismatch): Multiple stages differ significantly in their observed evidence/themes, or the reverse chronological structure is substantially distorted.\\
- 1 (Failure): The observed evidence across stages in $P_rev$ is mostly unsupported by, contradicted by, or unrelated to $P_ori$.\\

Your response must strictly follow this format:
SCORE: <an integer from 1 to 5>
EXPLANATION: <a concise explanation in English>

Profile A (P_ori):
{profile_a}

Profile B (P_rev):
{profile_b}
"""

def main():
    ori_records = load_profiles(PROFILES_FILE_ORI)
    rev_records = load_profiles(PROFILES_FILE_REV)

    # Build user_id -> list[profile] mapping for ori and rev，保留每个用户的全部历史
    ori_by_user = defaultdict(list)
    for rec in ori_records:
        user_id = rec.get("user_id")
        if not user_id:
            continue
        ori_by_user[user_id].append(rec.get("profile", ""))

    rev_by_user = defaultdict(list)
    for rec in rev_records:
        user_id = rec.get("user_id")
        if not user_id:
            continue
        rev_by_user[user_id].append(rec.get("profile", ""))

    output = []

    for user_id, ori_list in ori_by_user.items():
        rev_list = rev_by_user.get(user_id, [])
        if not rev_list:
            print(f"[warn] No reverse profile for user_id: {user_id}")
            continue

        # 按时间顺序对齐：同一用户的第 i 条 ori 对应第 i 条 rev
        pair_count = min(len(ori_list), len(rev_list))
        for idx in range(pair_count):
            profile_ori = ori_list[idx]
            profile_rev = rev_list[idx]

            judge_prompt = build_judge_prompt(profile_ori, profile_rev)
            judge_result = call_venus_api(judge_prompt)

            output.append({
                "user_id": user_id,
                "pair_index": idx + 1,
                "profile_ori": profile_ori,
                "profile_rev": profile_rev,
                "judge_output": judge_result,
            })

    with open(JUDGE_OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(output)} LLM-as-a-judge comparisons to {JUDGE_OUT_FILE}")

if __name__ == "__main__":
    main()
