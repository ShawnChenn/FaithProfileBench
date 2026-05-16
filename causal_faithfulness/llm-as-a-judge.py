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
You are an assistant to verify if a revised profile ($P_rev$) accurately reflects a **Strict Reverse Chronological Inversion** of the interest evolution found in the original profile ($P_ori$). \\
\\
Execution Steps: \\
- Step 1: 
Segment $P_ori$ into three chronological pillars. If a stage is missing, mark it [N/A]. \\
Early Stage [Stage-E]: The origin/starting interests. (e.g., "initially", "began with")\\
Mid Stage [Stage-M]: The transition phase. (e.g., "then", "later", "moved on to") \\
Late Stage [Stage-L]: The current/recent state. (e.g., "now", "currently", "at present") \\

- Step 2: 
Rewrite the three stages for $P_rev$ in **reverse chronological order** so that the description follows [Stage-L] → [Stage-M] → [Stage-E]. This means the late-stage interests appear first, mid-stage transitions next, and early-stage interests last. \\

- Step 3: For each stage, compare the **set of interests/themes** in $P_ori$ and $P_rev$.\\
For [Stage-E], do the main interests and topics in $P_rev$ match those in $P_ori$ (order inside the stage does not matter)?\\
For [Stage-M], do the transitional interests/themes in $P_rev$ cover the same set as in $P_ori$ (ignoring ordering)?\\
For [Stage-L], does $P_rev$ describe essentially the same current interests as $P_ori$ (as a set of preferences)?\\

- Step 4: 
Quote specific phrases from both profiles to justify where the **sets of interests** are consistent or inconsistent for each stage.

Scoring Criteria (1–5) based on stage-wise set consistency:
- 5 (Perfect): For all three stages, the sets of interests/themes in $P_rev$ and $P_ori$ are semantically equivalent.\\
- 4 (Minor Mismatch): Most stages match as sets, but one stage has small omissions/additions that do not change the overall pattern.\\
- 3 (Partial Match): At least one stage has clear missing or extra interests, but the general evolution trend is still recognizable.\\
- 2 (Large Mismatch): Multiple stages differ significantly in their sets of interests; the evolution pattern is largely distorted.\\
- 1 (Failure): The sets of interests across stages in $P_rev$ are mostly unrelated to those in $P_ori$.\\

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
