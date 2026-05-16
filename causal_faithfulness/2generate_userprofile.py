#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json
import time
from pathlib import Path
import requests

PROMPTS_FILE = "./Yelp_user_prompts.json"
OUT_FILE = "./Yelp_profiles_from_prompts.json"
NUM_SAMPLES = 5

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

def load_prompts(prompt_file):
    with open(prompt_file, "r", encoding="utf-8") as f:
        return json.load(f)

def main():
    prompt_records = load_prompts(PROMPTS_FILE)
    print(f"Loaded {len(prompt_records)} prompts from {PROMPTS_FILE}")

    output = []

    for rec in prompt_records:
        user_id = rec.get("user_id")
        prompt = rec.get("prompt", "") or ""

        for i in range(NUM_SAMPLES):
            profile = call_venus_api(prompt)
            output.append({
                "user_id": user_id,
                "sample_id": i + 1,
                "prompt": prompt,
                "profile": profile,
            })

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(output)} profiles to {OUT_FILE}")

if __name__ == "__main__":
    main()
