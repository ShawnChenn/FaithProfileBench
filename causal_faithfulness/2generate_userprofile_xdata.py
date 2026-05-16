#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json
import time
import hashlib
from pathlib import Path
import requests
import tiktoken

CF_FILES = [
    "./Yelp_counterfactual_histories4.json",  # remove dish quality
]
OUT_FILE = "./Yelp_profiles_original_and_cfdish_xdata.json"
PROMPT_STATS_FILE = "./Yelp_prompt_statistics_xdata.json"
ORI_SAMPLES = 5
CF_SAMPLES = 5

# xdata API credentials
APP = "xdata"
SECRET = "xdata#2023"
API_URL = 'http://api-skynetyu.woa.com/api/pub_api.access?api=chatgpt.completions_api&app={}'.format(APP)

# Initialize tokenizer for GPT-4
try:
    TOKENIZER = tiktoken.encoding_for_model("gpt-4")
except:
    TOKENIZER = tiktoken.get_encoding("cl100k_base")

def count_tokens(text: str) -> int:
    """Count tokens using GPT-4 tokenizer"""
    try:
        return len(TOKENIZER.encode(text))
    except:
        return 0

def profile_generation_prompt(interaction_history: str) -> str:
    return f"""
You will serve as an assistant to generate a natural language user profile based on the user's sequential interaction history to understand their interests.

Given USER HISTORY: {interaction_history}, where each interaction includes item attributes (like title, category), the user's sentiment (like, dislike, or neutral), and review text, analyze the history chronologically and summarize the user's preferences and behavior patterns.

Generate the profile with these rules:
1. a textual description of shifts in content and category focus over the sequence.
2. Do NOT hallucinate items, item details, or preferences not revealed in the input.
3. Keep the total length to a maximum of 200 words.
"""

def llm_call(content, model="gpt-4.1", max_retries=3, sleep_secs=2):
    """Call xdata API with retry logic."""
    params = {
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": 512,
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
            src_str = "{}{}{}{}".format(timestamp, SECRET, param_str, timestamp)
            signature_bytes = hashlib.sha256(src_str.encode('utf-8')).hexdigest().upper()
            headers = {"TIMESTAMP": str(timestamp), 'SIGNATURE': signature_bytes}
            
            response = requests.post(url=API_URL, data=param_str, headers=headers, timeout=120)
            ret = json.loads(response.text)
            
            if "choices" in ret:
                return ret["choices"][0]["message"]["content"].strip()
        except Exception as e:
            if attempt == max_retries:
                print(f"[error] API failed after {max_retries} attempts: {e}")
        
        if attempt < max_retries:
            time.sleep(sleep_secs)
    
    return ""

def load_cf_records(cf_files):
    all_cf = []
    for cf_path in cf_files:
        p = Path(cf_path)
        if p.exists():
            with p.open("r", encoding="utf-8") as f:
                all_cf.extend(json.load(f))
    return all_cf

def main():
    cf_records = load_cf_records(CF_FILES)
    print(f"Loaded {len(cf_records)} counterfactual records")

    orig_profile_cache = {}
    cf_profile_cache = {}
    output = []
    prompt_stats = []

    for idx, rec in enumerate(cf_records):
        user_id = rec.get("user_id")
        orig_hist = rec.get("interaction_history", "") or ""
        cf_hist = rec.get("counterfactual_interaction_history", "") or ""

        print(f"[{idx+1}/{len(cf_records)}] Processing user: {user_id}")

        if user_id not in orig_profile_cache:
            prompt = profile_generation_prompt(orig_hist)
            prompt_tokens = count_tokens(prompt)
            
            prompt_stats.append({
                "user_id": user_id,
                "variant": "original",
                "prompt": prompt,
                "prompt_token_count": prompt_tokens,
                "interaction_history_length": len(orig_hist),
                "interaction_history": orig_hist
            })
            
            profiles = []
            for i in range(ORI_SAMPLES):
                prof = llm_call(prompt)
                profiles.append(prof)
                output.append({
                    "user_id": user_id,
                    "variant": "original",
                    "sample_id": i + 1,
                    "interaction_history": orig_hist,
                    "profile": prof,
                })
            orig_profile_cache[user_id] = profiles

        if user_id not in cf_profile_cache:
            cf_prompt = profile_generation_prompt(cf_hist)
            cf_prompt_tokens = count_tokens(cf_prompt)
            
            prompt_stats.append({
                "user_id": user_id,
                "variant": "counterfactual",
                "prompt": cf_prompt,
                "prompt_token_count": cf_prompt_tokens,
                "interaction_history_length": len(cf_hist),
                "cf_history": cf_hist
            })
            
            cf_profiles = []
            for i in range(CF_SAMPLES):
                cf_profile = llm_call(cf_prompt)
                cf_profiles.append(cf_profile)
                output.append({
                    "user_id": user_id,
                    "variant": "counterfactual",
                    "sample_id": i + 1,
                    "cf_history": cf_hist,
                    "cf_profile": cf_profile,
                })
            cf_profile_cache[user_id] = cf_profiles

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    with open(PROMPT_STATS_FILE, "w", encoding="utf-8") as f:
        json.dump(prompt_stats, f, ensure_ascii=False, indent=2)

    ori_tokens = [s["prompt_token_count"] for s in prompt_stats if s["variant"] == "original"]
    cf_tokens = [s["prompt_token_count"] for s in prompt_stats if s["variant"] == "counterfactual"]
    
    print(f"\n{'='*60}")
    print(f"Results saved:")
    print(f"  - Profiles: {OUT_FILE} ({len(output)} records)")
    print(f"  - Prompts:  {PROMPT_STATS_FILE} ({len(prompt_stats)} records)")
    print(f"  - Users:    {len(orig_profile_cache)}")
    print(f"\nToken Statistics:")
    if ori_tokens:
        print(f"  Original:       {sum(ori_tokens)/len(ori_tokens):.0f} avg (min={min(ori_tokens)}, max={max(ori_tokens)})")
    if cf_tokens:
        print(f"  Counterfactual: {sum(cf_tokens)/len(cf_tokens):.0f} avg (min={min(cf_tokens)}, max={max(cf_tokens)})")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
