from cmd import PROMPT
import json
import random
import numpy as np
import os
from collections import defaultdict
import hashlib
import time
import requests
from tqdm import tqdm

app = "xdata"
secret = "xdata#2023"

def llm_call(content):
    params = {
        "messages": [
            {"role": "user", "content": content}
        ],
        "temperature": 0,
        "max_tokens": 512,
        "n": 1,
        "presence_penalty": 0,
        "frequency_penalty": 0,
        "stream": False,
        "model": "gpt-4.1"
    }

# gpt-3.5-turbo 
# gpt-4-turbo 
# gpt-4o
# gpt-4o-mini
# GPT-4.1

# gpt-4.1 
# gpt-4.1-nano 
# o4-mini 
# deepseek-r1-ls-z2

    timestamp = int(time.time())
    param_str = json.dumps({'params': params})
    src_str = "{}{}{}{}".format(timestamp, secret, param_str, timestamp)
    signature_bytes = hashlib.sha256(src_str.encode('utf-8')).hexdigest().upper()

    headers = {"TIMESTAMP": str(timestamp), 'SIGNATURE': signature_bytes}
    url = 'http://api-skynetyu.woa.com/api/pub_api.access?api=chatgpt.completions_api&app={}'.format(app)
    
    try:
        response = requests.post(url=url, data=param_str, headers=headers)
        ret = json.loads(response.text)
        
        if "choices" not in ret:
            print(f"API Error: {response.text}")
            return ""
        else:
            return ret["choices"][0]["message"]["content"]
    except Exception as e:
        print(f"Exception: {e}")
        if 'response' in locals():
            print(f"Response: {response.text}")
        return ""


random.seed(0)
np.random.seed(0)


   
def create_prompt(interaction_history):    
    return f"""
You will serve as an assistant to generate a natural language user profile based on the user's sequential interaction history to understand their interests.

Given USER HISTORY: {interaction_history}, where each interaction includes item attributes (like title, category), the user's sentiment (like, dislike, or neutral), and review text, analyze the history chronologically and summarize the user's preferences and behavior patterns.

Generate the profile with these rules:
1. a textual description of shifts in content and category focus over the sequence.
2. Do NOT hallucinate items, item details, or preferences not revealed in the input.
3. Keep the total length to a maximum of 400 words.
"""


def load_user_data(file_path):
    user_data = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            sample = json.loads(line.strip())
            user_id = sample["user_id"]
            user_data[user_id] = sample
    return user_data

def load_existing_profiles(output_file):
    """Load existing profiles and identify valid/invalid ones"""
    if os.path.exists(output_file):
        with open(output_file, 'r', encoding='utf-8') as f:
            try:
                profiles = json.load(f)
                valid_profiles = []
                invalid_user_ids = set()
                
                for profile in profiles:
                    user_id = profile['user_id']
                    summary = profile['profile']
                    
                    # Check if profile is invalid
                    if summary == "No profile generated" or not summary.strip():
                        invalid_user_ids.add(user_id)
                    else:
                        valid_profiles.append(profile)
                
                print(f"Found {len(valid_profiles)} valid profiles")
                print(f"Found {len(invalid_user_ids)} invalid profiles (will regenerate)")
                return valid_profiles, invalid_user_ids
            except:
                return [], set()
    return [], set()

def save_profiles(profiles, output_file):
    """Save profiles to file"""
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(profiles, f, indent=4, ensure_ascii=False)


def main(
    data_file="/apdcephfs/share_303747097/chrisxxchen/my_project/userprofile-bench/datasets/TripAdvisor/train_with_labels_len70.jsonl",
    output_file="user_profiles/TripAdvisor_profiles_review+history_gpt4.1_semi.json",
    save_interval=10,
    rate_limit_seconds=5.0
):
    profiles, invalid_user_ids = load_existing_profiles(output_file)
    existing_valid_user_ids = set([p['user_id'] for p in profiles])
    
    # Load user data with history from jsonl files
    print(f"\nLoading user data from: {data_file}")
    user_data = load_user_data(data_file)
    print(f"Loaded data for {len(user_data)} users")
    
    remaining_users = []
    for user_id in user_data.keys():
       if user_id not in existing_valid_user_ids or user_id in invalid_user_ids:
           remaining_users.append(user_id)
    
    if len(remaining_users) > 1000:
        remaining_users = remaining_users[:1000]
        print(f"限制处理前1000个用户，从{len(user_data)}个用户中选择")
    
    if not remaining_users:
       print("\nAll users already have valid profiles!")
       return
    
    for idx, user_id in enumerate(tqdm(remaining_users, desc="Generating profiles")):
        user_sample = user_data.get(user_id, {})
        interaction_history = []
        
        history_titles = user_sample.get("historyList", [])
        history_reviews = user_sample.get("reviewList", [])
        history_categories = user_sample.get("cityList", [])
        history_ratings = user_sample.get("ratingList", [])
        
        if len(history_titles) > 10:
            history_titles = history_titles[:-10]
            history_reviews = history_reviews[:-10]
            history_categories = history_categories[:-10]
            history_ratings = history_ratings[:-10] if len(history_ratings) > 10 else history_ratings
        
        for i, title in enumerate(history_titles):
            review = history_reviews[i] if i < len(history_reviews) else ""
            category = history_categories[i] if i < len(history_categories) else []
            rating = history_ratings[i] if i < len(history_ratings) else "N/A"
            
            if rating != "N/A":
                if rating > 3:
                    sentiment = "like"
                elif rating == 3:
                    sentiment = "neutral"
                else:
                    sentiment = "dislike"
            else:
                sentiment = "unknown"
            
            parts = [f"Title: {title}"]

            if "|" in category:
                category_str = category.split('|')[-1].strip()
            else:
                category_str = category
            parts.append(f"Category: {category_str}")
            
            parts.append(f"Sentiment: {sentiment}")
            
            if review:
                sentences = review.split('.')
                if len(sentences) >= 2:
                    first_two_sentences = []
                    for sentence in sentences:
                        sentence = sentence.strip()
                        if sentence:
                            first_two_sentences.append(sentence)
                            if len(first_two_sentences) == 2:
                                break
                    review_text = '. '.join(first_two_sentences) + '.' if first_two_sentences else review
                else:
                    review_text = review
                parts.append(f"Review: {review_text}")
            
            item_info = "- " + " | ".join(parts)
            interaction_history.append(item_info)
        
        interaction_history_str = "\n".join(interaction_history) if interaction_history else ""
        
        prompt = create_prompt(interaction_history_str)
        # Call API with retry
        max_retries = 1
        content = ""
        
        for retry in range(max_retries):
            try:
                content = llm_call(prompt)
                if content:
                    break
                time.sleep(2)
            except Exception as e:
                print(f"\nRetry {retry + 1}/{max_retries} for user {user_id}: {e}")
                time.sleep(2)
        
    
        summary = content.strip()
        
        print(f"\nSummary for user {user_id}:\n{summary}")
        
        profiles.append({
            "user_id": user_id,
            "profile": summary
        })
        
        if (idx + 1) % save_interval == 0:
            save_profiles(profiles, output_file)
            print(f"\nCheckpoint saved: {len(profiles)} profiles")
        
        time.sleep(rate_limit_seconds)
    
    save_profiles(profiles, output_file)    
    valid_count = sum(1 for p in profiles if p['profile'] != "No profile generated" and p['profile'].strip())
    invalid_count = len(profiles) - valid_count
    
    print(f"Valid profiles: {valid_count}, Invalid profiles: {invalid_count}")


if __name__ == "__main__":
    import fire
    fire.Fire(main)


