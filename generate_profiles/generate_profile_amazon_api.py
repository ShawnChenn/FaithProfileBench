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
        "max_tokens": 256,
        "n": 1,
        "presence_penalty": 0,
        "frequency_penalty": 0,
        "stream": False,
        "model": "gpt-4.1"
    }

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


def create_prompt(reviews, interaction_history):
    """Create prompt from reviews and interaction history"""
    nl = "\n"
    if interaction_history and reviews:
        return f"""Summarize in a single paragraph using the first person my general movie and tv preferences based on my reviews and interaction history. Do not mention the word reviews.
Interaction History (sorted chronologically from oldest to most recent):
{interaction_history}
Reviews:
{nl.join(reviews)}
Summary:"""
   


def load_test_sequences(test_file):
    """Load test sequences from generated test file"""
    print(f"Loading test sequences from: {test_file}")
    test_sequences = []
    
    with open(test_file, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line.strip())
            test_sequences.append({
                'user_id': data['user_id'],
                'historyList': data['historyList']
            })
    
    print(f"Loaded {len(test_sequences)} test sequences")
    return test_sequences


def load_user_sequences(data_files):
    """Load complete user sequences from multiple files"""
    user_sequences = {}
    
    for split in ["train", "val"]:
        file_path = data_files.get(split)
        if file_path and os.path.exists(file_path):
            print(f"Loading {split} data from: {file_path}")
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    interaction = json.loads(line.strip())
                    user_id = interaction["user"]
                    if user_id not in user_sequences:
                        user_sequences[user_id] = []
                    user_sequences[user_id].append(interaction)
    
    # Sort each user's interactions by timestamp
    for user_id in user_sequences:
        user_sequences[user_id].sort(key=lambda x: x.get("unixReviewTime", 0))
    
    return user_sequences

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
    test_file="datasets/Amazon/MoviesAndTV/test_with_candidates.jsonl",
    train_file="datasets/Amazon/MoviesAndTV/train.jsonl",
    val_file="datasets/Amazon/MoviesAndTV/validation.jsonl",
    k_best_file="user_profiles/amazon_k_best_features.json",
    output_file="user_profiles/amazon_profiles_review+history_gpt4.1_withreview.json",
    output_file2="user_profiles/amazon_profiles_review+history_gpt4.1_withreview_v2.json",
    max_history=20,
    save_interval=10,
    rate_limit_seconds=5.0
):
    profiles, invalid_user_ids = load_existing_profiles(output_file)
    existing_valid_user_ids = set([p['user_id'] for p in profiles])
    # Load test sequences (without candidates)
    test_sequences = load_test_sequences(test_file)
    
    # Load complete user sequences from train and val files
    data_files = {
        "train": train_file,
        "val": val_file
    }
    print(f"\nLoading complete user sequences...")
    user_sequences = load_user_sequences(data_files)
    print(f"Loaded sequences for {len(user_sequences)} users")
    
    # Load k_best_features for reviews
    print(f"\nLoading k_best features from: {k_best_file}")
    k_best_data = {}
    if os.path.exists(k_best_file):
        with open(k_best_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            for user in data:
                k_best_data[user["user_id"]] = user["k_best_data"]
        print(f"Loaded k_best data for {len(k_best_data)} users")
    else:
        print(f"Warning: {k_best_file} not found, using only interaction history")
    
    
    remaining_sequences = []
    for seq in test_sequences:
        user_id = seq['user_id']
        # Process if: not in valid profiles OR in invalid list (need regeneration)
        if user_id not in existing_valid_user_ids or user_id in invalid_user_ids:
            remaining_sequences.append(seq)
    
    if not remaining_sequences:
        print("\nAll users already have valid profiles!")
        return
    
    for idx, seq in enumerate(tqdm(remaining_sequences, desc="Generating profiles")):
        user_id = seq['user_id']
        history = seq['historyList'][-max_history:]
        
        # Get reviews from k_best_features
        reviews = []
        if user_id in k_best_data:
            for feature in k_best_data[user_id][:5]:
                max_len = 5 if len(feature["reviews"]) > 5 else len(feature["reviews"])
                for review in feature["reviews"][:max_len]:
                    reviews.append(f"- {review}")
        
        # Get complete interaction history from user sequences
        user_interactions = user_sequences.get(user_id, [])
        interaction_history = []
        for item in user_interactions[-20:]:
            title = item.get('title', f"Unknown Title (ASIN: {item.get('item', 'N/A')})")
            rating = item.get('label', 'N/A')
            interaction_history.append(f"- {title} - {rating}/5")
        
        # If no interaction history from train, use test sequence history
        if not interaction_history:
            for i, title in enumerate(history, 1):
                interaction_history.append(f"{i}. {title}")
        
        interaction_history_str = "\n".join(interaction_history)
        
        # Create prompt with reviews and history
        prompt = create_prompt(reviews, interaction_history_str)
        
        # Call API with retry
        max_retries = 3
        content = ""
        
        for retry in range(max_retries):
            try:
                content = llm_call(prompt)
                if content:
                    break
                time.sleep(1)
            except Exception as e:
                print(f"\nRetry {retry + 1}/{max_retries} for user {user_id}: {e}")
                time.sleep(2)
        
        # Process result
        summary = content.strip().replace("\n", " ").replace("</s>", "")
        
        if not summary:
            summary = "No profile generated"
            print(f"\nWarning: Empty profile for user {user_id}")
        
        # If regenerating an invalid profile, remove the old one
        if user_id in invalid_user_ids:
            profiles = [p for p in profiles if p['user_id'] != user_id]
        
        # Add to profiles
        profiles.append({
            "user_id": user_id,
            "profile": summary
        })
        
        # Save checkpoint at intervals
        if (idx + 1) % save_interval == 0:
            save_profiles(profiles, output_file)
            print(f"\nCheckpoint saved: {len(profiles)} profiles")
        
        # Rate limiting: wait between API calls
        time.sleep(rate_limit_seconds)
    
    # Final save
    save_profiles(profiles, output_file2)
    
    # Final statistics
    valid_count = sum(1 for p in profiles if p['profile'] != "No profile generated" and p['profile'].strip())
    invalid_count = len(profiles) - valid_count


if __name__ == "__main__":
    import fire
    fire.Fire(main)

