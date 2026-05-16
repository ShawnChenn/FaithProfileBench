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
        "max_tokens": 256,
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
    """Create prompt from reviews and interaction history"""
    
    instruction = """You will serve as an assistant to help me generate a user profile based on this user's sentiments history to better understand this user's interest and thus predict his/her sentiment about a target item. I will provide you with some behavior history of the user in this format: [item attributes and sentiment]. The user profile you generate should contain as much useful content as possible to help predict the user's sentiment towards a new business.

IMPORTANT: Put your final answer inside <answer></answer> tags. The final summary must be wrapped in these tags.

"""
    
    if interaction_history:
        return f"""{instruction}USER HISTORY:
{interaction_history}

PROFILE YOU GENERATE:
<answer>
[Your generated profile here]
</answer>"""
   
def create_prompt_narrative(interaction_history):    
    return f"""
You are writing user profile on how the user's preferences have changed over time.

USER HISTORY:
{interaction_history}

Write a concise, chronological summary of how the user's preferences evolved.

Rules:
- Do NOT hallucinate items, item details, or preferences not revealed in the input.
- Describe changes only when they are directly supported by the sequence of items.
- Separate the analysis into three phases:
  - Early stage: patterns supported by the earliest items
  - Middle stage: changes or reinforcements based on later items
  - Current stage: stable patterns supported by the most recent items
- If the history does not justify a change, do not seperate into phases.
- Use neutral, analytical language.
- Max 300 words.

PROFILE YOU GENERATE:
<answer>
[Your generated profile here]
</answer>"""

def create_prompt_minimal(interaction_history):    
    instruction = """You are a user profiler creating a **minimal preference signature**. Compress the user's history into **no more than 8 bullet points**, each ≤20 words.

**Rules:**
- Use only concrete entities and attributes
- Format: `entity: [key attributes]` or `genre/category ← driver`
- Example: `sci-fi: high-FX, blockbuster-scale ← seeks immersion`"""

    return f"""{instruction}

USER HISTORY:
{interaction_history}

PROFILE YOU GENERATE:
<answer>
[profile here]
</answer>"""


def load_user_data(file_path):
    """Load user data with history from jsonl files"""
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
    data_file="datasets/Amazon/MoviesAndTV/train_with_labels_len70.jsonl",
    output_file="user_profiles/amazon_profiles_review+history_gpt4.1_narrative.json",
    save_interval=10,
    rate_limit_seconds=5.0
):
    profiles, invalid_user_ids = load_existing_profiles(output_file)
    existing_valid_user_ids = set([p['user_id'] for p in profiles])
    
    # Load user data with history from jsonl files
    print(f"\nLoading user data from: {data_file}")
    user_data = load_user_data(data_file)
    print(f"Loaded data for {len(user_data)} users")
    
    #remaining_users = []
    #for user_id in user_data.keys():
        # Process if: not in valid profiles OR in invalid list (need regeneration)
    #    if user_id not in existing_valid_user_ids or user_id in invalid_user_ids:
    #        remaining_users.append(user_id)
    
    #if not remaining_users:
    #    print("\nAll users already have valid profiles!")
    #    return
    
    remaining_users = set(['ALLIGF5OZM1I6'])
    for idx, user_id in enumerate(tqdm(remaining_users, desc="Generating profiles")):
        # Get user data from jsonl (contains historyList, reviewList, categoryList, ratingList)
        user_sample = user_data.get(user_id, {})
        interaction_history = []
        
        # Get history lists
        history_titles = user_sample.get("historyList", [])
        history_reviews = user_sample.get("reviewList", [])
        history_categories = user_sample.get("categoryList", [])
        history_ratings = user_sample.get("ratingList", [])
        
        # Use history[:-10] (exclude last 10 items)
        if len(history_titles) > 10:
            history_titles = history_titles[:-10]
            history_reviews = history_reviews[:-10]
            history_categories = history_categories[:-10]
            history_ratings = history_ratings[:-10] if len(history_ratings) > 10 else history_ratings
        
        # Build interaction history from title, category, review, rating
        for i, title in enumerate(history_titles):
            review = history_reviews[i] if i < len(history_reviews) else ""
            category = history_categories[i] if i < len(history_categories) else []
            rating = history_ratings[i] if i < len(history_ratings) else "N/A"
            
            # 将rating转换为sentiment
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
            
            if category:
                #if isinstance(category, list) and len(category) > 0:
                #    if isinstance(category[0], list):
                #        category_str = " > ".join(str(c) for c in category[0])
                #    else:
                #        category_str = " > ".join(str(c) for c in category)
                category_str = category[-1]
                parts.append(f"Category: {category_str}")
            
            parts.append(f"Sentiment: {sentiment}")
            
            if review:
                parts.append(f"Review: {review}")
            
            item_info = "- " + " | ".join(parts)
            interaction_history.append(item_info)
        
        interaction_history_str = "\n".join(interaction_history) if interaction_history else ""
        
        # Create prompt
        prompt = create_prompt_narrative(interaction_history_str)
        print(f"\nPrompt for user {user_id}:\n{prompt}")
        # Call API with retry
        max_retries = 3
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
        
        if "<answer>" in summary and "</answer>" in summary:
            start_idx = summary.find("<answer>") + len("<answer>")
            end_idx = summary.find("</answer>")
            summary = summary[start_idx:end_idx].strip()
        
        summary = summary.replace("\n", " ").replace("</s>", "")
        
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
    save_profiles(profiles, output_file)
    
    # Final statistics
    valid_count = sum(1 for p in profiles if p['profile'] != "No profile generated" and p['profile'].strip())
    invalid_count = len(profiles) - valid_count
    
    print(f"\n✅ Completed! Saved {len(profiles)} profiles to {output_file}")
    print(f"Valid profiles: {valid_count}, Invalid profiles: {invalid_count}")


if __name__ == "__main__":
    import fire
    fire.Fire(main)

