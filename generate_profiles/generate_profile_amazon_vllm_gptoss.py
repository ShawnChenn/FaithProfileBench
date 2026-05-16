# Use OpenRouter API for GPT-OSS inference
from openai import OpenAI
import json
from tqdm import tqdm
import random
import numpy as np
import os
from collections import defaultdict
import time

random.seed(0)
np.random.seed(0)

# Initialize OpenAI client with OpenRouter
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENROUTER_API_KEY", ""),  # Set OPENROUTER_API_KEY env var
)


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
    elif reviews:
        return f"""Summarize in a single paragraph using the first person my general movie and tv preferences based on my reviews. Do not mention the word reviews.
Reviews:
{nl.join(reviews)}
Summary:"""
    else:
        return f"""Summarize in a single paragraph using the first person my general movie and tv preferences based on my interaction history. Do not mention the word reviews or history.
Interaction History (sorted chronologically from oldest to most recent):
{interaction_history}
Summary:"""


def load_user_sequences(data_files):
    """Load complete user sequences from train and val files"""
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
    print("Sorting interactions by timestamp...")
    for user_id in user_sequences:
        user_sequences[user_id].sort(key=lambda x: x.get("unixReviewTime", 0))
    
    return user_sequences


def load_existing_profiles(output_file):
    """Load existing profiles to resume from checkpoint"""
    if os.path.exists(output_file):
        with open(output_file, 'r', encoding='utf-8') as f:
            try:
                profiles = json.load(f)
                existing_user_ids = set([p['user_id'] for p in profiles])
                print(f"Found {len(profiles)} existing profiles")
                return profiles, existing_user_ids
            except:
                return [], set()
    return [], set()


def save_profiles(profiles, output_file):
    """Save profiles to file"""
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(profiles, f, indent=4, ensure_ascii=False)


def call_gpt_oss_api(prompt, max_retries=3):
    """Call GPT-OSS API with retry mechanism"""
    for retry in range(max_retries):
        try:
            completion = client.chat.completions.create(
                model="openai/gpt-oss-20b:free",
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistant that creates user preference summaries. Always respond with a single paragraph in first person describing the user's preferences."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.7,
                max_tokens=256,
            )
            return completion.choices[0].message.content
        except Exception as e:
            print(f"\nRetry {retry + 1}/{max_retries}: {e}")
            if retry < max_retries - 1:
                time.sleep(2 ** retry)  # Exponential backoff
            else:
                return ""
    return ""


print("=" * 60)
print("Generating User Profiles with GPT-OSS API")
print("=" * 60)

print("\nLoading data...")
with open("./user_profiles/amazon_k_best_features.json") as f:
    data = json.load(f)

# Load complete user sequences from train and val
data_files = {
    "train": "./datasets/Amazon/MoviesAndTV/train.jsonl",
    "val": "./datasets/Amazon/MoviesAndTV/validation.jsonl"
}
user_sequences = load_user_sequences(data_files)
print(f"Loaded sequences for {len(user_sequences)} users")

# Load existing profiles to resume
output_file = "user_profiles/amazon_profiles_review+history_gptoss_api.json"
profiles, existing_user_ids = load_existing_profiles(output_file)

# Filter out already processed users
remaining_users = [user for user in data if user["user_id"] not in existing_user_ids]

if not remaining_users:
    print("All users already processed!")
else:
    print(f"\nProcessing {len(remaining_users)} remaining users...")
    print(f"Already completed: {len(existing_user_ids)} users")
    print(f"Save interval: every 10 profiles\n")
    
    # Process each user with progress bar
    for idx, user in enumerate(tqdm(remaining_users, desc="Generating profiles")):
        user_id = user["user_id"]
        
        # Get reviews from k_best_features
        reviews = []
        for feature in user["k_best_data"][:5]:
            max_len = 5 if len(feature["reviews"]) > 5 else len(feature["reviews"])
            for review in feature["reviews"][:max_len]:
                reviews.append(f"- {review}")

        # Get complete interaction history from user sequences
        user_interactions = user_sequences.get(user_id, [])
        interaction_history = []
        for item in user_interactions[-20:]:  # Use last 20 interactions
            title = item.get('title', f"Unknown Title (ASIN: {item.get('item', 'N/A')})")
            rating = item.get('label', 'N/A')
            interaction_history.append(f"- {title} - {rating}/5")
        
        interaction_history_str = "\n".join(interaction_history) if interaction_history else ""
        
        # Create prompt
        prompt = create_prompt(reviews, interaction_history_str)
        print(prompt)
        # Call API
        summary = call_gpt_oss_api(prompt)
        print(summary)
        # Clean up
        summary = summary.strip().replace("\n", " ").replace("</s>", "")
        
        if not summary:
            summary = "No profile generated"
            print(f"\nWarning: Empty profile for user {user_id}")
        
        # Add to profiles
        profiles.append({
            "user_id": user_id,
            "profile": summary
        })
        
        # Save checkpoint at intervals
        if (idx + 1) % 10 == 0:
            save_profiles(profiles, output_file)
            print(f"\nCheckpoint saved: {len(profiles)} profiles")
        
        # Rate limiting: sleep to avoid hitting API limits
        time.sleep(5)
    
    # Final save
    save_profiles(profiles, output_file)

print("\n" + "=" * 60)
print(f"✅ Completed! Saved {len(profiles)} profiles to {output_file}")
print("=" * 60)

# Display sample
if profiles:
    print("\n📝 Sample profile:")
    sample = profiles[-1]
    print(f"User ID: {sample['user_id']}")
    print(f"Profile: {sample['profile'][:200]}...")

