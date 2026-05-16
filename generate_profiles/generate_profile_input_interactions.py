from vllm import LLM, SamplingParams
import json
from tqdm import tqdm
import random
import numpy as np
import torch
import os
from collections import defaultdict
random.seed(0)
torch.manual_seed(0)
np.random.seed(0)


def create_prompt(interaction_history):
        return f"""
Task: Generate a natural language user profile that rigorously reflects the user's sequential interaction history.

Input: USER HISTORY: {interaction_history}, containing chronological records of user interactions where each entry includes:

Item attributes (title, category, etc.)
Explicit sentiment (like/dislike/neutral)
Review text with specific details
Output Requirements:

Temporal Structure (MANDATORY):

Divide the sequence into three equal chronological segments (early/mid/recent)
For each segment, describe the user preference summary (what likes and dislikes)

Faithfulness Protocol (NON-NEGOTIABLE):

✘ NEVER invent items, attributes, or preferences absent from the source

Content Requirements:

Document chronological shifts in:
Category/domain focus
Specific feature preferences (amenities, service aspects, etc.)
Sentiment triggers (what consistently pleased/annoyed)
Identify stable preferences persisting across all segments
Note any abrupt preference changes with specific triggering evidence

Prohibited Elements:
Speculation about user demographics, personality, or unobserved behaviors
Generalizations beyond what the data supports ("the user loves luxury" without specific evidence)
Chronological claims not verifiable from the sequence order
Subjective interpretations of user intent

Style & Format:
Maximum 350 words (strict)
Structure: [Early Period] → [Mid Period] → [Recent Period] → [Consistent Elements]
Maintain neutral academic tone; avoid marketing language
"""


def load_user_data(file_path):
    """Load user data with history from jsonl files"""
    user_data = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            sample = json.loads(line.strip())
            user_id = sample["user_id"]
            user_data[user_id] = sample
    return user_data


data_file = "../datasets/TripAdvisor/train_with_labels_len70.jsonl"

user_data = load_user_data(data_file)
print(f"Loaded data for {len(user_data)} users")

print("\nPreparing prompts...")
prompts = []
user_ids = []
prompt_data_list = []  # Store prompt data for saving to JSON
prompt_lengths = []  # Store prompt lengths for statistics
interaction_history_token_counts = []  # Store token counts for interaction histories

for user_id, user_sample in tqdm(user_data.items(), desc="Creating prompts"):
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
        
        parts = [f"Title: {title}"]
        parts.append(f"Category: {category}")
        parts.append(f"Rating: {rating}/5")
        
        if review:
            #parts.append(f"Review: {review}")
            sentences = [s.strip() for s in review.split('.') if s.strip()]
            review_text = '. '.join(sentences[:2]) + '.' if sentences else review
            parts.append(f"Review: {review_text}")

        item_info = "- " + " | ".join(parts)
        interaction_history.append(item_info)
    
    interaction_history_str = "\n".join(interaction_history) if interaction_history else ""
    
    # Count tokens in interaction_history (simple method: split by whitespace)
    interaction_history_tokens = len(interaction_history_str.split())
    
    prompt = create_prompt(interaction_history_str)
    prompt_length = len(prompt)
    
    print(f"Prompt for user {user_id}: {prompt}")
    prompts.append(prompt)
    user_ids.append(user_id)
    
    # Store prompt data for JSON
    prompt_data_list.append({
        "user_id": user_id,
        "prompt": prompt,
        "prompt_length": prompt_length,
        "interaction_history_tokens": interaction_history_tokens
    })
    prompt_lengths.append(prompt_length)
    interaction_history_token_counts.append(interaction_history_tokens)

# Save prompts to JSON file
output_json_path = "Trip_user_prompts.json"
with open(output_json_path, 'w', encoding='utf-8') as f:
    json.dump(prompt_data_list, f, ensure_ascii=False, indent=2)


