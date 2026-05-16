# Use vLLM for efficient inference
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
You will serve as an assistant to generate a natural language user profile based on the user's sequential interaction history to understand their interests.

Given USER HISTORY: {interaction_history}, where each interaction includes item attributes (like title, category), the user's sentiment (like, dislike, or neutral), and review text, analyze the history chronologically and summarize the user's preferences and behavior patterns.

Generate the profile with these rules:
1. a textual description of shifts in content and category focus over the sequence.
2. Do NOT hallucinate items, item details, or preferences not revealed in the input.
3. Keep the total length to a maximum of 200 words.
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


# Load user data with history from jsonl files
data_file = "../datasets/Yelp2019/train_with_labels_len70.jsonl"

user_data = load_user_data(data_file)
print(f"Loaded data for {len(user_data)} users")

print("\nPreparing prompts...")
prompts = []
user_ids = []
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
            sentences = [s.strip() for s in review.split('.') if s.strip()]
            review_text = '. '.join(sentences[:2]) + '.' if sentences else review
            parts.append(f"Review: {review_text}")
        
        item_info = "- " + " | ".join(parts)
        interaction_history.append(item_info)
    
    interaction_history_str = "\n".join(interaction_history) if interaction_history else ""
    prompt = create_prompt(interaction_history_str)
    # print(f"Prompt for user {user_id}: {prompt}")
    prompts.append(prompt)
    user_ids.append(user_id)

print(f"Total prompts: {len(prompts)}")
local_model_path = "/apdcephfs/share_303747097/huggingface_model/Qwen3-32B"

llm = LLM(
    model=local_model_path,
    tensor_parallel_size=8,
)

sampling_params = SamplingParams(
    temperature=0.1, 
    top_p=0.95, 
    top_k=20, 
    max_tokens=2000
)


tokenizer = llm.get_tokenizer()
print("\nApplying chat templates...")
formatted_prompts = []
for prompt in tqdm(prompts, desc="Formatting prompts"):
    messages = [
        {"role": "user", "content": prompt}
    ]
    
    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,  # Qwen3 可能支持
        )
    except TypeError:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    
    formatted_prompts.append(text)

print("\nGenerating profiles...")
outputs = llm.generate(formatted_prompts, sampling_params)
print("\nProcessing results...")
profiles = []
for user_id, output in zip(user_ids, outputs):
    summary = output.outputs[0].text.strip()
    
    if "<answer>" in summary and "</answer>" in summary:
        start_idx = summary.find("<answer>") + len("<answer>")
        end_idx = summary.find("</answer>")
        summary = summary[start_idx:end_idx].strip()
    
    summary = summary.replace("\n", " ").replace("</s>", "")
    profiles.append({
        "user_id": user_id,
        "profile": summary
    })

output_file = "user_profiles/Yelp_profiles_review+history_qwen3_32b.json"
with open(output_file, "w", encoding='utf-8') as f:
    json.dump(profiles, f, indent=4, ensure_ascii=False)

print(f"\n✅ Completed! Saved {len(profiles)} profiles to {output_file}")

