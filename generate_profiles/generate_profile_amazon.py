# Use a pipeline as a high-level helper
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import transformers
import torch
import json
from tqdm import tqdm
from accelerate import Accelerator
import random
import numpy as np
import torch
import os
from collections import defaultdict


random.seed(0)
torch.manual_seed(0)
np.random.seed(0)


model_id = "mistralai/Mistral-7B-Instruct-v0.2"
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map={"": 0},  # 单卡加载到GPU 0
    torch_dtype=torch.float16,
)
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token


def create_prompt(reviews, interaction_history):
    nl = "\n"
    if interaction_history:
        return f"""Summarize in a single paragraph using the first person my general movie and tv preferences based on my reviews and interaction history. Do not mention the word reviews.
Interaction History:
{interaction_history}
Reviews:
{nl.join(reviews)}
Summary:"""
    else:
        return f"""Summarize in a single paragraph using the first person my general movie and tv preferences based on my reviews. Do not mention the word reviews.
Reviews:
{nl.join(reviews)}
Summary:"""


def create_trip_advisor_prompt(reviews):
    nl = "\n"
    return f"""Summarize in a single paragraph summary, using the first person, describing my general trip and hotel preferences based on my reviews. Do not mention the word reviews in the summary.
Reviews:
{nl.join(reviews)}
Summary:"""


def load_user_interactions(train_file):
    user_interactions = defaultdict(list)
    
    if os.path.exists(train_file):
        with open(train_file, 'r', encoding='utf-8') as f:
            for line in f:
                record = json.loads(line.strip())
                user_id = record['user']
                asin_id = record['item']  # ASIN ID
                title = record.get('title', f'Unknown Title (ASIN: {asin_id})')
                rating = record['label']
                user_interactions[user_id].append({
                    'title': title,
                    'rating': rating
                })
    
    return user_interactions


with open("./user_profiles/amazon_k_best_features.json") as f:
    data = json.load(f)
user_interactions = load_user_interactions("./datasets/Amazon/MoviesAndTV/train.jsonl")

profiles = []
for user in tqdm(data, total=len(data)):
    user_id = user["user_id"]
    profile_data = {"user_id": user_id}
    # seperate into positive and negative
    reviews = []
    for feature in user["k_best_data"][:5]:
        max_len = 5 if len(feature["reviews"]) > 5 else len(feature["reviews"])
        for review in feature["reviews"][:max_len]:
            reviews.append(f"- {review}")

    # 获取用户交互历史
    history_items = user_interactions.get(user_id, [])
    interaction_history = []
    for item in history_items[-20:]:  # 显示最近20个交互记录
        title = item['title']
        rating = item['rating']
        interaction_history.append(f"- {title} - {rating}/5")
    
    interaction_history_str = "\n".join(interaction_history) if interaction_history else ""

    # create prompt
    # prompt = create_trip_advisor_prompt(reviews)
    prompt = create_prompt(reviews, interaction_history_str)
    print(prompt)
    # generate summary
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    input_ids = inputs["input_ids"].to("cuda")
    mask = inputs["attention_mask"]

    gen_tokens = model.generate(
        **inputs,
        do_sample=True,
        max_new_tokens=200,
        temperature=0.7,
        num_return_sequences=1,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )
    gen_text = tokenizer.batch_decode(gen_tokens[:, input_ids.shape[1] :])[0]
    summary = gen_text.strip().replace("\n", "").replace("</s>", "")
    profile_data["profile"] = summary
    profiles.append(profile_data)

with open(f"user_profiles/amazon_profiles_mistral.json", "w") as f:
    json.dump(profiles, f, indent=4)


