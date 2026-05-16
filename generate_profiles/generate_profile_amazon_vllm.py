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

local_model_path = "/apdcephfs/share_303747097/huggingface_model/Qwen3-8B"

llm = LLM(
    model=local_model_path,
    tensor_parallel_size=4,
)

sampling_params = SamplingParams(
    temperature=0.6, 
    top_p=0.95, 
    top_k=20, 
    max_tokens=32768
)


def create_prompt(reviews, interaction_history):
    """Create prompt from reviews and interaction history"""
    nl = "\n"
    
    instruction = """Summarize in a single paragraph using the first person my general movie and tv preferences based on my reviews and interaction history. Do not mention the word reviews.

IMPORTANT: Put your final answer inside <answer></answer> tags. You can think through the process first, but the final summary must be wrapped in these tags.

"""
    
    if interaction_history and reviews:
        return f"""{instruction}Interaction History (sorted chronologically from oldest to most recent):
{interaction_history}

Reviews:
{nl.join(reviews)}

Please provide your summary in the following format:
<answer>
[Your summary here]
</answer>"""
    elif reviews:
        return f"""{instruction}Reviews:
{nl.join(reviews)}

Please provide your summary in the following format:
<answer>
[Your summary here]
</answer>"""
    else:
        return f"""{instruction}Interaction History (sorted chronologically from oldest to most recent):
{interaction_history}

Please provide your summary in the following format:
<answer>
[Your summary here]
</answer>"""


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


print("Loading data...")
with open("./user_profiles/amazon_k_best_features.json") as f:
    data = json.load(f)

# Load complete user sequences from train and val
data_files = {
    "train": "./datasets/Amazon/MoviesAndTV/train.jsonl",
    "val": "./datasets/Amazon/MoviesAndTV/validation.jsonl"
}
user_sequences = load_user_sequences(data_files)
print(f"Loaded sequences for {len(user_sequences)} users")

# 准备所有prompts
print("\nPreparing prompts...")
prompts = []
user_ids = []
for user in tqdm(data, desc="Creating prompts"):
    user_id = user["user_id"]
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
    prompt = create_prompt(reviews, interaction_history_str)
    print(f"Prompt for user {user_id}: {prompt}")
    prompts.append(prompt)
    user_ids.append(user_id)

print(f"Total prompts: {len(prompts)}")

# 获取 tokenizer（从 LLM 对象）
tokenizer = llm.get_tokenizer()

# 为每个 prompt 应用 chat template
print("\nApplying chat templates...")
formatted_prompts = []
for prompt in tqdm(prompts, desc="Formatting prompts"):
    messages = [
        {"role": "user", "content": prompt}
    ]
    
    # 检查模型是否支持 enable_thinking 参数
    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,  # Qwen3 可能支持
        )
    except TypeError:
        # 如果不支持 enable_thinking，使用标准格式
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    
    formatted_prompts.append(text)

# 批量生成
print("\nGenerating profiles...")
outputs = llm.generate(formatted_prompts, sampling_params)

# 处理结果
print("\nProcessing results...")
profiles = []
for user_id, output in zip(user_ids, outputs):
    summary = output.outputs[0].text.strip()
    
    # 提取 <answer> 标签中的内容
    if "<answer>" in summary and "</answer>" in summary:
        start_idx = summary.find("<answer>") + len("<answer>")
        end_idx = summary.find("</answer>")
        summary = summary[start_idx:end_idx].strip()
    
    # 清理
    summary = summary.replace("\n", " ").replace("</s>", "")
    
    profiles.append({
        "user_id": user_id,
        "profile": summary
    })

output_file = "user_profiles/amazon_profiles_review+history_qwen3.json"
with open(output_file, "w", encoding='utf-8') as f:
    json.dump(profiles, f, indent=4, ensure_ascii=False)

print(f"\n✅ Completed! Saved {len(profiles)} profiles to {output_file}")

