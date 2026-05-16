import os
import torch
import random
import json
from transformers import LlamaForCausalLM, LlamaTokenizer, AutoTokenizer
from datasets import Dataset
from Prompt import Prompt
from evaluate_batch import evaluate
from peft import PeftModel
from accelerate import Accelerator
import fire


random.seed(1958)


def inference(
    dataset="",
    batch_size: int = 8,
    resume_from_checkpoint: str = "",
    base_model="",
    prompt_path="",
    num_candidates: int = 20,
):

    def convert_dict_to_prompt(d: dict, profiles: dict):
        t = Prompt(prompt_path)
        #d["historyList"] = d["historyList"].split("::") if isinstance(d["historyList"], str) else d["historyList"]
        #t.historyList = d["historyList"]
        t.itemList = d["itemList"]
        t.trueSelection = d["trueSelection"]
        user_id = d.get("user_id", "None")
        t.profile = profiles.get(user_id, "None")
        return t
    
    def process_data(data_point, profiles):
        t = convert_dict_to_prompt(data_point, profiles)
        prompt = str(t)
        
        if not prompt.endswith("Answer:"):
            prompt = prompt.rstrip() + " Answer:"
        
        target = data_point["trueSelection"]
        dic = data_point.copy()  # 保留原始数据
        dic["prompt"] = prompt
        dic["completion"] = target
        return dic

    print("Loading data...")
    
    data_files = {
        "train": "datasets/Amazon/MoviesAndTV/train.jsonl",
        "val": "datasets/Amazon/MoviesAndTV/validation.jsonl",
        "test": "datasets/Amazon/MoviesAndTV/test.jsonl",
    }

    print("Loading user profiles...")
    with open("user_profiles/amazon_profiles_mistral.json") as f:
        profiles_data = json.load(f)
    profiles = {i["user_id"]: i["profile"] for i in profiles_data}
    print(f"Loaded {len(profiles)} user profiles")

    print("Loading all unique items...")
    all_items = set()
    for split in ["train", "val", "test"]:
        with open(data_files[split], 'r', encoding='utf-8') as f:
            for line in f:
                interaction = json.loads(line)
                all_items.add(interaction["title"])
    all_items = list(all_items)
    print(f"Total unique items: {len(all_items)}")

    print("Loading user sequences sorted by time...")
    user_sequences = {}
    for split in ["train", "val", "test"]:
        with open(data_files[split], 'r', encoding='utf-8') as f:
            for line in f:
                interaction = json.loads(line)
                user_id = interaction["user"]
                if user_id not in user_sequences:
                    user_sequences[user_id] = []
                user_sequences[user_id].append(interaction)

    for user_id in user_sequences:
        user_sequences[user_id].sort(key=lambda x: x.get("unixReviewTime", 0))

    print("Building test sequences...")
    test_sequences = []
    
    for user_id, interactions in user_sequences.items():
        test_history = interactions[-10:-1]
        test_target = interactions[-1]
        
        test_interacted = set([inter["title"] for inter in test_history])
        test_interacted.add(test_target["title"])
        test_candidate_pool = [item for item in all_items if item not in test_interacted]
        test_candidates = random.sample(test_candidate_pool, min(num_candidates, len(test_candidate_pool)))
        test_candidates.append(test_target["title"])
        random.shuffle(test_candidates)
        
        test_sequences.append({
            "user_id": user_id,
            "historyList": [inter["title"] for inter in test_history],
            "itemList": test_candidates,
            "trueSelection": test_target["title"],
        })

    print(f"Test sequences: {len(test_sequences)}")

    test_data = Dataset.from_list(test_sequences).map(
        lambda x: process_data(x, profiles),
        remove_columns=["user_id"],  # 只移除 user_id，保留其他字段
        batched=False
    )

    print(f"Test data: {test_data}")
    print(f"Sample: {test_data[0]}")

    print("Loading model...")
    device_index = Accelerator().process_index
    device_map = {"": device_index}

    model = LlamaForCausalLM.from_pretrained(
        base_model,
        device_map=device_map,
        torch_dtype=torch.bfloat16 
    )

    # 如果有 checkpoint，加载 LoRA 权重
    if resume_from_checkpoint and resume_from_checkpoint != "":
        print(f"Loading LoRA weights from {resume_from_checkpoint}")
        model = PeftModel.from_pretrained(model, resume_from_checkpoint)
    
    model.eval()

    # 加载 tokenizer - 与 sft.py 保持一致
    if 'Llama-3' in base_model:
        tokenizer = AutoTokenizer.from_pretrained(base_model)
    else:
        tokenizer = LlamaTokenizer.from_pretrained(base_model)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # 推理时使用 left padding
    tokenizer.pad_token_id = (0)

    print("Starting evaluation...")
    accuracy, valid_ratio = evaluate(model, tokenizer, test_data, batch_size=batch_size)
    
    print(f"\n{'='*50}")
    print(f"Evaluation Results:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Valid Ratio: {valid_ratio:.4f}")
    print(f"{'='*50}\n")
    
    return accuracy, valid_ratio


if __name__ == "__main__":
    fire.Fire(inference)

