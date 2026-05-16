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
    test_data_file="datasets/Amazon/MoviesAndTV/test_with_candidates.jsonl",
    batch_size: int = 8,
    resume_from_checkpoint: str = "",
    base_model="",
    prompt_path="",
    num_candidates: int = 20,
):

    def convert_dict_to_prompt(d: dict, profiles: dict):
        t = Prompt(prompt_path)
        d["historyList"] = d["historyList"].split("::") if isinstance(d["historyList"], str) else d["historyList"]
        t.historyList = d["historyList"]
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
    
    print(f"\n📚 Test file: {test_data_file}")
    test_samples = []
    with open(test_data_file, 'r', encoding='utf-8') as f:
        for line in f:
            test_samples.append(json.loads(line.strip()))
    
    print("Loading user profiles...")
    #with open("user_profiles/amazon_profiles_history_gpt41_api.json") as f:
    with open("user_profiles/amazon_profiles_review+history_gpt4.1_withreview_v2.json") as f:
        profiles_data = json.load(f)
    profiles = {i["user_id"]: i["profile"] for i in profiles_data}
    print(f"Loaded {len(profiles)} user profiles")

    test_data = Dataset.from_list(test_samples).map(
        lambda x: process_data(x, profiles),
        remove_columns=["user_id", "timestamp"],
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


