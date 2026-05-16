import re
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from datasets import Dataset
import json
import numpy as np
import torch
import argparse
import random
import os
from tqdm import tqdm

parser = argparse.ArgumentParser(description="Simple Hit Ratio test on test set")
parser.add_argument("--model_path", type=str, required=True, help="Path to trained LoRA model")
parser.add_argument("--pretrained_model", type=str, default="gpt2", help="Base pretrained model")
parser.add_argument("--num_candidates", type=int, default=20, help="Number of negative candidates")
parser.add_argument("--seed", type=int, default=42, help="Random seed")
parser.add_argument("--test_samples", type=int, default=100, help="Number of test samples to evaluate")
parser.add_argument("--device", type=str, default="cuda:0", help="Device to use (cuda:0, cuda:1, cpu, etc.)")
parser.add_argument("--batch_size", type=int, default=8, help="Batch size for inference")
parser.add_argument("--num_beams", type=int, default=1, help="Number of beams for beam search")
parser.add_argument("--repetition_penalty", type=float, default=1.2, help="Repetition penalty")
parser.add_argument("--length_penalty", type=float, default=1.0, help="Length penalty for beam search")
args = parser.parse_args()

torch.manual_seed(args.seed)
np.random.seed(args.seed)
random.seed(args.seed)

print(f"Loading model from: {args.model_path}")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(args.pretrained_model)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

# Determine device
device = torch.device(args.device if torch.cuda.is_available() or "cpu" in args.device else "cpu")
print(f"Using device: {device}")
print(f"Batch size: {args.batch_size}")

# Load base model with quantization if requested
load_kwargs = {}
if "cuda" in str(device):
    load_kwargs["device_map"] = device
dtype = torch.float16 
base_model = AutoModelForCausalLM.from_pretrained(
    args.pretrained_model,
    torch_dtype=dtype,
    **load_kwargs
)
base_model = base_model.to(device)

# Load LoRA adapter
model = PeftModel.from_pretrained(base_model, args.model_path)
model = model.to(device)
model.eval()

# Data files
data_files = {
    "train": "datasets/Amazon/MoviesAndTV/train.jsonl",
    "test": "datasets/Amazon/MoviesAndTV/test.jsonl",
}

# Load user profiles
with open("user_profiles/amazon_profiles_mistral.json") as f:
    profiles_data = json.load(f)
profiles = {i["user_id"]: i["profile"] for i in profiles_data}

# Load all unique items
all_items = set()
for split in ["train", "test"]:
    with open(data_files[split], 'r', encoding='utf-8') as f:
        for line in f:
            interaction = json.loads(line)
            all_items.add(interaction["title"])
all_items = list(all_items)
print(f"Total unique items: {len(all_items)}")

# Load and sort user sequences by unixReviewTime
user_sequences = {}
for split in ["train", "test"]:
    with open(data_files[split], 'r', encoding='utf-8') as f:
        for line in f:
            interaction = json.loads(line)
            user_id = interaction["user"]
            if user_id not in user_sequences:
                user_sequences[user_id] = []
            user_sequences[user_id].append(interaction)

# Sort by unixReviewTime
for user_id in user_sequences:
    user_sequences[user_id].sort(key=lambda x: x.get("unixReviewTime", 0))

# Create test sequences
test_sequences = []

for user_id, interactions in user_sequences.items():
    # Test: history=[1:n-1], target=n (last item)
    test_history = interactions[:-1]
    test_target = interactions[-1]
    test_interacted = set([inter["title"] for inter in test_history])
    test_interacted.add(test_target["title"])
    test_candidate_pool = [item for item in all_items if item not in test_interacted]
    random.seed(42)
    test_candidates = random.sample(test_candidate_pool, min(args.num_candidates, len(test_candidate_pool)))
    
    test_sequences.append({
        "user_id": user_id,
        "history": [inter["title"] for inter in test_history],
        "target_item": test_target["title"],
        "candidates": test_candidates
    })

print(f"Test sequences: {len(test_sequences)}")

def clean_amazon_title(title):
    """Clean Amazon title by removing brackets, HTML entities, and special chars"""
    title = re.sub(r"\[.*?\]", "", title)
    title = re.sub(r"&amp;?", "&", title)
    title = re.sub(r"[^\w\s&.,!?-]", "", title)
    return title.strip()

# Convert to prompt with candidates
def convert_to_prompt(example):
    user_id = example["user_id"]
    history_items = example["history"][-10:]  # Last 10 items
    candidates = example["candidates"]
    target = example["target_item"]
    
    # Clean all titles
    history_items = [clean_amazon_title(item) for item in history_items]
    candidates = [clean_amazon_title(item) for item in candidates]
    target = clean_amazon_title(target)
    
    # Format history with numbering for clarity
    history_str = ",".join([f"[{i+1}] {item}" for i, item in enumerate(history_items)])
    
    all_candidates = candidates + [target]
    random.shuffle(all_candidates)
    candidates_str = ", ".join([f"[{i+1}] {item}" for i, item in enumerate(all_candidates)])
    
    # Create structured prompt
    profile = profiles.get(user_id, 'None')
    example["prompt"] = f"The user profile is {profile}. This user has watched [{history_str}] in the previous. Please predict the next movie this user will watch. The movie title candidates are [{candidates_str}]. Choose only one movie from the candidates. The answer is"    

    example["target_item"] = target
    return example

# Create test dataset
test_dataset = Dataset.from_list(test_sequences).map(convert_to_prompt)

def evaluate_hit_ratio_batch(model, tokenizer, test_dataset, batch_size=8):
    """
    Batch Hit Ratio@1 calculation using text generation
    Processes multiple samples in parallel for faster inference
    """
    model.eval()
    
    hit_count = 0
    total_samples = 0
    
    # Process in batches
    num_batches = (len(test_dataset) + batch_size - 1) // batch_size
    
    for batch_idx in tqdm(range(num_batches), desc="Batches"):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, len(test_dataset))
        batch_indices = list(range(start_idx, end_idx))
        batch_examples = test_dataset.select(batch_indices)
        
        try:
            # Get prompts and targets as lists
            prompts = list(batch_examples['prompt'])
            target_items = list(batch_examples['target_item'])
            
            # Tokenize batch with padding
            batch_inputs = tokenizer(
                prompts,
                return_tensors="pt",
                max_length=800,
                truncation=True,
                padding=True
            )
            
            # Move to device
            batch_inputs = {k: v.to(device) for k, v in batch_inputs.items()}
            
            # Generate predictions for batch
            with torch.no_grad():
                outputs = model.generate(
                    **batch_inputs,
                    max_new_tokens=20,
                    num_return_sequences=1,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    repetition_penalty=2.0,
                    length_penalty=1.0,
                    early_stopping=True, 
                )
            
            # Process each sample in batch
            for i, (output, target_item) in enumerate(zip(outputs, target_items)):
                attention_mask = batch_inputs['attention_mask'][i]
                
                # Find where actual prompt starts (first non-pad token)
                first_real_token_idx = (attention_mask == 1).nonzero(as_tuple=True)[0][0].item()
                # Prompt length = number of real tokens in input
                prompt_len = attention_mask.sum().item()
                # Actual prompt end position in output = first_real_token_idx + prompt_len
                prompt_end_idx = first_real_token_idx + prompt_len
                
                # Decode generated text (skip prompt tokens)
                generated_text = tokenizer.decode(
                    output[prompt_end_idx:], 
                    skip_special_tokens=True
                ).strip()
                
                # Check if target item appears in generated text
                target_lower = target_item.lower()
                generated_lower = generated_text.lower()
                
                hit = target_lower in generated_lower
                
                if hit:
                    hit_count += 1
                
                total_samples += 1
                
                # Print every sample
                sample_num = start_idx + i + 1
                print(f"\n[Sample {sample_num}/{len(test_dataset)}]")
                print(f"Prompt: {prompts[i]}")
                print(f"Target Item: {target_item}")
                print(f"Generated Prediction: {generated_text}")
                print(f"Hit: {'✓ YES' if hit else '✗ NO'}")
        
        except Exception as e:
            print(f"Error processing batch {batch_idx}: {e}")
            continue
    
    hr_at_1 = hit_count / total_samples if total_samples > 0 else 0.0
    
    return hr_at_1, total_samples

hr_at_1, total_samples = evaluate_hit_ratio_batch(model, tokenizer, test_dataset, batch_size=args.batch_size)

print("\n" + "=" * 100)
print("=== Final Results ===")
print(f"Total samples evaluated: {total_samples}")
print(f"HR@1: {hr_at_1:.4f}")

# Save results
results = {
    "model_path": args.model_path,
    "test_samples": total_samples,
    "hr@1": hr_at_1,
    "method": "batch_text_generation",
    "config": {
        "pretrained_model": args.pretrained_model,
        "num_candidates": args.num_candidates,
        "seed": args.seed,
        "batch_size": args.batch_size,
    }
}

output_file = f"{args.model_path}/test_hr1_results.json"
with open(output_file, "w") as f:
    json.dump(results, f, indent=2)

print(f"\nResults saved to: {output_file}")

