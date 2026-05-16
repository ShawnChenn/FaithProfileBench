import os
import torch
import json
from transformers import LlamaForCausalLM, LlamaTokenizer, AutoTokenizer, TrainingArguments
from datasets import Dataset
from peft import PeftModel
from accelerate import Accelerator
import fire
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, 
    f1_score, 
    precision_score, 
    recall_score,
    confusion_matrix,
    balanced_accuracy_score
)
from collections import Counter


def evaluate_classification(
    model,
    tokenizer,
    test_data,
    batch_size: int = 32,
    labels = ["like", "dislike", "neutral"]
):
    
    def output_generate(prompts):
        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=2048
        ).to(model.device)
        
        from transformers import GenerationConfig
        generation_config = GenerationConfig(
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.2,
            max_new_tokens=5,
        )
        
        
        generation_output = model.generate(
            **inputs,
            generation_config=generation_config,
        )
        
        s = generation_output
        output = tokenizer.batch_decode(s, skip_special_tokens=True)
        return [_.strip() for _ in output]
    
    def extract_label(text: str, prompt: str) -> str:
        if prompt in text:
            prediction = text[len(prompt):].strip()
        else:
            prediction = text.strip()
        
        if not prediction:
            return "unknown"
        
        prediction = prediction.replace("Sentiment:", "").strip()
        
        # 只取第一个词或第一行，避免多个结果
        prediction = prediction.split()[0] if prediction.split() else prediction
        
        prediction_lower = prediction.lower()
        print(f"  Prediction: {prediction_lower}")
        
        sorted_labels = sorted(labels, key=len, reverse=True)
        for label in sorted_labels:
            if label in prediction_lower:
                return label
        
        return "unknown"
    
    prompts = []
    true_labels = []
    
    for elm in test_data:
        prompts.append(elm["prompt"])
        true_labels.append(elm.get("target_label", elm.get("label", elm.get("completion", "").strip())))
    
    batch_num = (len(prompts) - 1) // batch_size + 1
    predicted_labels = []
    
    for i in tqdm(range(batch_num), desc="Evaluating"):
        start = i * batch_size
        end = min(len(prompts), start + batch_size)
        batch_prompts = prompts[start:end]
        batch_true_labels = true_labels[start:end]
        
        outputs = output_generate(batch_prompts)
        
        batch_predictions = []
        for prompt, output in zip(batch_prompts, outputs):
            pred_label = extract_label(output, prompt)
            predicted_labels.append(pred_label)
            batch_predictions.append(pred_label)
        
        print(f"Batch {i+1}/{batch_num}:")
        for j, (true_label, pred_label) in enumerate(zip(batch_true_labels, batch_predictions)):
            status = "✓" if true_label == pred_label else "✗"
            print(f"  Sample {start+j+1}: True={true_label}, Pred={pred_label} {status}")
    
    valid_indices = [i for i, pred in enumerate(predicted_labels) if pred != "unknown"]
    valid_predictions = [predicted_labels[i] for i in valid_indices]
    valid_true_labels = [true_labels[i] for i in valid_indices]
    
    true_dist = Counter(true_labels)
    pred_dist = Counter(predicted_labels)
    
    print(f"\n  True Labels:")
    for label in labels:
        count = true_dist.get(label, 0)
        percentage = count / len(true_labels) * 100
        print(f"    {label:10s}: {count:5d} ({percentage:5.2f}%)")
    
    print(f"\n  Predicted Labels:")
    for label in labels + ["unknown"]:
        count = pred_dist.get(label, 0)
        percentage = count / len(predicted_labels) * 100
        print(f"    {label:10s}: {count:5d} ({percentage:5.2f}%)")
    
    valid_ratio = len(valid_predictions) / len(predicted_labels)
    print(f"\n  Valid Predictions: {len(valid_predictions)}/{len(predicted_labels)} ({valid_ratio*100:.2f}%)")
    
    if len(valid_predictions) > 0:
        accuracy = accuracy_score(valid_true_labels, valid_predictions)
        balanced_acc = balanced_accuracy_score(valid_true_labels, valid_predictions)
        
        f1_macro = f1_score(valid_true_labels, valid_predictions, average='macro', zero_division=0)
        f1_weighted = f1_score(valid_true_labels, valid_predictions, average='weighted', zero_division=0)
        
        precision_macro = precision_score(valid_true_labels, valid_predictions, average='macro', zero_division=0)
        recall_macro = recall_score(valid_true_labels, valid_predictions, average='macro', zero_division=0)
       
        cm = confusion_matrix(valid_true_labels, valid_predictions, labels=labels)
        
        print("Confusion Matrix:")
        for i, label in enumerate(labels):
            print(f"{label}: {cm[i]}")
        
        metrics = {
            "accuracy": accuracy,
            "balanced_accuracy": balanced_acc,
            "f1_macro": f1_macro,
            "f1_weighted": f1_weighted,
            "precision_macro": precision_macro,
            "recall_macro": recall_macro,
            "valid_ratio": valid_ratio,
            "confusion_matrix": cm.tolist(),
        }
        
        return metrics
    
def inference(
    test_data_file="datasets/Amazon/MoviesAndTV/test_with_labels_len70.jsonl",
    batch_size: int = 8,
    resume_from_checkpoint: str = "",
    base_model="",
    profile_file="user_profiles/amazon_profiles_review+history_gpt4.1_semi.json",):

    # 加载用户画像
    print(f"Loading user profiles from {profile_file}...")
    user_profiles = {}
    with open(profile_file, 'r', encoding='utf-8') as f:
        profiles_data = json.load(f)
        for item in profiles_data:
            user_profiles[item['user_id']] = item['profile']
    print(f"Loaded {len(user_profiles)} user profiles")

    def process_data(data_point):
        history_titles = data_point.get("historyList", [])
        history_ratings = data_point.get("ratingList", [])
        
        min_len = min(len(history_titles), len(history_ratings))
        history_titles = history_titles[:min_len]
        history_ratings = history_ratings[:min_len]
        
        recent_data = list(zip(history_titles, history_ratings))[-10:]
        
        history_items = []
        for i, (title, rating) in enumerate(recent_data):
            if rating > 3:
                sentiment = "like"
            elif rating == 3:
                sentiment = "neutral"
            else:
                sentiment = "dislike"
            
            history_items.append(f"{i+1}. {title} | Sentiment: {sentiment}")
        
        history_str = "\n".join(history_items)
        target_item = data_point.get("trueSelection", "")
        target_label = data_point.get("label", "None")
        
        user_id = data_point.get("user_id", "")
        profile = user_profiles.get(user_id, "")
        
        prompt = f"User Profile: {profile}\n\nGive the user rating History:\n{history_str}Predict sentiment for: {target_item}\n\nSentiment:"
        #prompt = f"User Profile: {profile}\n\nPredict sentiment for: {target_item}\n\nSentiment:"
        dic = data_point.copy()
        dic["prompt"] = prompt
        dic["completion"] = f" {target_label}" 
        dic["target_label"] = target_label 
        return dic

    print("Loading data...")
    
    print(f"\n📚 Test file: {test_data_file}")
    test_samples = []
    with open(test_data_file, 'r', encoding='utf-8') as f:
        for line in f:
            test_samples.append(json.loads(line.strip()))
    
    test_columns_to_remove = [col for col in ["user_id", "timestamp"] if col in test_samples[0].keys()]
    test_data = Dataset.from_list(test_samples).map(
        lambda x: process_data(x),
        remove_columns=test_columns_to_remove if test_columns_to_remove else None,
        batched=False
    )

    print(f"Test data: {test_data}")
    print("Loading model...")
    device_index = Accelerator().process_index
    device_map = {"": device_index}

    model = LlamaForCausalLM.from_pretrained(
        base_model,
        device_map=device_map,
        torch_dtype=torch.bfloat16 
    )

    if resume_from_checkpoint and resume_from_checkpoint != "":
        print(f"Loading LoRA weights from {resume_from_checkpoint}")
        model = PeftModel.from_pretrained(model, resume_from_checkpoint)
    
    model.eval()

    if 'Llama-3' in base_model:
        tokenizer = AutoTokenizer.from_pretrained(base_model)
    else:
        tokenizer = LlamaTokenizer.from_pretrained(base_model)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left" 
    tokenizer.pad_token_id = (0)

    print("Starting evaluation...")
    metrics = evaluate_classification(
        model, 
        tokenizer, 
        test_data, 
        batch_size=batch_size,
        labels=["like", "dislike", "neutral"]
    )
    
    print(f"\n{'='*60}")
    print(f"✅ Evaluation Complete!")
    print(f"{'='*60}\n")
    
    print(f"Key Metrics:")
    print(f"  Accuracy:          {metrics['accuracy']:.4f}")
    print(f"  Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
    print(f"  F1 (Macro):        {metrics['f1_macro']:.4f}")
    print(f"  F1 (Weighted):     {metrics['f1_weighted']:.4f}")
    print(f"  Valid Ratio:       {metrics['valid_ratio']:.4f}")
    
    return metrics

if __name__ == "__main__":
    fire.Fire(inference)

