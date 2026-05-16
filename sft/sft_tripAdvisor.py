import os
import torch
import json
from datasets import Dataset
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM
from peft import LoraConfig, get_peft_model, PeftModel
from transformers import LlamaForCausalLM, LlamaTokenizer, AutoTokenizer, TrainingArguments
from accelerate import Accelerator
import fire
from collections import Counter
import random
random.seed(1958)

def train(
    output_dir="",
    train_data_file="datasets/Amazon/MoviesAndTV/train_with_labels.jsonl",
    val_data_file="datasets/Amazon/MoviesAndTV/val_with_labels.jsonl",
    model_name="",
    profile_file="user_profiles/amazon_profiles_review+history_gpt4o_V2.json",
    wandb_project: str = "",
    wandb_name: str = "",
    gradient_accumulation_steps: int = 1,
    batch_size: int = 8,
    num_train_epochs: int = 5,
    learning_rate: float = 2e-5,
    cutoff_len: int = 4096,
    eval_step=0.05,
    resume_from_checkpoint: str = "",
):
    if wandb_project:
        os.environ['WANDB_PROJECT'] = wandb_project
    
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
        target_label = data_point.get("label")
        
        if target_label not in ["like", "dislike", "neutral"]:
            target_label = "neutral"
        
        # 获取用户画像
        user_id = data_point.get("user_id", "")
        profile = user_profiles.get(user_id, "")
        
        prompt = f"User Profile: {profile}\n\nGive the user rating History:\n{history_str}Predict sentiment for: {target_item}\n\nSentiment:"

        
        return {
            "prompt": prompt,
            "completion": f" {target_label}"
        }

    print("Loading data...")
    
    train_samples = []
    with open(train_data_file, 'r', encoding='utf-8') as f:
        for line in f:
            train_samples.append(json.loads(line.strip()))
    
    val_samples = []
    with open(val_data_file, 'r', encoding='utf-8') as f:
        for line in f:
            val_samples.append(json.loads(line.strip()))
    
    # 检查标签分布
    train_labels = [sample.get("label", "unknown") for sample in train_samples]
    val_labels = [sample.get("label", "unknown") for sample in val_samples]
    
    train_label_count = Counter(train_labels)
    val_label_count = Counter(val_labels)
    
    print(f"Training Set ({len(train_samples)} samples):")
    for label in ["like", "dislike", "neutral"]:
        count = train_label_count.get(label, 0)
        percentage = count / len(train_samples) * 100 if len(train_samples) > 0 else 0
        print(f"  {label}: {count} ({percentage:.1f}%)")
    
    print(f"Validation Set ({len(val_samples)} samples):")
    for label in ["like", "dislike", "neutral"]:
        count = val_label_count.get(label, 0)
        percentage = count / len(val_samples) * 100 if len(val_samples) > 0 else 0
        print(f"  {label}: {count} ({percentage:.1f}%)")
    
    # 处理数据
    print("\n[DEBUG] Processing data...")
    train_processed = [process_data(sample) for sample in train_samples]
    val_processed = [process_data(sample) for sample in val_samples]
    
    # 创建Dataset
    train_data = Dataset.from_list(train_processed)
    val_data = Dataset.from_list(val_processed)

    device_index = Accelerator().process_index
    device_map = {"": device_index}

    # 使用更简单的tokenizer配置
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    
    # 强制设置tokenizer配置
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.unk_token if tokenizer.unk_token else "<pad>"
    
    tokenizer.padding_side = "left"
    
    # 禁用所有自动添加的特殊标记
    if hasattr(tokenizer, 'add_eos_token'):
        tokenizer.add_eos_token = False
    if hasattr(tokenizer, 'add_bos_token'):
        tokenizer.add_bos_token = False
    
    print(f"[DEBUG] Tokenizer config:")
    print(f"  pad_token: {tokenizer.pad_token}")
    print(f"  eos_token: {tokenizer.eos_token}")
    print(f"  bos_token: {tokenizer.bos_token}")

    base_model = LlamaForCausalLM.from_pretrained(
        model_name, 
        device_map=device_map,
        torch_dtype=torch.bfloat16
    )

    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable()

    # 如果是resume，直接从checkpoint加载LoRA模型
    if resume_from_checkpoint:
        print(f"Loading LoRA model from checkpoint: {resume_from_checkpoint}")
        base_model = PeftModel.from_pretrained(base_model, resume_from_checkpoint)
    else:
        # 新训练，创建新的LoRA配置
        peft_config = LoraConfig(
            r=8,
            lora_alpha=32,
            target_modules=['k_proj', 'v_proj', 'q_proj', 'o_proj'],
            lora_dropout=0.1,
            task_type="CAUSAL_LM",
        )
        base_model = get_peft_model(base_model, peft_config)
    
    base_model.train()
    base_model.print_trainable_parameters()

    def formatting_prompts_func(example):
        output_texts = []
        for i in range(len(example["prompt"])):
            text = f"{example['prompt'][i]}{example['completion'][i]}"
            output_texts.append(text)
        return output_texts
    
    # 使用最简单的response_template
    collator = DataCollatorForCompletionOnlyLM(
        response_template="Sentiment:", 
        tokenizer=tokenizer, 
        ignore_index=-100,
        mlm=False
    )

    training_args = TrainingArguments(
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        gradient_checkpointing=True,
        max_grad_norm=0.3,
        num_train_epochs=num_train_epochs, 
        learning_rate=learning_rate,
        bf16=True,
        save_strategy="steps",
        save_steps=eval_step,
        save_total_limit=10,
        load_best_model_at_end=True,
        eval_strategy="steps",
        eval_steps=eval_step,
        logging_steps=1,
        output_dir=output_dir,
        optim="paged_adamw_32bit",
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        report_to="wandb" if wandb_project else None,
        run_name=wandb_name,
        gradient_checkpointing_kwargs={'use_reentrant': True}, 
        save_only_model=True,
        ddp_find_unused_parameters=False,
    )

    trainer = SFTTrainer(
        base_model,
        train_dataset=train_data,
        eval_dataset=val_data,
        data_collator=collator,
        tokenizer=tokenizer,
        max_seq_length=cutoff_len,
        formatting_func=formatting_prompts_func,
        args=training_args,
    )

    print(f"Starting training with {len(train_data)} samples")
    # 如果已经加载了checkpoint的LoRA权重，就不需要再传resume_from_checkpoint
    # 只需要传递给trainer来恢复优化器状态等
    trainer.train(resume_from_checkpoint=resume_from_checkpoint if resume_from_checkpoint else None) 
    
    print("Training completed")
    trainer.save_model(output_dir)

    output_dir = os.path.join(output_dir, "final_checkpoint")
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

if __name__ == "__main__":
    fire.Fire(train)
