import os
import torch
import json
from datasets import Dataset
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM
from peft import LoraConfig, get_peft_model
from transformers import LlamaForCausalLM, LlamaTokenizer, AutoTokenizer, TrainingArguments
from accelerate import Accelerator
import fire
from collections import Counter
import random
random.seed(1958)

def train(
    output_dir="",
    train_data_file="datasets/Amazon/MoviesAndTV/train_with_labels_len70.jsonl",
    val_data_file="datasets/Amazon/MoviesAndTV/val_with_labels_len70.jsonl",
    model_name="",
    wandb_project: str = "",
    wandb_name: str = "",
    gradient_accumulation_steps: int = 1,
    batch_size: int = 8,
    num_train_epochs: int = 5,
    learning_rate: float = 2e-5,
    cutoff_len: int = 4096,
    eval_step=0.05,
):
    if wandb_project:
        os.environ['WANDB_PROJECT'] = wandb_project
    
    def process_data(data_point):
        history_titles = data_point.get("historyList", [])
        history_categories = data_point.get("categoryList", [])
        history_ratings = data_point.get("ratingList", [])
        history_reviews = data_point.get("reviewList", [])
        
        history_titles = history_titles[-10:]
        history_categories = history_categories[-10:]
        history_ratings = history_ratings[-10:]
        history_reviews = history_reviews[-10:] 
        
        def get_first_two_sentences(text):
            sentences = [s.strip() for s in text.split('.') if s.strip()]
            return '. '.join(sentences[:2]) + '.' if sentences else text

        history_reviews = [get_first_two_sentences(review) for review in history_reviews]


        recent_data = list(zip(history_titles, history_categories, history_ratings, history_reviews))
        
        history_items = []
        for i, (title, category, rating, review) in enumerate(recent_data):
            
            parts = [f"Title: {title}"]
            
            if category:
                if isinstance(category, list) and len(category) > 0:
                    if isinstance(category[0], list):
                        category_str = " > ".join(str(c) for c in category[0])
                    else:
                        category_str = " > ".join(str(c) for c in category)
                    parts.append(f"Category: {category_str}")
            
            if rating > 3:
                sentiment = "like"
            elif rating == 3:
                sentiment = "neutral"
            else:
                sentiment = "dislike"
            parts.append(f"Sentiment: {sentiment}")
            
            if review:
                parts.append(f"Review: {review}")
            
            history_items.append(" | ".join(parts))
        
        history_str = "\n".join([f"{i+1}. {item}" for i, item in enumerate(history_items)])
        target_item = data_point.get("trueSelection", "")
        target_label = data_point.get("label", "None")
        prompt = f"Predict the user's sentiment (like/neutral/dislike) for the target item based on their history. Output only one word in lowercase.\n\nUser History:\n{history_str}\n\nTarget Item: {target_item}\nSentiment:"
        print(prompt)
        
        #prompt = f"Predict sentiment for: {target_item}\nHistory:\n{history_str}\nSentiment:"
        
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
    
    print("\n[DEBUG] Processing data...")
    train_processed = [process_data(sample) for sample in train_samples]
    val_processed = [process_data(sample) for sample in val_samples]
    
    train_data = Dataset.from_list(train_processed)
    val_data = Dataset.from_list(val_processed)

    device_index = Accelerator().process_index
    device_map = {"": device_index}

    base_model = LlamaForCausalLM.from_pretrained(
        model_name, 
        device_map=device_map,
        torch_dtype=torch.bfloat16
    )

    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable()

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.unk_token if tokenizer.unk_token else "<pad>"
    
    tokenizer.padding_side = "left"
    
    
    if hasattr(tokenizer, 'add_eos_token'):
        tokenizer.add_eos_token = False
    if hasattr(tokenizer, 'add_bos_token'):
        tokenizer.add_bos_token = False
    
    print(f"[DEBUG] Tokenizer config:")
    print(f"  pad_token: {tokenizer.pad_token}")
    print(f"  eos_token: {tokenizer.eos_token}")
    print(f"  bos_token: {tokenizer.bos_token}")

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
    trainer.train() 
    
    print("Training completed")
    trainer.save_model(output_dir)

    output_dir = os.path.join(output_dir, "final_checkpoint")
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

if __name__ == "__main__":
    fire.Fire(train)
