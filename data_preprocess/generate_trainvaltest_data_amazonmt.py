#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import random
from collections import defaultdict
import os
import re

random.seed(1958)


def clean_amazon_title(title):
    """Clean Amazon title by removing brackets, HTML entities, and special chars"""
    title = re.sub(r"\[.*?\]", "", title)
    title = re.sub(r"&amp;?", "&", title)
    title = re.sub(r"[^\w\s&.,!?-]", "", title)
    return title.strip()


def generate_candidate_data(
    train_file="datasets/Amazon/MoviesAndTV/trainV2.jsonl",
    val_file="datasets/Amazon/MoviesAndTV/validationV2.jsonl",
    test_file="datasets/Amazon/MoviesAndTV/testV2.jsonl",
    output_train="datasets/Amazon/MoviesAndTV/train_with_labels_len70.jsonl",
    output_val="datasets/Amazon/MoviesAndTV/val_with_labels_len70.jsonl",
    output_test="datasets/Amazon/MoviesAndTV/test_with_labels_len70.jsonl",
    min_sequence_length=70,  
    max_history=70
):
    
    all_items = set()
    for file_path in [train_file, val_file, test_file]:
        if os.path.exists(file_path):
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    interaction = json.loads(line.strip())
                    clean_title = clean_amazon_title(interaction["title"])
                    if clean_title:
                        all_items.add(clean_title)
    all_items = list(all_items)
    print(f"总物品数: {len(all_items)}")
    
    user_sequences = defaultdict(list)
    for file_path in [train_file, val_file, test_file]:
        if os.path.exists(file_path):
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    interaction = json.loads(line.strip())
                    user_id = interaction["user"]
                    clean_title = clean_amazon_title(interaction["title"])
                    interaction["title"] = clean_title
                    user_sequences[user_id].append(interaction)
    
    for user_id in user_sequences:
        user_sequences[user_id].sort(key=lambda x: x.get("unixReviewTime", 0))
    
    print(f"加载用户数: {len(user_sequences)}")
    
    print(f"\n🔍 筛选序列长度 >= {min_sequence_length} 的用户...")
    filtered_user_sequences = {
        user_id: interactions 
        for user_id, interactions in user_sequences.items() 
        if len(interactions) >= min_sequence_length
    }
    
    print(f"筛选后用户数: {len(filtered_user_sequences)}")
    print(f"过滤掉的用户数: {len(user_sequences) - len(filtered_user_sequences)}")
    
    if not filtered_user_sequences:
        print("❌ 错误：没有符合条件的用户！")
        return 0, 0, 0
    
    user_sequences = filtered_user_sequences
    
    train_samples = []
    val_samples = []
    test_samples = []
        
    train_rating_dist = defaultdict(int)
    val_rating_dist = defaultdict(int)
    test_rating_dist = defaultdict(int)
    
    for user_id, interactions in user_sequences.items():
        train_target = interactions[-3]
        val_target = interactions[-2]
        test_target = interactions[-1]
        
        train_rating_dist[train_target.get("label", "unknown")] += 1
        val_rating_dist[val_target.get("label", "unknown")] += 1
        test_rating_dist[test_target.get("label", "unknown")] += 1
        
        train_history_end = -3
        train_history_start = max(-len(interactions), -(max_history + 3))
        train_history = interactions[train_history_start:train_history_end]
        
        train_rating = train_target.get("label", 3)
        if train_rating > 3:
            train_label = "like"
        elif train_rating == 3:
            train_label = "neutral"
        else:
            train_label = "dislike"
        
        train_samples.append({
            "user_id": user_id,
            "historyList": [inter["title"] for inter in train_history],
            "reviewList": [inter.get("review", "") for inter in train_history],
            "categoryList": [inter.get("category", []) for inter in train_history],
            "ratingList": [inter.get("label", 0) for inter in train_history],
            "trueSelection": train_target["title"],
            "targetRating": train_rating,
            "label": train_label,
        })
        
        val_history_end = -2
        val_history_start = max(-len(interactions), -(max_history + 2))
        val_history = interactions[val_history_start:val_history_end]        
        val_rating = val_target.get("label", 3)
        if val_rating > 3:
            val_label = "like"
        elif val_rating == 3:
            val_label = "neutral"
        else:
            val_label = "dislike"
        
        val_samples.append({
            "user_id": user_id,
            "historyList": [inter["title"] for inter in val_history],
            "reviewList": [inter.get("review", "") for inter in val_history],
            "categoryList": [inter.get("category", []) for inter in val_history],
            "ratingList": [inter.get("label", 0) for inter in val_history],
            "trueSelection": val_target["title"],
            "targetRating": val_rating,
            "label": val_label,
        })
        
        test_history_end = -1
        test_history_start = max(-len(interactions), -(max_history + 1))
        test_history = interactions[test_history_start:test_history_end]
        
        test_rating = test_target.get("label")
        if test_rating > 3:
            test_label = "like"
        elif test_rating == 3:
            test_label = "neutral"
        else:
            test_label = "dislike"
        
        test_samples.append({
            "user_id": user_id,
            "historyList": [inter["title"] for inter in test_history],
            "reviewList": [inter.get("review", "") for inter in test_history],
            "categoryList": [inter.get("category", []) for inter in test_history],
            "ratingList": [inter.get("label", 0) for inter in test_history],
            "trueSelection": test_target["title"],
            "targetRating": test_rating,
            "label": test_label,
        })
    
    print(f"\n📊 数据统计:")
    print(f"  Train: {len(train_samples)} 样本")
    print(f"  Val:   {len(val_samples)} 样本")
    print(f"  Test:  {len(test_samples)} 样本")
    
    print(f"\n💾 保存数据...")
    os.makedirs(os.path.dirname(output_train), exist_ok=True)
    
    with open(output_train, 'w', encoding='utf-8') as f:
        for sample in train_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')
    print(f"  ✅ Train: {output_train}")
    
    with open(output_val, 'w', encoding='utf-8') as f:
        for sample in val_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')
    print(f"  ✅ Val:   {output_val}")
    
    with open(output_test, 'w', encoding='utf-8') as f:
        for sample in test_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')
    print(f"  ✅ Test:  {output_test}")
     
    # return len(train_samples), len(val_samples), len(test_samples)


if __name__ == "__main__":
    import fire
    fire.Fire(generate_candidate_data)

