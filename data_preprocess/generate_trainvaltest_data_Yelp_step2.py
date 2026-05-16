#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
import random
from collections import defaultdict
import os

random.seed(1958)


def generate_candidate_data(
    processed_file="datasets/Yelp2019/processed_user_data.jsonl",
    output_train="datasets/Yelp2019/train_with_labels_len70.jsonl",
    output_val="datasets/Yelp2019/val_with_labels_len70.jsonl",
    output_test="datasets/Yelp2019/test_with_labels_len70.jsonl",
    min_sequence_length=100,
    max_history=100
):
    
    user_sequences = {}
    
    with open(processed_file, 'r', encoding='utf-8') as f:
        for line in f:
            user_record = json.loads(line.strip())
            user_id = user_record['user_id']
            interactions = user_record['interactions']
            
            formatted_interactions = []
            for item in interactions:
                formatted_interactions.append({
                    'user': user_id,
                    'item': item['business_id'],
                    'title': item['business_name'],
                    'city': item.get('business_city', ''),
                    'state': item.get('business_state', ''),
                    'categories': item.get('business_categories', ''),
                    'review': item['review_text'],
                    'label': item['review_stars'],
                    'reviewDate': item['review_date'],
                })
            
            user_sequences[user_id] = formatted_interactions
    
    print(f"加载用户数: {len(user_sequences)}")
    
    filtered_user_sequences = {
        user_id: interactions 
        for user_id, interactions in user_sequences.items() 
        if len(interactions) >= min_sequence_length
    }
    
    print(f"筛选后用户数: {len(filtered_user_sequences)}")
    print(f"过滤掉的用户数: {len(user_sequences) - len(filtered_user_sequences)}")
    
    if not filtered_user_sequences:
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
            "businessIDList": [inter["item"] for inter in train_history],
            "cityList": [inter.get("city", "") for inter in train_history],
            "stateList": [inter.get("state", "") for inter in train_history],
            "categoryList": [inter.get("categories", "") for inter in train_history],
            "reviewList": [inter.get("review", "") for inter in train_history],
            "ratingList": [inter.get("label", 0) for inter in train_history],
            "trueSelection": train_target["title"],
            "trueBusinessID": train_target["item"],
            "trueCity": train_target.get("city", ""),
            "trueState": train_target.get("state", ""),
            "trueCategories": train_target.get("categories", ""),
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
            "businessIDList": [inter["item"] for inter in val_history],
            "cityList": [inter.get("city", "") for inter in val_history],
            "stateList": [inter.get("state", "") for inter in val_history],
            "categoryList": [inter.get("categories", "") for inter in val_history],
            "reviewList": [inter.get("review", "") for inter in val_history],
            "ratingList": [inter.get("label", 0) for inter in val_history],
            "trueSelection": val_target["title"],
            "trueBusinessID": val_target["item"],
            "trueCity": val_target.get("city", ""),
            "trueState": val_target.get("state", ""),
            "trueCategories": val_target.get("categories", ""),
            "targetRating": val_rating,
            "label": val_label,
        })
        
        test_history_end = -1
        test_history_start = max(-len(interactions), -(max_history + 1))
        test_history = interactions[test_history_start:test_history_end]
        
        test_rating = test_target.get("label", 3)
        if test_rating > 3:
            test_label = "like"
        elif test_rating == 3:
            test_label = "neutral"
        else:
            test_label = "dislike"
        
        test_samples.append({
            "user_id": user_id,
            "historyList": [inter["title"] for inter in test_history],
            "businessIDList": [inter["item"] for inter in test_history],
            "cityList": [inter.get("city", "") for inter in test_history],
            "stateList": [inter.get("state", "") for inter in test_history],
            "categoryList": [inter.get("categories", "") for inter in test_history],
            "reviewList": [inter.get("review", "") for inter in test_history],
            "ratingList": [inter.get("label", 0) for inter in test_history],
            "trueSelection": test_target["title"],
            "trueBusinessID": test_target["item"],
            "trueCity": test_target.get("city", ""),
            "trueState": test_target.get("state", ""),
            "trueCategories": test_target.get("categories", ""),
            "targetRating": test_rating,
            "label": test_label,
        })
    
    print(f"\n📊 数据统计:")
    print(f"  Train: {len(train_samples)} 样本")
    print(f"  Val:   {len(val_samples)} 样本")
    print(f"  Test:  {len(test_samples)} 样本")
    
    print(f"\n📊 Label分布:")
    print(f"  Train: {dict(sorted(train_rating_dist.items()))}")
    print(f"  Val:   {dict(sorted(val_rating_dist.items()))}")
    print(f"  Test:  {dict(sorted(test_rating_dist.items()))}")
    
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
        
    return len(train_samples), len(val_samples), len(test_samples)


if __name__ == "__main__":
    import fire
    fire.Fire(generate_candidate_data)

