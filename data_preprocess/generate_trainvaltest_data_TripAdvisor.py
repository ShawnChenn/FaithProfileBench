#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import random
from collections import defaultdict
import os

random.seed(1958)


def generate_candidate_data(
    review_file="datasets/TripAdvisor/OriginalReviews.json",
    train_file="datasets/TripAdvisor/train.jsonl",
    val_file="datasets/TripAdvisor/validation.jsonl", 
    test_file="datasets/TripAdvisor/test.jsonl",
    output_train="datasets/TripAdvisor/train_with_labels_len70.jsonl",
    output_val="datasets/TripAdvisor/val_with_labels_len70.jsonl",
    output_test="datasets/TripAdvisor/test_with_labels_len70.jsonl",
    min_sequence_length=70,
    max_history=70
):
    
    with open(review_file, 'r', encoding='utf-8') as f:
        all_reviews = json.load(f)
    
    review_date_map = {}
    review_info_map = {}
    for review in all_reviews:
        key = (review['userID'], review['hotelID'])
        review_date_map[key] = review.get('reviewDate', '')
        review_info_map[key] = {
            'reviewDate': review.get('reviewDate', ''),
            'hotelTitle': review['hotelTitle'],
            'hotelCity': review.get('hotelCity', ''),
            'rating': review.get('rating', 0),
            'travelType': review.get('travelType', ''),
        }
    
    print(f"总评论数: {len(all_reviews)}")
    print(f"唯一(user,item)对: {len(review_date_map)}")
    
    all_interactions = []
    
    for file_path in [train_file, val_file, test_file]:
        if os.path.exists(file_path):
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    interaction = json.loads(line.strip())
                    all_interactions.append(interaction)
    
    print(f"合并后交互数: {len(all_interactions)}")
    
    # 为每个交互添加reviewDate
    print("\n⏰ 为交互添加reviewDate...")
    user_sequences = defaultdict(list)
    missing_date_count = 0
    
    for interaction in all_interactions:
        user_id = interaction['user']
        item_id = interaction['item']
        key = (user_id, item_id)
        
        # 优先使用train/val/test.jsonl中的review字段
        review_text = interaction.get('review', '')
        
        if key in review_info_map:
            info = review_info_map[key]
            enhanced_interaction = {
                'user': user_id,
                'item': item_id,
                'title': info['hotelTitle'],
                'city': info['hotelCity'],
                'review': review_text, 
                'label': info['rating'],
                'reviewDate': info['reviewDate'],
            }
        # else:
        #     # 如果在OriginalReviews中找不到，使用jsonl的原始数据
        #     enhanced_interaction = {
        #         'user': user_id,
        #         'item': item_id,
        #         'title': interaction.get('title', ''),
        #         'city': '',
        #         'review': review_text,
        #         'label': interaction.get('label', 3),
        #         'reviewDate': '',
        #     }
        #     missing_date_count += 1
        
        user_sequences[user_id].append(enhanced_interaction)
    
    print(f"用户数: {len(user_sequences)}")
    print(f"缺失reviewDate的交互数: {missing_date_count}")
    
    # 按reviewDate排序
    print("\n⏰ 按reviewDate排序...")
    for user_id in user_sequences:
        user_sequences[user_id].sort(key=lambda x: x.get('reviewDate', ''))
    
    # 筛选序列长度
    print(f"\n🔍 筛选序列长度 >= {min_sequence_length} 的用户...")
    filtered_user_sequences = {
        user_id: interactions 
        for user_id, interactions in user_sequences.items() 
        if len(interactions) >= min_sequence_length
    }
    
    print(f"筛选后用户数: {len(filtered_user_sequences)}")
    print(f"过滤掉的用户数: {len(user_sequences) - len(filtered_user_sequences)}")
    
    user_sequences = filtered_user_sequences
    
    # 使用last-out方式划分数据集
    print("\n📊 使用last-out方式生成数据集...")
    train_samples = []
    val_samples = []
    test_samples = []
    
    train_rating_dist = defaultdict(int)
    val_rating_dist = defaultdict(int)
    test_rating_dist = defaultdict(int)
    
    for user_id, interactions in user_sequences.items():
        # last-out: 最后一个作为test，倒数第二个作为val，倒数第三个作为train的target
        train_target = interactions[-3]
        val_target = interactions[-2]
        test_target = interactions[-1]
        
        train_rating_dist[train_target.get("label", "unknown")] += 1
        val_rating_dist[val_target.get("label", "unknown")] += 1
        test_rating_dist[test_target.get("label", "unknown")] += 1
        
        # ===== Train 数据 =====
        # 历史：从开始到倒数第4个（不包含最后3个）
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
            "hotelIDList": [inter["item"] for inter in train_history],
            "cityList": [inter.get("city", "") for inter in train_history],
            "reviewList": [inter.get("review", "") for inter in train_history],
            "ratingList": [inter.get("label", 0) for inter in train_history],
            "trueSelection": train_target["title"],
            "trueHotelID": train_target["item"],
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
            "hotelIDList": [inter["item"] for inter in val_history],
            "cityList": [inter.get("city", "") for inter in val_history],
            "reviewList": [inter.get("review", "") for inter in val_history],
            "ratingList": [inter.get("label", 0) for inter in val_history],
            "trueSelection": val_target["title"],
            "trueHotelID": val_target["item"],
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
            "hotelIDList": [inter["item"] for inter in test_history],
            "cityList": [inter.get("city", "") for inter in test_history],
            "reviewList": [inter.get("review", "") for inter in test_history],
            "ratingList": [inter.get("label", 0) for inter in test_history],
            "trueSelection": test_target["title"],
            "trueHotelID": test_target["item"],
            "targetRating": test_rating,
            "label": test_label,
        })
    
    print(f"\n📊 Label分布:")
    print(f"  Train: {dict(sorted(train_rating_dist.items()))}")
    print(f"  Val:   {dict(sorted(val_rating_dist.items()))}")
    print(f"  Test:  {dict(sorted(test_rating_dist.items()))}")
        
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


