#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
import gzip
from collections import defaultdict
import os
from tqdm import tqdm

def load_yelp_reviews(review_file, max_reviews=None):
    reviews = []
    
    open_func = gzip.open if review_file.endswith('.gz') else open
    mode = 'rt' if review_file.endswith('.gz') else 'r'
    
    try:
        with open_func(review_file, mode, encoding='utf-8') as f:
            for idx, line in enumerate(tqdm(f, desc="Loading reviews")):
                if max_reviews and idx >= max_reviews:
                    break
                
                review = json.loads(line.strip())
                reviews.append({
                    'user_id': review.get('user_id', ''),
                    'business_id': review.get('business_id', ''),
                    'stars': review.get('stars', 0),
                    'text': review.get('text', ''),
                    'date': review.get('date', ''),
                    'useful': review.get('useful', 0),
                    'funny': review.get('funny', 0),
                    'cool': review.get('cool', 0),
                })
    except FileNotFoundError:
        return []
    
    print(f"loading {len(reviews)} 条评论")
    return reviews


def load_yelp_businesses(business_file, max_businesses=None):
    businesses = {}
    
    open_func = gzip.open if business_file.endswith('.gz') else open
    mode = 'rt' if business_file.endswith('.gz') else 'r'
    
    try:
        with open_func(business_file, mode, encoding='utf-8') as f:
            for idx, line in enumerate(tqdm(f, desc="Loading businesses")):
                if max_businesses and idx >= max_businesses:
                    break
                
                business = json.loads(line.strip())
                businesses[business['business_id']] = {
                    'name': business.get('name', ''),
                    'city': business.get('city', ''),
                    'state': business.get('state', ''),
                    'categories': business.get('categories', ''),
                    'stars': business.get('stars', 0),
                    'review_count': business.get('review_count', 0),
                }
    except FileNotFoundError:
        return {}
    
    return businesses


def load_yelp_users(user_file, max_users=None):
    users = {}
    
    open_func = gzip.open if user_file.endswith('.gz') else open
    mode = 'rt' if user_file.endswith('.gz') else 'r'
    
    try:
        with open_func(user_file, mode, encoding='utf-8') as f:
            for idx, line in enumerate(tqdm(f, desc="Loading users")):
                if max_users and idx >= max_users:
                    break
                
                user = json.loads(line.strip())
                users[user['user_id']] = {
                    'name': user.get('name', ''),
                    'review_count': user.get('review_count', 0),
                    'average_stars': user.get('average_stars', 0),
                    'yelping_since': user.get('yelping_since', ''),
                }
    except FileNotFoundError:
        return {}
    
    return users


def merge_data(reviews, businesses, users=None):
    merged_data = []
    missing_business_count = 0
    
    for review in tqdm(reviews, desc="Merging data"):
        business_id = review['business_id']
        user_id = review['user_id']
        
        if business_id in businesses:
            business_info = businesses[business_id]
        else:
            business_info = {
                'name': '',
                'city': '',
                'state': '',
                'categories': '',
                'stars': 0,
                'review_count': 0,
            }
            missing_business_count += 1
        
        user_info = {}
        if users and user_id in users:
            user_info = users[user_id]
        
        merged_item = {
            'user_id': user_id,
            'business_id': business_id,
            'business_name': business_info['name'],
            'business_city': business_info['city'],
            'business_state': business_info['state'],
            'business_categories': business_info['categories'],
            'business_stars': business_info['stars'],
            'review_stars': review['stars'],
            'review_text': review['text'],
            'review_date': review['date'],
        }
        
        if user_info:
            merged_item['user_name'] = user_info.get('name', '')
            merged_item['user_review_count'] = user_info.get('review_count', 0)
            merged_item['user_average_stars'] = user_info.get('average_stars', 0)
        
        merged_data.append(merged_item)
    
    if missing_business_count > 0:
        print(f"⚠️  缺失商店信息的评论数: {missing_business_count}")
    
    return merged_data


def group_by_user(merged_data, min_interactions=5):
    user_data = defaultdict(list)
    
    for item in tqdm(merged_data, desc="Grouping by user"):
        user_data[item['user_id']].append(item)
    
    filtered_user_data = {
        user_id: interactions
        for user_id, interactions in user_data.items()
        if len(interactions) >= min_interactions
    }
    
    print(f"  原始用户数: {len(user_data)}")
    print(f"  筛选后用户数 (>={min_interactions}): {len(filtered_user_data)}")
    print(f"  过滤掉的用户数: {len(user_data) - len(filtered_user_data)}")
    return filtered_user_data


def filter_by_item_interactions(user_data, min_item_interactions=20):
    item_interaction_count = defaultdict(int)
    for interactions in user_data.values():
        for item in interactions:
            item_interaction_count[item['business_id']] += 1
    
    valid_items = {
        item_id for item_id, count in item_interaction_count.items()
        if count >= min_item_interactions
    }
    
    filtered_user_data = {}
    total_removed_interactions = 0
    
    for user_id, interactions in tqdm(user_data.items(), desc="Filtering items"):
        filtered_interactions = [
            item for item in interactions
            if item['business_id'] in valid_items
        ]
        
        removed = len(interactions) - len(filtered_interactions)
        total_removed_interactions += removed
        
        if filtered_interactions:
            filtered_user_data[user_id] = filtered_interactions    
    return filtered_user_data


def save_processed_data(user_data, output_file, sort_by_date=True):
    if sort_by_date:
        for user_id in tqdm(user_data, desc="Sorting by date"):
            user_data[user_id].sort(key=lambda x: x.get('review_date', ''))
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for user_id, interactions in tqdm(user_data.items(), desc="Saving data"):
            user_record = {
                'user_id': user_id,
                'interactions': interactions,
                'num_interactions': len(interactions)
            }
            f.write(json.dumps(user_record, ensure_ascii=False) + '\n')

def save_statistics(user_data, businesses, output_file):
    total_interactions = sum(len(interactions) for interactions in user_data.values())
    avg_interactions = total_interactions / len(user_data) if user_data else 0
    
    rating_dist = defaultdict(int)
    for interactions in user_data.values():
        for item in interactions:
            rating_dist[item['review_stars']] += 1
    
    category_count = defaultdict(int)
    for business in businesses.values():
        if business['categories']:
            cats = [c.strip() for c in business['categories'].split(',')]
            for cat in cats:
                category_count[cat] += 1
    
    top_categories = sorted(category_count.items(), key=lambda x: x[1], reverse=True)[:20]
    stats = {
        'total_users': len(user_data),
        'total_interactions': total_interactions,
        'avg_interactions_per_user': avg_interactions,
        'total_businesses': len(businesses),
        'rating_distribution': dict(sorted(rating_dist.items())),
        'top_20_categories': top_categories,
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    
    print(f"✅ 统计信息已保存: {output_file}")
    print(f"\n统计摘要:")
    print(f"  总用户数: {stats['total_users']}")
    print(f"  总交互数: {stats['total_interactions']}")
    print(f"  平均交互数/用户: {stats['avg_interactions_per_user']:.2f}")
    print(f"  总商店数: {stats['total_businesses']}")
    print(f"  评分分布: {stats['rating_distribution']}")


def main(
    review_file="datasets/Yelp2019/yelp_academic_dataset_review.json",
    business_file="datasets/Yelp2019/yelp_academic_dataset_business.json",
    user_file="datasets/Yelp2019/yelp_academic_dataset_user.json",
    output_file="datasets/Yelp2019/processed_user_data.jsonl",
    stats_file="datasets/Yelp2019/statistics.json",
    min_user_interactions=20,
    min_item_interactions=20,
    max_reviews=None,
    max_businesses=None,
    max_users=None,
    load_user_info=False,
):
    reviews = load_yelp_reviews(review_file, max_reviews)
    businesses = load_yelp_businesses(business_file, max_businesses)
    users = None
    if load_user_info and os.path.exists(user_file):
        users = load_yelp_users(user_file, max_users)
    
    merged_data = merge_data(reviews, businesses, users)
    user_data = group_by_user(merged_data, min_user_interactions)
    iteration = 0
    max_iterations = 10
    
    while iteration < max_iterations:
        iteration += 1
        user_data = filter_by_item_interactions(user_data, min_item_interactions)
        user_data = {
            user_id: interactions
            for user_id, interactions in user_data.items()
            if len(interactions) >= min_user_interactions
        }
     
    
    print(f"  用户数: {len(user_data)}")
    print(f"  总交互数: {sum(len(interactions) for interactions in user_data.values())}")
    save_processed_data(user_data, output_file, sort_by_date=True)
    save_statistics(user_data, businesses, stats_file)


if __name__ == "__main__":
    import fire
    fire.Fire(main)

