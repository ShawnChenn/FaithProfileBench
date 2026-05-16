"""
prepare_profiles_simple.py
最简化的profile准备脚本 - 从meta文件读取
"""
import json
import pickle
import os

def prepare_simple_profiles(
    meta_file="meta_Movies_and_TV.json",
    user_profile_path="user_profiles/amazon_profiles_review+history_gpt4o_V2.json",
    output_dir="EasyRec/data/amazon"
):
    """
    按最简原则准备user和item profiles
    """
    
    print("Loading mappings...")
    with open(f"{output_dir}/mappings.pkl", 'rb') as f:
        mappings = pickle.load(f)
    
    user_to_id = mappings['user_to_id']  # 原始user_id -> 数字ID
    item_to_id = mappings['item_to_id']  # 原始item_id -> 数字ID
    
    # 2. 准备User Profiles
    print("\nPreparing user profiles...")
    with open(user_profile_path, 'r', encoding='utf-8') as f:
        user_profiles_raw = json.load(f)
    
    user_profiles = []
    for user_data in user_profiles_raw:
        original_user_id = user_data['user_id']
        if original_user_id in user_to_id:
            mapped_id = user_to_id[original_user_id]
            user_profiles.append({
                'user_id': mapped_id,  # 使用mapping后的数字ID
                'profile': user_data['profile']  # GPT4o生成的profile文本
            })
    
    user_profiles.sort(key=lambda x: x['user_id'])
    
    with open(f"{output_dir}/user_profile.json", 'w', encoding='utf-8') as f:
        for profile in user_profiles:
            f.write(json.dumps(profile, ensure_ascii=False) + '\n')
    
    print(f"✅ Saved {len(user_profiles)} user profiles")
    print("\nPreparing item profiles...")
    print(f"Loading {meta_file}...")
    
    items_meta = {}
    with open(meta_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                try:
                    meta_data = json.loads(line.strip())
                    if "title" in meta_data:
                        title = str(meta_data["title"])
                        items_meta[title] = {
                            "category": meta_data.get("category", [])
                        }
                except json.JSONDecodeError:
                    continue
    
    print(f"Loaded {len(items_meta)} items from meta file")
    
    item_profiles = []
    missing_count = 0
    
    for original_item_id, mapped_id in item_to_id.items():
        if original_item_id not in items_meta:
            profile = f"{original_item_id}" 
            item_profiles.append({
            'item_id': mapped_id,
            'profile': profile})
        else:
            item_data = items_meta[original_item_id]
            title = original_item_id
            categories = item_data.get('category', [])
        
            if isinstance(categories, list):
                category_str = ', '.join(categories)
            else:
                category_str = str(categories) if categories else ''
        
            profile = f"{title}. {category_str}" if category_str else title
            print(f"Profile: {profile}")
            item_profiles.append({
            'item_id': mapped_id,
            'profile': profile})
    
    item_profiles.sort(key=lambda x: x['item_id'])
    
    with open(f"{output_dir}/item_profile.json", 'w', encoding='utf-8') as f:
        for profile in item_profiles:
            f.write(json.dumps(profile, ensure_ascii=False) + '\n')
    
    print(f"✅ Saved {len(item_profiles)} item profiles")
    
    print("\n" + "="*50)
    print("Summary:")
    print(f"  Total users in mapping: {len(user_to_id)}")
    print(f"  Users with profiles: {len(user_profiles)}")
    print(f"  Total items in mapping: {len(item_to_id)}")
    print(f"  Items with profiles: {len(item_profiles)}")
    print(f"  Items with meta info: {len(item_profiles) - missing_count}")
    print(f"  Items without meta (using ID as title): {missing_count}")
    print("="*50)

if __name__ == "__main__":
    import fire
    fire.Fire(prepare_simple_profiles)

