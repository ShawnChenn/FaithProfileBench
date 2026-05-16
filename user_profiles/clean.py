import json
with open("amazon_profiles_review+history_qwen3_8b_v2.json") as f:
    profiles_data = json.load(f)

# 截取每个 profile 中 </think> 之后的内容
profiles = {}
cleaned_profiles_data = []
for item in profiles_data:
    profile_text = item["profile"]
    
    if "</think>" in profile_text:
        profile_text = profile_text.split("</think>", 1)[1].strip()
    if "<answer>" in profile_text:
        profile_text = profile_text.split("<answer>", 1)[1].strip()
    print(profile_text)
    profiles[item["user_id"]] = profile_text
    
    # 保存清理后的数据
    cleaned_profiles_data.append({
        "user_id": item["user_id"],
        "profile": profile_text
    })

print(f"Loaded {len(profiles)} user profiles")

# 保存到新文件
output_file = "amazon_profiles_review+history_qwen3_32b_v2_cleaned.json"
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(cleaned_profiles_data, f, indent=4, ensure_ascii=False)
print(f"Cleaned profiles saved to: {output_file}")

