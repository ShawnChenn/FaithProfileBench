import json
import os

def extract_three_fields(profile_str):
    """提取三个指定字段"""
    try:
        cleaned = profile_str.strip()
        
        # 移除markdown代码块
        if "```json" in cleaned:
            start = cleaned.find("```json") + 7
            end = cleaned.find("```", start)
            cleaned = cleaned[start:end].strip()
        elif "```" in cleaned:
            start = cleaned.find("```") + 3
            end = cleaned.find("```", start)
            cleaned = cleaned[start:end].strip()
        
        data = json.loads(cleaned)
        
        if isinstance(data, dict):
            result = {k: data[k] for k in ["temporal_preference_summary"] if k in data}
            return json.dumps(result, ensure_ascii=False) if result else profile_str
        
        return profile_str
    except:
        return profile_str


def filter_profiles(input_file, output_file):
    """读取、过滤、保存"""
    with open(input_file, 'r', encoding='utf-8') as f:
        profiles = json.load(f)
    
    filtered = [{"user_id": p['user_id'], "profile": extract_three_fields(p['profile'])} for p in profiles]
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(filtered, f, indent=4, ensure_ascii=False)


def main(input_file="amazon_profiles_review+history_gpt4.1_semi.json", output_file=None):
    if not os.path.exists(input_file):
        return
    
    if output_file is None:
        output_file = f"{os.path.splitext(input_file)[0]}_filtered_1fields.json"
    
    filter_profiles(input_file, output_file)


if __name__ == "__main__":
    import fire
    fire.Fire(main)

