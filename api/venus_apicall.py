import json
import requests
from tqdm import tqdm
import random
import time

random.seed(0)

# Venus API配置
TOKEN = "DfOhowWRfhy6gigEo7V6uK31" + "@1"
URL = "http://v2.open.venus.oa.com/llmproxy/chat/completions"
HEADERS = {
    'Content-Type': 'application/json',
    'Authorization': f'Bearer {TOKEN}'
}


def call_venus_api(prompt, max_retries=3):
    payload = {
        'model': 'kimi-k2-instruct-0905-local',
        'messages': [
            {'role': 'user', 'content': prompt}
        ]
    }
    
    for attempt in range(max_retries):
        try:
            response = requests.post(URL, headers=HEADERS, data=json.dumps(payload), timeout=120)
            if response.status_code == 200:
                result = response.json()
                return result['choices'][0]['message']['content'].strip()
            else:
                print(f"API error (attempt {attempt+1}): {response.status_code}")
                time.sleep(2)
        except Exception as e:
            print(f"Request error (attempt {attempt+1}): {e}")
            time.sleep(2)
    return None
    
def create_prompt(interaction_history):
    return f"""
You will serve as an assistant to generate a natural language user profile based on the user's sequential interaction history to understand their interests.

Given USER HISTORY: {interaction_history}, where each interaction includes item attributes (like title, category), the user's sentiment (like, dislike, or neutral), and review text, analyze the history chronologically and summarize the user's preferences and behavior patterns.

Generate the profile with these rules:
1. a textual description of shifts in content and category focus over the sequence.
2. Do NOT hallucinate items, item details, or preferences not revealed in the input.
3. Keep the total length to a maximum of 200 words.
"""




def load_user_data(file_path):
    """Load user data with history from jsonl files"""
    user_data = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            sample = json.loads(line.strip())
            user_id = sample["user_id"]
            user_data[user_id] = sample
    return user_data


data_file = "../datasets/TripAdvisor/train_with_labels_len70.jsonl"
output_file = "../user_profiles/TripAdvisor_profiles_review+history_kimik2.json"
save_interval = 10

user_data = load_user_data(data_file)
print(f"Loaded data for {len(user_data)} users")

profiles = []
for user_id in tqdm(user_data.keys(), desc="Generating profiles"):
    user_sample = user_data.get(user_id, {})
    
    history_titles = user_sample.get("historyList", [])
    history_reviews = user_sample.get("reviewList", [])
    history_categories = user_sample.get("cityList", [])
    history_ratings = user_sample.get("ratingList", [])
    
    if len(history_titles) > 10:
        history_titles = history_titles[:-10]
        history_reviews = history_reviews[:-10]
        history_categories = history_categories[:-10]
        history_ratings = history_ratings[:-10] if len(history_ratings) > 10 else history_ratings
    
    interaction_history = []
    for i, title in enumerate(history_titles):
        review = history_reviews[i] if i < len(history_reviews) else ""
        category = history_categories[i] if i < len(history_categories) else ""
        rating = history_ratings[i] if i < len(history_ratings) else "N/A"
        
        parts = [f"Title: {title}"]
        parts.append(f"Category: {category}")
        parts.append(f"Rating: {rating}/5")
        
        if review:
            # sentences = [s.strip() for s in review.split('.') if s.strip()]
            # review_text = '. '.join(sentences[:2]) + '.' if sentences else review
            parts.append(f"Review: {review}")
        
        interaction_history.append("- " + " | ".join(parts))
    
    interaction_history_str = "\n".join(interaction_history)
    prompt = create_prompt(interaction_history_str)
    summary = call_venus_api(prompt)
    
    if summary:
        profiles.append({
            "user_id": user_id,
            "profile": summary.replace("\n", " ")
        })
        
        if len(profiles) % save_interval == 0:
            with open(output_file, "w", encoding='utf-8') as f:
                json.dump(profiles, f, indent=4, ensure_ascii=False)
            print(f"\nSaved {len(profiles)} profiles")
    else:
        print(f"\nFailed for user {user_id}")
    
    time.sleep(0.5)

with open(output_file, "w", encoding='utf-8') as f:
    json.dump(profiles, f, indent=4, ensure_ascii=False)

print(f"\n✅ Completed! Saved {len(profiles)} profiles to {output_file}")
