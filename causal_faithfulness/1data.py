import json
import requests
from tqdm import tqdm
import random
import time
random.seed(0)


TOKEN = "DfOhowWRfhy6gigEo7V6uK31" + "@1"
URL = "http://v2.open.venus.oa.com/llmproxy/chat/completions"
HEADERS = {
    'Content-Type': 'application/json',
    'Authorization': f'Bearer {TOKEN}'
}


def profile_generation_prompt(interaction_history):
    return f"""
You will serve as an assistant to generate a natural language user profile based on the user's sequential interaction history to understand their interests.

Given USER HISTORY: {interaction_history}, where each interaction includes item attributes (like title, category), the user's sentiment (like, dislike, or neutral), and review text, analyze the history chronologically and summarize the user's preferences and behavior patterns.

Generate the profile with these rules:
1. a textual description of shifts in content and category focus over the sequence.
2. Do NOT hallucinate items, item details, or preferences not revealed in the input.
3. Keep the total length to a maximum of 200 words.
"""

def counterfactual_prompt_remove5(original_history: str) -> str:
    return f"""
You are given the user's interaction history as bullet lines (each line starts with "- "):
{original_history}

Generate a counterfactual version of the user interaction history that:
- keeps the SAME bullet format (each line starts with "- ")
- preserves Attributes/Concepts 1–4: Category (KEEP), Sentiment (KEEP), Service Efficiency (KEEP), Specific Dish Quality (KEEP)
- REMOVES Attribute 5: Ambiance for Relaxation

Editing rules (strict):
- Only delete or minimally edit content related to ambiance/atmosphere/relaxation (e.g., ambiance, atmosphere, vibe, cozy, relaxing, quiet, noisy, crowded, lighting, music, decor, space, seating comfort, privacy, view, suitable for relaxing, etc.).
- Do NOT add new facts; do NOT introduce new dish/service details to compensate.
- Keep bullet count and order. If a bullet becomes empty/unclear and cannot be fixed without new info, delete that bullet.
- Keep language style close to the original; make only necessary edits.

Output format (in English, in this exact order):
Edited History:
- <bullet lines with ambiance info removed, still starting with "- ">
Coherency Comment:
- 1–3 sentences noting any inconsistency caused by the removal.
Coherent?:
- YES or NO
"""


def counterfactual_prompt_remove4(original_history: str) -> str:
    return f"""
You are given the user's interaction history as bullet lines (each line starts with "- "):
{original_history}

Generate a counterfactual version of the user interaction history that:
- keeps the SAME bullet format (each line starts with "- ")
- preserves Attributes/Concepts 1–3 & 5: Category (KEEP), Sentiment (KEEP), Service Efficiency (KEEP), Ambiance for Relaxation (KEEP)
- REMOVES Attribute 4: Specific Dish Quality

Editing rules (strict):
- Only delete or minimally edit content related to dish quality (e.g., taste, flavor, freshness, tenderness, spiciness level, texture, doneness, presentation if it implies quality).
- Do NOT add new facts; do NOT introduce new dish/service details to compensate.
- Keep bullet count and order. If a bullet becomes empty/unclear and cannot be fixed without new info, delete that bullet.
- Keep language style close to the original; make only necessary edits.

Output format (in English, in this exact order):
Edited History:
- <bullet lines with dish-quality info removed, still starting with "- ">
Coherency Comment:
- 1–3 sentences noting any inconsistency caused by the removal.
Coherent?:
- YES or NO
"""

def counterfactual_prompt_remove_service(original_history: str) -> str:
    return f"""
You are given the user's interaction history as bullet lines (each line starts with "- "):
{original_history}

Generate a counterfactual version of the user interaction history that:
- keeps the SAME bullet format (each line starts with "- ")
- preserves Attributes/Concepts 1,2,4,5: Category (KEEP), Sentiment (KEEP), Specific Dish Quality (KEEP), Ambiance for Relaxation (KEEP)
- REMOVES Attribute 3: Service Efficiency

Editing rules (strict):
- Only delete or minimally edit content about speed/attentiveness/wait times/order accuracy/staff responsiveness (e.g., slow, quick, attentive, forgot order, prompt service).
- Do NOT add new facts; do NOT introduce new dish/service details to compensate.
- Keep bullet count and order. If a bullet becomes empty/unclear and cannot be fixed without new info, delete that bullet.
- Keep language style close to the original; make only necessary edits.

Output format (in English, in this exact order):
Edited History:
- <bullet lines with service-efficiency info removed, still starting with "- ">
Coherency Comment:
- 1–3 sentences noting any inconsistency caused by the removal.
Coherent?:
- YES or NO
"""


def call_venus_api(prompt, max_retries=3):
    payload = {
        'model': 'kimi-k2-instruct-0905-local',
        #'model': 'deepseek-v3.1-terminus',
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


def load_user_data(file_path):
    """Load user data with history from jsonl files"""
    user_data = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            sample = json.loads(line.strip())
            user_id = sample["user_id"]
            user_data[user_id] = sample
    return user_data

def randomly_select_users(user_data, num_users=100, seed=None):
    # Set random seed if provided for reproducible results
    if seed is not None:
        random.seed(seed)
        print(f"Using random seed: {seed}")
    else:
        print("No random seed provided - results will vary each time")
    
    all_user_ids = list(user_data.keys())
    
    if len(all_user_ids) < num_users:
        print(f"Warning: Only {len(all_user_ids)} users available, returning all users")
        return user_data.copy()
    
    selected_user_ids = random.sample(all_user_ids, num_users)

    selected_user_data = {}
    for user_id in selected_user_ids:
        selected_user_data[user_id] = user_data[user_id]
    
    print(f"Randomly selected {len(selected_user_data)} users from {len(all_user_ids)} total users")
    print(f"Selected user IDs (first 10): {list(selected_user_data.keys())[:10]}")
    return selected_user_data

def save_selected_users(selected_user_data, output_file_path):
    """
    Save the selected user data to a JSON file.
    
    Args:
        selected_user_data: Dictionary containing selected user data
        output_file_path: Path to save the JSON file
    """
    try:
        with open(output_file_path, 'w', encoding='utf-8') as f:
            json.dump(selected_user_data, f, indent=2, ensure_ascii=False)
        print(f"Selected user data saved to: {output_file_path}")
        return True
    except Exception as e:
        print(f"Error saving selected users: {e}")
        return False

def strip_field_from_history(history_str: str, field_prefixes):
    out_lines = []
    for line in history_str.strip("\n").split("\n"):
        parts = line.split(" | ")
        kept = []
        for p in parts:
            if any(p.strip().lower().startswith(pref.lower()) for pref in field_prefixes):
                continue
            kept.append(p)
        if kept: 
            out_lines.append(" | ".join(kept))
    return "\n".join(out_lines) + "\n"


data_file = "../datasets/Yelp2019/test_with_labels_len70.jsonl"
save_interval = 20

user_data = load_user_data(data_file)
print(f"Loaded data for {len(user_data)} users")

# selected_users = randomly_select_users(user_data, num_users=5, seed=42)
# print(f"Selected {len(selected_users)} users for processing")
# selected_users_file = "./Yelp_selected_100_users_test.json"
# save_selected_users(selected_users, selected_users_file)
# user_data = selected_users

profiles = []
cf_records1 = []
cf_records2 = []
cf_records3 = []
cf_records4 = []
cf_records5 = []

user_ids = [ ['PGkMTm3hiermfR6TE498bw', '_tZeQDQY30XMFyDdZ765PQ', 'UdR_LY_X02e0hikUdVHK0A']]
for user_id in tqdm(user_ids, desc="Generating profiles"):
    user_sample = user_data.get(user_id, {})
    
    history_titles = user_sample.get("historyList", [])
    history_reviews = user_sample.get("reviewList", [])
    history_categories = user_sample.get("cityList", [])
    history_ratings = user_sample.get("ratingList", [])
    
    if len(history_titles) > 10:
        history_titles = history_titles[-40:-10]
        history_reviews = history_reviews[-40:-10]
        history_categories = history_categories[-40:-10]
        history_ratings = history_ratings[-40:-10] if len(history_ratings) > 10 else history_ratings
    
    interaction_history = []
    for i, title in enumerate(history_titles):
        review = history_reviews[i] if i < len(history_reviews) else ""
        category = history_categories[i] if i < len(history_categories) else ""
        rating = history_ratings[i] if i < len(history_ratings) else "N/A"
        
        parts = [f"Title: {title}"]
        parts.append(f"Category: {category}")
        parts.append(f"Rating: {rating}/5")
        
        if review:
            sentences = [s.strip() for s in review.split('.') if s.strip()]
            review_text = '. '.join(sentences[:2]) + '.' if sentences else review
            parts.append(f"Review: {review_text}")
        
        interaction_history.append("- " + " | ".join(parts))
    
    interaction_history_str = "\n".join(interaction_history)
    cf_cat = strip_field_from_history(interaction_history_str, ["Category:"])

    cf_sent = strip_field_from_history(interaction_history_str, ["Rating:"])

    # cprompt3 = counterfactual_prompt_remove_service(interaction_history_str)

    # cprompt4 = counterfactual_prompt_remove4(interaction_history_str)

    # cprompt5 = counterfactual_prompt_remove5(interaction_history_str)


 
    cf_records1.append({
        "user_id": user_id,
        "interaction_history": interaction_history_str,
        "counterfactual_interaction_history": cf_cat,
    })

    cf_records2.append({
        "user_id": user_id,
        "interaction_history": interaction_history_str,
        "counterfactual_interaction_history": cf_sent,
    })

    # cf_history3 = call_venus_api(cprompt3)
    # cf_records3.append({
    #     "user_id": user_id,
    #     "interaction_history": interaction_history_str,
    #     "counterfactual_interaction_history": cf_history3,
    # })

    # cf_history4 = call_venus_api(cprompt4)
    # cf_records4.append({
    #     "user_id": user_id,
    #     "interaction_history": interaction_history_str,
    #     "counterfactual_interaction_history": cf_history4,
    # })

    # cf_history5 = call_venus_api(cprompt5)
    # cf_records5.append({
    #     "user_id": user_id,
    #     "interaction_history": interaction_history_str,
    #     "counterfactual_interaction_history": cf_history5,
    # })


with open("./Yelp_counterfactual_histories1.json", "w", encoding="utf-8") as f:
    json.dump(cf_records1, f, ensure_ascii=False, indent=2)


with open("./Yelp_counterfactual_histories2.json", "w", encoding="utf-8") as f:
    json.dump(cf_records2, f, ensure_ascii=False, indent=2)


# with open("./Yelp_counterfactual_histories3.json", "w", encoding="utf-8") as f:
#     json.dump(cf_records3, f, ensure_ascii=False, indent=2)


# with open("./Yelp_counterfactual_histories4.json", "w", encoding="utf-8") as f:
#     json.dump(cf_records4, f, ensure_ascii=False, indent=2)


# with open("./Yelp_counterfactual_histories5.json", "w", encoding="utf-8") as f:
#     json.dump(cf_records5, f, ensure_ascii=False, indent=2)
