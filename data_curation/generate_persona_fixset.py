import json
import random
import numpy as np
import os
from collections import defaultdict
from tqdm import tqdm

random.seed(0)
np.random.seed(0)


def create_persona_generation_prompt(all_users_data):
    """Create prompt with all 100 users' data"""
    
    system_prompt = """You are an assistant skilled at summarizing, capable of deducing high-level consumer keywords based on a user's viewing behaviors."""
    
    return f"""{system_prompt}

Take a deep breath and work according to the instructions step by step. Now you will conduct a series of analyses on the Amazon Movies and TV dataset. This dataset contains data from Amazon Prime Video, where each user's viewing transactions and the watched movies/TV shows are recorded. From this dataset, I will provide you the viewing information from about 100 (1 percent) users. per-user's viewing data has been grouped by their ID and transferred to a natural language description for your better understanding of their viewing behaviors.

Your task is to generate representative and accurate 20 user personas according to these users' viewing patterns. Please notice that we give you 2 important targets you should consider and optimize:

• High Coverage: We hope that your generated persona set can cover as many users as possible. We define the 'coverage' as the total number of the users which can be labeled with at least one of your generated persona set.

• High Accuracy: We hope that each of your generated persona has a precise definition. An ambiguous or sweeping persona definition should be avoided.

Repeat your task one more time, the goal is to generate a proper set of 20 representative and accurate user personas existing in the data subset and explain them quantitatively.

For each persona, you should write a corresponding definition, an output example:

1. Drama Series Enthusiast
   - Enjoys character-driven narratives with complex storylines and emotional depth,
     such as psychological thrillers, family dramas, crime procedurals, and award-winning series.

2. Action Movie Fan
   - Prefers high-energy entertainment with intense action sequences, superhero films,
     and blockbuster movies featuring spectacular visual effects and fast-paced plots.

... (20 personas in total)

Now considering the user viewing data given below:

{all_users_data}

Generate exactly 20 user personas, numbered 1-20. Each persona should:
- Have a clear, descriptive title
- Include a precise definition (2-3 sentences)
- Focus on specific viewing preferences (genres, themes, content types, etc.)
- Be representative of actual viewing patterns in the data
- Avoid ambiguous or overly broad definitions
- Cover different aspects of movie and TV consumption behaviors

Format your response as:
1. [Persona Title]
   - [Precise definition describing viewing preferences and behaviors]

2. [Persona Title]
   - [Precise definition describing viewing preferences and behaviors]

...
20. [Persona Title]
   - [Precise definition describing viewing preferences and behaviors]"""


def load_user_sequences(data_files):
    """Load complete user sequences from multiple files"""
    user_sequences = {}
    
    for split in ["train", "val"]:
        file_path = data_files.get(split)
        if file_path and os.path.exists(file_path):
            print(f"Loading {split} data from: {file_path}")
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    interaction = json.loads(line.strip())
                    user_id = interaction["user"]
                    if user_id not in user_sequences:
                        user_sequences[user_id] = []
                    user_sequences[user_id].append(interaction)
    
    # Sort each user's interactions by timestamp
    for user_id in user_sequences:
        user_sequences[user_id].sort(key=lambda x: x.get("unixReviewTime", 0))
    
    return user_sequences


def save_prompt(prompt, output_file):
    """Save prompt to file"""
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({"prompt": prompt}, f, indent=4, ensure_ascii=False)


def main(
    train_file="datasets/Amazon/MoviesAndTV/train.jsonl",
    val_file="datasets/Amazon/MoviesAndTV/validation.jsonl",
    k_best_file="user_profiles/amazon_k_best_features.json",
    output_dir="user_profiles/persona_prompts",
    batch_size=100,
    max_history=20,
):
    """
    Generate prompts for all users, saving every 100 users to a separate file
    
    Args:
        batch_size: Number of users per prompt file (default: 100)
    """
    
    print("=" * 60)
    print(f"Generating Prompts for All Users (batch size: {batch_size})")
    print("=" * 60)
    
    # Create output directory if not exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Load complete user sequences from train and val files
    data_files = {
        "train": train_file,
        "val": val_file
    }
    print(f"\nLoading complete user sequences...")
    user_sequences = load_user_sequences(data_files)
    print(f"Loaded sequences for {len(user_sequences)} users")
    
    # Load k_best_features for reviews
    print(f"\nLoading k_best features from: {k_best_file}")
    k_best_data = {}
    if os.path.exists(k_best_file):
        with open(k_best_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            for user in data:
                k_best_data[user["user_id"]] = user["k_best_data"]
        print(f"Loaded k_best data for {len(k_best_data)} users")
    else:
        print(f"Warning: {k_best_file} not found, using only interaction history")
    
    # Get all user IDs
    all_user_ids = list(user_sequences.keys())
    total_users = len(all_user_ids)
    num_batches = (total_users + batch_size - 1) // batch_size  # Ceiling division
    
    print(f"\nTotal users: {total_users}")
    print(f"Batch size: {batch_size}")
    print(f"Number of batches: {num_batches}")
    
    # Process users in batches
    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, total_users)
        batch_user_ids = all_user_ids[start_idx:end_idx]
        
        print(f"\n{'='*60}")
        print(f"Processing Batch {batch_idx + 1}/{num_batches}")
        print(f"Users {start_idx + 1} to {end_idx} ({len(batch_user_ids)} users)")
        print(f"{'='*60}")
        
        # Build all users data string for this batch
        all_users_data = []
        
        for idx, user_id in enumerate(tqdm(batch_user_ids, desc=f"Batch {batch_idx + 1}"), 1):
            user_data_parts = [f"User {idx} (ID: {user_id}):"]
            
            # Get reviews from k_best_features
            if user_id in k_best_data:
                reviews = []
                for feature in k_best_data[user_id][:5]:
                    max_len = 5 if len(feature["reviews"]) > 5 else len(feature["reviews"])
                    for review in feature["reviews"][:max_len]:
                        reviews.append(f"  - {review}")
                if reviews:
                    user_data_parts.append("Reviews:")
                    user_data_parts.extend(reviews)
            
            # Get complete interaction history from user sequences
            user_interactions = user_sequences.get(user_id, [])
            if user_interactions:
                interaction_history = []
                for item in user_interactions[-max_history:]:
                    title = item.get('title', f"Unknown Title (ASIN: {item.get('item', 'N/A')})")
                    rating = item.get('label', 'N/A')
                    interaction_history.append(f"  - {title} - {rating}/5")
                if interaction_history:
                    user_data_parts.append("Interaction History (sorted chronologically):")
                    user_data_parts.extend(interaction_history)
            
            all_users_data.append("\n".join(user_data_parts))
        
        # Combine all users data for this batch
        all_users_data_str = "\n\n".join(all_users_data)
        
        # Create prompt for this batch
        prompt = create_persona_generation_prompt(all_users_data_str)
        
        # Save prompt to file
        output_file = os.path.join(output_dir, f"persona_prompt_batch_{batch_idx + 1:03d}.json")
        save_prompt(prompt, output_file)
        
        print(f"✅ Batch {batch_idx + 1} saved: {len(batch_user_ids)} users, {len(prompt)} chars")
        print(f"   Output: {output_file}")
    
    print("\n" + "=" * 60)
    print(f"✅ All Completed!")
    print(f"Total users processed: {total_users}")
    print(f"Total batches created: {num_batches}")
    print(f"Output directory: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    import fire
    fire.Fire(main)

