"""
Prepare Amazon MoviesAndTV data for EasyRec CF models
Converts jsonl format to pickle matrices (trn_mat.pkl, val_mat.pkl, tst_mat.pkl)
"""

import json
import pickle
import numpy as np
from scipy.sparse import coo_matrix
from collections import defaultdict
import os

def load_jsonl_data(file_path):
    """Load data from jsonl file"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data

def create_user_item_mapping(train_data, val_data, test_data):
    """Create user and item ID mappings"""
    all_users = set()
    all_items = set()
    
    # Collect all users and items
    for data in [train_data, val_data, test_data]:
        for sample in data:
            all_users.add(sample['user_id'])
            # Add all history items
            for item in sample.get('historyList', []):
                all_items.add(item)
            # Add target item
            all_items.add(sample.get('trueSelection', ''))
    
    # Create mappings
    user_to_id = {user: idx for idx, user in enumerate(sorted(all_users))}
    item_to_id = {item: idx for idx, item in enumerate(sorted(all_items))}
    
    return user_to_id, item_to_id

def build_interaction_matrix(data, user_to_id, item_to_id, use_history=True, use_target=False, min_rating=3):
    """
    Build sparse interaction matrix from data
    
    Args:
        data: list of samples
        user_to_id: user ID mapping
        item_to_id: item ID mapping
        use_history: whether to include history interactions
        use_target: whether to include target item (for val/test)
        min_rating: minimum rating threshold (filter ratings < min_rating)
    """
    rows = []
    cols = []
    values = []
    
    for sample in data:
        user_id = user_to_id[sample['user_id']]
        
        # Add history interactions
        if use_history:
            history_items = sample.get('historyList', [])
            history_ratings = sample.get('ratingList', [])
            
            for i, item in enumerate(history_items):
                if item in item_to_id:
                    item_id = item_to_id[item]
                    # Use rating if available, otherwise use 1
                    rating = history_ratings[i] if i < len(history_ratings) else 1
                    # Filter by minimum rating
                    if rating >= min_rating:
                        rows.append(user_id)
                        cols.append(item_id)
                        values.append(1.0)  # LightGCN uses binary interactions
        
        # Add target item (for validation/test)
        if use_target:
            target_item = sample.get('trueSelection', '')
            if target_item in item_to_id:
                target_id = item_to_id[target_item]
                # Use label as rating if available
                label = sample.get('label', 'neutral')
                if label == 'like':
                    rating = 5
                elif label == 'neutral':
                    rating = 3
                elif label == 'dislike':
                    rating = 1
                else:
                    rating = 3
                # Filter by minimum rating
                if rating >= min_rating:
                    rows.append(user_id)
                    cols.append(target_id)
                    values.append(1.0)  # LightGCN uses binary interactions
    
    n_users = len(user_to_id)
    n_items = len(item_to_id)
    
    # Create sparse matrix
    mat = coo_matrix((values, (rows, cols)), shape=(n_users, n_items))
    
    return mat

def main(
    data_dir="datasets/Amazon/MoviesAndTV",
    output_dir="EasyRec/data/amazon",
    train_file="train_with_labels_len70.jsonl",
    val_file="val_with_labels_len70.jsonl",
    test_file="test_with_labels_len70.jsonl",
    min_rating=3
):
    """
    Main function to prepare data
    
    Args:
        data_dir: directory containing the jsonl files
        output_dir: directory to save the pickle files
        train_file: training data file name
        val_file: validation data file name
        test_file: test data file name
        min_rating: minimum rating threshold (filter ratings < min_rating)
    """
    
    print("Loading data...")
    train_data = load_jsonl_data(f"{data_dir}/{train_file}")
    val_data = load_jsonl_data(f"{data_dir}/{val_file}")
    test_data = load_jsonl_data(f"{data_dir}/{test_file}")
    
    print(f"Train samples: {len(train_data)}")
    print(f"Val samples: {len(val_data)}")
    print(f"Test samples: {len(test_data)}")
    
    print("\nCreating user and item mappings...")
    user_to_id, item_to_id = create_user_item_mapping(train_data, val_data, test_data)
    
    print(f"Number of users: {len(user_to_id)}")
    print(f"Number of items: {len(item_to_id)}")
    
    print("\nBuilding training matrix (from history only)...")
    trn_mat = build_interaction_matrix(train_data, user_to_id, item_to_id, 
                                       use_history=True, use_target=False)
    print(f"Training matrix shape: {trn_mat.shape}")
    print(f"Training interactions: {trn_mat.nnz}")
    
    print("\nBuilding validation matrix (target items only)...")
    val_mat = build_interaction_matrix(val_data, user_to_id, item_to_id, 
                                       use_history=False, use_target=True)
    print(f"Validation matrix shape: {val_mat.shape}")
    print(f"Validation interactions: {val_mat.nnz}")
    
    print("\nBuilding test matrix (target items only)...")
    tst_mat = build_interaction_matrix(test_data, user_to_id, item_to_id, 
                                       use_history=False, use_target=True)
    print(f"Test matrix shape: {tst_mat.shape}")
    print(f"Test interactions: {tst_mat.nnz}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\nSaving matrices to {output_dir}...")
    with open(f"{output_dir}/trn_mat.pkl", 'wb') as f:
        pickle.dump(trn_mat, f)
    print(f"Saved: {output_dir}/trn_mat.pkl")
    
    with open(f"{output_dir}/val_mat.pkl", 'wb') as f:
        pickle.dump(val_mat, f)
    print(f"Saved: {output_dir}/val_mat.pkl")
    
    with open(f"{output_dir}/tst_mat.pkl", 'wb') as f:
        pickle.dump(tst_mat, f)
    print(f"Saved: {output_dir}/tst_mat.pkl")
    
    # Save mappings for reference
    mappings = {
        'user_to_id': user_to_id,
        'item_to_id': item_to_id,
        'n_users': len(user_to_id),
        'n_items': len(item_to_id)
    }
    with open(f"{output_dir}/mappings.pkl", 'wb') as f:
        pickle.dump(mappings, f)
    print(f"Saved: {output_dir}/mappings.pkl")
    
    print("\n✅ Data preparation completed!")
    print(f"\nTo use this data, update the data_handler_general_cf.py:")
    print(f"  - Change predir to '../data/amazon/'")
    print(f"  - Or add 'amazon' case in the __init__ method")

if __name__ == "__main__":
    import fire
    fire.Fire(main)

