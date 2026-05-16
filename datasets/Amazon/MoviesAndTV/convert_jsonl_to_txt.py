#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
import os

def convert_test_jsonl(input_file = "test_with_labels_len70.jsonl", output_file = "test.txt"):
    user_item_ratings = []
    line_count = 0
    
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data = json.loads(line)
                user_id = data.get('user_id', '')
                target_rating = data.get('targetRating', '')
                true_selection = data.get('trueSelection', '')
                    
                if true_selection and target_rating:
                    items = [item.strip() for item in true_selection.split(',')]
                    for item in items:
                        if item:
                            user_item_ratings.append((user_id, item, str(target_rating)))
                    
                     
    with open(output_file, 'w', encoding='utf-8') as f:
        for user_id, item_id, rating in user_item_ratings:
            f.write(f"{user_id}\t{item_id}\t{rating}\n")

def convert_train_jsonl():
    input_file = "train_with_labels_len70.jsonl"
    output_file = "train.txt"
    user_item_ratings = []
    
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
                    
            data = json.loads(line)
            user_id = data.get('user_id', '')
            history_list = data.get('historyList', [])
            rating_list = data.get('ratingList', [])
                    
            if history_list and rating_list and len(history_list) == len(rating_list):
                for item, rating in zip(history_list, rating_list):
                    if item:
                        user_item_ratings.append((user_id, item, str(rating)))
                        
    with open(output_file, 'w', encoding='utf-8') as f:
        for user_id, item_id, rating in user_item_ratings:
            f.write(f"{user_id}\t{item_id}\t{rating}\n")

if __name__ == "__main__":
    convert_test_jsonl()
    convert_test_jsonl(input_file = "val_with_labels_len70.jsonl", output_file = "validation.txt")
    convert_train_jsonl()

