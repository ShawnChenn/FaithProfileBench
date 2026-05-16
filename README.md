<<<<<<< HEAD
# FaithProfile-Bench
The first user profile faithfulness benchmark
=======
# User Profile Recommendation

## Datasets
First, data preprocessing
cd ./data_preprocess

For Movies And TV, use the following datasets:
```
datasets/Amazon/MoviesAndTV/train--.jsonl
datasets/Amazon/MoviesAndTV/validation.jsonl
datasets/Amazon/MoviesAndTV/test.jsonl
```

## User Profiles
All user profiles can be found in the `user_profiles` directory. The number indicates how many features were used to generate that profile. Profiles without a number were generated using 5 features. In addition, we provide both Llama2-7B and Mistral-7B profiles.
The main profiles used for testing is
```
amazon_profiles.json
amazon_profiles_mistral.json
trip_advisor_profiles.json
trip_advisor_profiles_mistral.json
```


## Generating User Profiles
python generate_profile_amazon_api.py


## Recommendation Baselines
```
cd datasets/Yelp2019
python convert_jsonl_to_txt.py 
python rating_classification_mf.py

```

## Rating Training
sh sft.sh

## Rec Training
#### sasrec train
python main.py --device 0 --data_path /apdcephfs/share_303747097/chrisxxchen/my_project/userprofile-bench/datasets/TripAdvisor/train_with_labels_len70.jsonl --batch_size 20 --maxlen 10

#### llm-srec train
python main.py --device 1 --train --data_path /apdcephfs/share_303747097/chrisxxchen/my_project/userprofile-bench/datasets/TripAdvisor/train_with_labels_len70.jsonl --save_dir model_train --batch_size 20 --maxlen 60

python main.py --device 4 --train --data_path /apdcephfs/share_303747097/chrisxxchen/my_project/userprofile-bench/datasets/TripAdvisor/train_with_labels_len70.jsonl --save_dir model_train --batch_size 20 --maxlen 10

## Profile Generation

/root/miniconda3/envs/gptoss/bin/vllm serve /apdcephfs/share_303747097/huggingface_model/Kimi-K2-Thinking/   --served-model-name kimi-k2-thinking   --trust-remote-code   --tensor-parallel-size 8   --enable-auto-tool-choice   --max-num-batched-tokens 32768   --tool-call-parser kimi_k2   --reasoning-parser kimi_k2



To generate scrutable profiles use

python main.py --device 2 --inference --data_path /apdcephfs/share_303747097/chrisxxchen/my_project/userprofile-bench/datasets/Yelp2019/train_with_labels_len70.jsonl  --batch_size 1  --save_dir counterfactual_test_modelbest --num_epoch 16 --profile_json_path ../causal_faithful/Yelp_profiles_original_and_cfdish.json --profile_user_id PGkMTm3hiermfR6TE498bw --profile_variant original --ranking_topk 100 --ranking_output "./ranking_output_ORI.jsonl"


python main.py --device 3 --inference --data_path /apdcephfs/share_303747097/chrisxxchen/my_project/userprofile-bench/datasets/Yelp2019/train_with_labels_len70.jsonl  --batch_size 1  --save_dir counterfactual_test_modelbest --num_epoch 16 --profile_json_path ../causal_faithful/Yelp_profiles_original_and_cfdish.json --profile_user_id PGkMTm3hiermfR6TE498bw --profile_variant counterfactual --ranking_topk 100 --ranking_output "./ranking_output_COUNTERFACTUAL.jsonl"


python jaccard_calc.py ranking_output_ORI.jsonl ranking_output_COUNTERFACTUAL.jsonl


```
python generate_counterfactual_profiles.py
```

The few shot prompts used are contained in the file above.

## Evaluation

```
python evaluate.py
```

can by use to evaluate the recommender performance of the test set or sampling files. Please be sure to use the correct user profiles and pretrained model during evaluation.


To cite our work, please cite:

```

```
>>>>>>> 4d0a806 (Initial_commit_FaithProfile-Bench)
