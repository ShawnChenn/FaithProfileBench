CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node 1 --master_port=862 \
        inference_hist_v3.py \
	--batch_size 16 \
        --base_model  /apdcephfs/share_303747097/huggingface_model/Mistral-7B-Instruct-v0.2 \
        --resume_from_checkpoint /apdcephfs/share_303747097/chrisxxchen/my_project/userprofile-bench/rec_rate_histonly_len70_v3/checkpoint-210 \
	>  eval_hist_len70_v3.log
