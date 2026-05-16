CUDA_VISIBLE_DEVICES=6 torchrun --nproc_per_node 1 --master_port=1642 \
        inference.py \
        --prompt_path prompt_template.txt \
	--batch_size 16 \
        --base_model  /apdcephfs/share_303747097/huggingface_model/Mistral-7B-Instruct-v0.2 \
        --resume_from_checkpoint /apdcephfs/share_303747097/chrisxxchen/my_project/userprofile-bench/rec_gpt4.1hist/checkpoint-585 \
	>  eval_mistral_qwen3withreviewprofile.log
