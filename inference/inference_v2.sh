CUDA_VISIBLE_DEVICES=7 torchrun --nproc_per_node 1 --master_port=1642 \
        inference_v2.py \
	--batch_size 16 \
        --base_model  /apdcephfs/share_303747097/huggingface_model/Mistral-7B-Instruct-v0.2 \
        --resume_from_checkpoint /apdcephfs/share_303747097/chrisxxchen/my_project/userprofile-bench/rec_withprofile_v3/checkpoint-450 \
	>  eval_mistral_withprofile.log
