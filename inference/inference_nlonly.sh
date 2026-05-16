torchrun --nproc_per_node 1 --master_port=24642 \
        inference_nlonly.py \
        --prompt_path prompt_template_nlonly.txt \
	--batch_size 16 \
        --base_model  /apdcephfs/share_303747097/huggingface_model/Mistral-7B-Instruct-v0.2 \
        --resume_from_checkpoint /apdcephfs/share_303747097/chrisxxchen/my_project/userprofile-bench/rec_nl_only/checkpoint-1170 \
	>  eval_nlonly.log
