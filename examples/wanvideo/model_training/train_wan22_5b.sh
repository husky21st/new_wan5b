#!/bin/bash

# 日時取得
TIMESTAMP=$(date +%m%d%H%M)
OUTPUT_PATH="./models/train/Wan2.2-TI2V-5B_full_${TIMESTAMP}"
WANDB_RUN_NAME="22newWan_full_${TIMESTAMP}"

accelerate launch --config_file examples/wanvideo/model_training/accelerate_config_5B.yaml examples/wanvideo/model_training/train.py \
  --dataset_base_paths "/home/user/data/phyworld/new10003/train_046, /home/user/data/phyworld/new10003/train_056, /home/user/data/phyworld/new10003/train_062" \
  --data_file_keys "file_name" \
  --prompt_path "examples/wanvideo/model_training/prompt.txt" \
  --negative_prompt_path "examples/wanvideo/model_training/nega_prompt.txt" \
  --height 512 \
  --width 512 \
  --num_frames 49 \
  --dataset_repeat 100 \
  --model_id_with_origin_paths "Wan-AI/Wan2.2-TI2V-5B:diffusion_pytorch_model*.safetensors,Wan-AI/Wan2.2-TI2V-5B:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.2-TI2V-5B:Wan2.2_VAE.pth" \
  --learning_rate 5e-6 \
  --num_epochs 5 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "$OUTPUT_PATH" \
  --trainable_models "dit" \
  --extra_inputs "input_image" \
  --save_steps 1000 \
  --validation_steps 1000 \
  --primary_validation_dataset_paths "/home/user/data/phyworld/new10003/test_046, /home/user/data/phyworld/new10003/test_056, /home/user/data/phyworld/new10003/test_062" \
  --secondary_validation_dataset_paths "/home/user/data/phyworld/new10003/test_020" \
  --warmup_steps 2000 \
  --early_stopping_patience 100 \
  --use_wandb \
  --wandb_project "wan2.2-finetune" \
  --wandb_run_name "$WANDB_RUN_NAME" \
  --dataset_num_workers 16 \
  --resume_checkpoint "/home/user/Documents/old_wan5b/models/train/Wan2.2-TI2V-5B_full_10231025/step-99000.safetensors" \
  --validation_repeat 10 \
  --gradient_accumulation_steps 16 \
  --num_variations 10 \
  --base_seed 42
  # 旧設定: --secondary_validation_dataset_paths "/home/user/data/phyworld/new10003/test_062,..."