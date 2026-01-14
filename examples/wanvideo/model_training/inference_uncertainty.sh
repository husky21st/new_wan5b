#!/bin/bash

# =============================================================================
# Uncertainty Inference Script for Wan2.2 IT2V 5B
# =============================================================================
# This script runs inference_uncertainty.py to generate multiple video
# variations from test images using different seeds.
# =============================================================================

# --- Configuration ---
# Checkpoint to evaluate (REQUIRED: modify this path)
CHECKPOINT_PATH="/home/user/Documents/DiffSynth-Studio/models/train/Wan2.2-TI2V-5B_full_01020218/step-11000.safetensors"

# Extract training timestamp from checkpoint directory name (e.g., "12300310" from "Wan2.2-TI2V-5B_full_12300310")
TRAIN_DIR=$(dirname "$CHECKPOINT_PATH")
TRAIN_TIMESTAMP=$(basename "$TRAIN_DIR" | grep -oP '\d{8}$')
# Extract step from checkpoint filename (e.g., "step-19000" from "step-19000.safetensors")
STEP_NAME=$(basename "$CHECKPOINT_PATH" .safetensors)

OUTPUT_PATH="./models/inference/uncertainty_${TRAIN_TIMESTAMP}_${STEP_NAME}"

# Test dataset directory containing images
DATASET_PATH="/home/user/data/phyworld/new10003/test_062/images"

# Prompt cache directory (contains pos_emb.pt and neg_emb.pt)
PROMPT_CACHE_DIR="examples/wanvideo/model_training"

# Model paths (local, same format as train.py to avoid re-downloading)
# Note: T5 is skipped automatically because we use cached embeddings
MODEL_ID_WITH_ORIGIN_PATHS="Wan-AI/Wan2.2-TI2V-5B:diffusion_pytorch_model*.safetensors,Wan-AI/Wan2.2-TI2V-5B:Wan2.2_VAE.pth"

# Generation settings
NUM_VARIATIONS=10
BASE_SEED=42
WIDTH=512
HEIGHT=512
NUM_FRAMES=49
NUM_INFERENCE_STEPS=50
CFG_SCALE=5.0

# --- Run Inference ---
python3 examples/wanvideo/model_training/inference_uncertainty.py \
  --model_id_with_origin_paths "$MODEL_ID_WITH_ORIGIN_PATHS" \
  --checkpoint_path "$CHECKPOINT_PATH" \
  --dataset_path "$DATASET_PATH" \
  --output_path "$OUTPUT_PATH" \
  --prompt_cache_dir "$PROMPT_CACHE_DIR" \
  --num_variations $NUM_VARIATIONS \
  --base_seed $BASE_SEED \
  --width $WIDTH \
  --height $HEIGHT \
  --num_frames $NUM_FRAMES \
  --num_inference_steps $NUM_INFERENCE_STEPS \
  --cfg_scale $CFG_SCALE

