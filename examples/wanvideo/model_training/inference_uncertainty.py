import torch
import os
import argparse
from PIL import Image
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
from diffsynth.utils.data import save_video
from diffsynth.core.loader.file import load_state_dict

def parse_args():
    parser = argparse.ArgumentParser(description="Wan2.2 Inference for Uncertainty Measurement")
    
    # Model configuration
    parser.add_argument("--model_id", type=str, default="Wan-AI/Wan2.2-TI2V-5B", help="Base model ID (used if --model_id_with_origin_paths not set)")
    parser.add_argument("--model_id_with_origin_paths", type=str, default=None, 
                        help="Model ID with origin file patterns (same format as train.py). Example: 'Wan-AI/Wan2.2-TI2V-5B:diffusion_pytorch_model*.safetensors,Wan-AI/Wan2.2-TI2V-5B:Wan2.2_VAE.pth'")
    parser.add_argument("--checkpoint_path", type=str, required=True, help="Path to the trained DiT checkpoint (safetensors)")
    
    # Data configuration
    parser.add_argument("--dataset_path", type=str, required=True, help="Path to the directory containing test images")
    parser.add_argument("--output_path", type=str, required=True, help="Directory to save generated videos")
    parser.add_argument("--prompt_cache_dir", type=str, default="examples/wanvideo/model_training", help="Directory containing pos_emb.pt and neg_emb.pt")
    
    # Generation configuration
    parser.add_argument("--num_variations", type=int, default=5, help="Number of variations (seeds) per image")
    parser.add_argument("--base_seed", type=int, default=42, help="Base seed for generation")
    parser.add_argument("--width", type=int, default=832, help="Video width")
    parser.add_argument("--height", type=int, default=480, help="Video height")
    parser.add_argument("--num_frames", type=int, default=49, help="Number of frames")
    parser.add_argument("--num_inference_steps", type=int, default=50, help="Number of inference steps")
    parser.add_argument("--cfg_scale", type=float, default=5.0, help="CFG scale")
    
    return parser.parse_args()

def parse_model_configs(model_id_with_origin_paths, model_id):
    """
    Parse model configs from --model_id_with_origin_paths (same format as train.py).
    If not provided, use simple model_id.
    """
    model_configs = []
    
    if model_id_with_origin_paths:
        # Format: "model_id:pattern,model_id:pattern,..."
        for item in model_id_with_origin_paths.split(","):
            parts = item.strip().split(":")
            if len(parts) == 2:
                mid, pattern = parts
                # Skip T5 text encoder (we use cached embeddings)
                if "t5" in pattern.lower() or "text_encoder" in pattern.lower():
                    print(f"Skipping text encoder: {pattern}")
                    continue
                model_configs.append(ModelConfig(model_id=mid, origin_file_pattern=pattern))
            else:
                model_configs.append(ModelConfig(model_id=item.strip()))
    else:
        model_configs.append(ModelConfig(model_id=model_id))
    
    return model_configs

def load_cached_embeddings(cache_dir, device, dtype):
    """Load cached prompt embeddings from pos_emb.pt and neg_emb.pt."""
    pos_cache_path = os.path.join(cache_dir, "pos_emb.pt")
    neg_cache_path = os.path.join(cache_dir, "neg_emb.pt")
    
    if not os.path.exists(pos_cache_path):
        raise FileNotFoundError(f"Positive embedding cache not found: {pos_cache_path}")
    if not os.path.exists(neg_cache_path):
        raise FileNotFoundError(f"Negative embedding cache not found: {neg_cache_path}")
    
    print(f"Loading cached embeddings from {cache_dir}...")
    try:
        pos_emb = torch.load(pos_cache_path, map_location="cpu", weights_only=True)
        neg_emb = torch.load(neg_cache_path, map_location="cpu", weights_only=True)
    except Exception:
        pos_emb = torch.load(pos_cache_path, map_location="cpu", weights_only=False)
        neg_emb = torch.load(neg_cache_path, map_location="cpu", weights_only=False)
    
    # Move to device and dtype
    pos_emb = pos_emb.to(device, dtype=dtype)
    neg_emb = neg_emb.to(device, dtype=dtype)
    
    return pos_emb, neg_emb

def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16
    os.makedirs(args.output_path, exist_ok=True)
    
    print(f"Loading Base Models (without Text Encoder)...")
    # Parse model configs (skip T5 since we use cached embeddings)
    model_configs = parse_model_configs(args.model_id_with_origin_paths, args.model_id)
    
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=dtype,
        device=device,
        model_configs=model_configs,
        tokenizer_config=None,  # No tokenizer needed
    )
    
    # Load Trained Checkpoint
    if args.checkpoint_path:
        print(f"Loading trained checkpoint from {args.checkpoint_path}...")
        state_dict = load_state_dict(args.checkpoint_path, torch_dtype=dtype, device=device)
        # Handle potential key discrepancies if saved with/without prefix
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
            
        load_result = pipe.dit.load_state_dict(state_dict, strict=False)
        print(f"Checkpoint loaded. Result: {load_result}")
    
    # Load Cached Prompt Embeddings (same as train.py validation)
    pos_emb, neg_emb = load_cached_embeddings(args.prompt_cache_dir, device, dtype)
    print(f"Loaded prompt embeddings: pos_emb={pos_emb.shape}, neg_emb={neg_emb.shape}")
    
    # Process Images
    exts = ('.png', '.jpg', '.jpeg', '.webp')
    image_files = sorted([f for f in os.listdir(args.dataset_path) if f.lower().endswith(exts)])
    
    if not image_files:
        print(f"No images found in {args.dataset_path}")
        return

    print(f"Found {len(image_files)} images. Generating {args.num_variations} variations per image.")
    
    for img_file in image_files:
        img_path = os.path.join(args.dataset_path, img_file)
        img_basename = os.path.splitext(img_file)[0]
        
        try:
            print(f"\nProcessing {img_file}...")
            img = Image.open(img_path).convert("RGB")
            img = img.resize((args.width, args.height))
            
            for i in range(args.num_variations):
                seed = args.base_seed + i
                print(f"  Variation {i+1}/{args.num_variations} (Seed: {seed})")
                
                with torch.no_grad():
                    video = pipe(
                        prompt=None,
                        negative_prompt=None,
                        prompt_embedding=pos_emb,
                        negative_prompt_embedding=neg_emb,
                        input_image=img,
                        num_frames=args.num_frames,
                        height=args.height,
                        width=args.width,
                        seed=seed,
                        cfg_scale=args.cfg_scale,
                        num_inference_steps=args.num_inference_steps,
                    )
                
                save_name = f"{img_basename}_seed{seed}.mp4"
                save_path = os.path.join(args.output_path, save_name)
                save_video(video, save_path, fps=5, quality=5)
                print(f"  Saved to {save_path}")
                
        except Exception as e:
            print(f"Error processing {img_file}: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()
