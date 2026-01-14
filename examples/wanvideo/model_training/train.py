import torch, os, argparse, accelerate, warnings
import json
import gc
from tqdm import tqdm
from PIL import Image # 追加
from torch.utils.data import ConcatDataset
from diffsynth.core import UnifiedDataset
from diffsynth.core.data.operators import LoadVideo, LoadAudio, ImageCropAndResize, ToAbsolutePath
from diffsynth.utils.data import save_video # 追加
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
from diffsynth.diffusion import *
# launch_training_task はここで再定義するためインポートから除外するか、上書きします
from diffsynth.diffusion.runner import launch_data_process_task

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# --- Early Stopping Handler ---
class EarlyStoppingHandler:
    def __init__(self, patience=2):
        self.patience = patience
        self.best_val_loss = float('inf')
        self.counter = 0
    
    def should_stop(self, val_loss):
        if val_loss is None:
            return False
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience
    
    def reset(self):
        self.best_val_loss = float('inf')
        self.counter = 0

# --- Validation Function ---
def run_validation(accelerator, model, args, step):
    """
    学習中のモデルを使って検証を行う関数。
    1. 全検証データに対してval_lossを計算
    2. 各ディレクトリから1枚ずつ動画生成
    Returns: val_loss (float or None)
    """
    if not accelerator.is_main_process:
        return None

    accelerator.print(f"\n[Validation] Running validation at step {step}...")
    torch.cuda.empty_cache()

    unwrapped_model = accelerator.unwrap_model(model)
    pipe = unwrapped_model.pipe
    was_training = pipe.dit.training
    pipe.eval()

    # 検証ディレクトリのリストを取得
    has_primary = hasattr(args, 'primary_validation_dataset_paths') and args.primary_validation_dataset_paths
    has_secondary = hasattr(args, 'secondary_validation_dataset_paths') and args.secondary_validation_dataset_paths
    has_legacy = (hasattr(args, 'validation_dataset_paths') and args.validation_dataset_paths) or \
                 (hasattr(args, 'validation_dataset_path') and args.validation_dataset_path)

    if not (has_primary or has_secondary or has_legacy):
        accelerator.print("[Validation] No validation directories specified. Skipping.")
        if was_training: pipe.train()
        return None

    device = accelerator.device
    dtype = pipe.torch_dtype
    pos_emb = unwrapped_model.cached_pos_emb.to(device, dtype=dtype)
    neg_emb = unwrapped_model.cached_neg_emb.to(device, dtype=dtype)

    # --- Part 1: val_loss計算 (全データ) ---
    primary_loss_total = 0.0
    primary_samples = 0
    secondary_loss_total = 0.0
    secondary_samples = 0

    # パスのリストを作成
    primary_dirs = []
    if args.primary_validation_dataset_paths:
        primary_dirs = [d.strip() for d in args.primary_validation_dataset_paths.split(",") if d.strip()]
    
    # 互換性のため、もしprimaryがなく従来のvalidation_dataset_pathsがある場合はそちらをprimaryとして扱う
    if not primary_dirs:
         if hasattr(args, 'validation_dataset_paths') and args.validation_dataset_paths:
            accelerator.print("[Validation] Warning: --primary_validation_dataset_paths not found. Using --validation_dataset_paths as primary.")
            primary_dirs = [d.strip() for d in args.validation_dataset_paths.split(",") if d.strip()]
         elif hasattr(args, 'validation_dataset_path') and args.validation_dataset_path:
            primary_dirs = [args.validation_dataset_path]

    secondary_dirs = []
    if args.secondary_validation_dataset_paths:
        secondary_dirs = [d.strip() for d in args.secondary_validation_dataset_paths.split(",") if d.strip()]

    all_val_dirs = primary_dirs + secondary_dirs
    accelerator.print(f"[Validation] Computing val_loss across {len(primary_dirs)} primary and {len(secondary_dirs)} secondary directories...")
    
    # helper for processing a list of dirs
    def process_dirs(target_dirs, is_primary):
        local_total_loss = 0.0
        local_total_samples = 0
        
        for val_dir in target_dirs:
            video_dir = os.path.join(val_dir, "videos")
            metadata_path = os.path.join(video_dir, "metadata.jsonl")
            
            if not os.path.exists(metadata_path):
                accelerator.print(f"[Validation] Skipping {val_dir}: metadata.jsonl not found.")
                continue

            try:
                val_repeat = getattr(args, 'validation_repeat', 4)
                val_dataset = UnifiedDataset(
                    base_path=val_dir,
                    metadata_path=metadata_path,
                    repeat=val_repeat,
                    data_file_keys=args.data_file_keys.split(","),
                    main_data_operator=UnifiedDataset.default_video_operator(
                        base_path=video_dir,
                        max_pixels=args.max_pixels,
                        height=args.height,
                        width=args.width,
                        height_division_factor=16,
                        width_division_factor=16,
                        num_frames=args.num_frames,
                        time_division_factor=4,
                        time_division_remainder=1,
                    ),
                )
                val_dataloader = torch.utils.data.DataLoader(val_dataset, shuffle=False, drop_last=False, collate_fn=lambda x: x[0], num_workers=4)
                
                desc_label = "Primary" if is_primary else "Secondary"
                for data in tqdm(val_dataloader, desc=f"Validating {os.path.basename(val_dir)} ({desc_label})"):
                    with torch.no_grad():
                        loss = unwrapped_model(data)
                    local_total_loss += loss.item()
                    local_total_samples += 1
                    
            except Exception as e:
                accelerator.print(f"[Validation] Error processing {val_dir}: {e}")
                import traceback
                traceback.print_exc()
        
        return local_total_loss, local_total_samples

    # Process Primary
    p_loss, p_samples = process_dirs(primary_dirs, True)
    primary_loss_total += p_loss
    primary_samples += p_samples

    # Process Secondary
    s_loss, s_samples = process_dirs(secondary_dirs, False)
    secondary_loss_total += s_loss
    secondary_samples += s_samples
    
    # 後続の動画生成用にリストを統合（必要なら）
    # ここでは val_dirs を再定義して動画生成ループで使う
    val_dirs = all_val_dirs
    
    val_loss = primary_loss_total / primary_samples if primary_samples > 0 else None
    val_another_loss = secondary_loss_total / secondary_samples if secondary_samples > 0 else None
    
    logs = {}
    if val_loss is not None:
        accelerator.print(f"[Validation] val_loss (test_000) = {val_loss:.6f} (samples: {primary_samples})")
        logs["val_loss"] = val_loss
    
    if val_another_loss is not None:
        accelerator.print(f"[Validation] val_another_loss (others) = {val_another_loss:.6f} (samples: {secondary_samples})")
        logs["val_another_loss"] = val_another_loss

    if args.use_wandb and logs:
        accelerator.log(logs, step=step)
    
    # --- Part 2: 動画生成 (各ディレクトリから1枚ずつ) ---
    val_out_dir = os.path.join(args.output_path, "validation", f"step_{step}")
    os.makedirs(val_out_dir, exist_ok=True)
    
    accelerator.print(f"[Validation] Generating {len(val_dirs)} videos (1 per directory)...")
    
    for i, val_dir in enumerate(val_dirs):
        val_images_dir = os.path.join(val_dir, "images")
        if not os.path.exists(val_images_dir):
            continue
        
        exts = ('.png', '.jpg', '.jpeg', '.webp')
        image_files = sorted([f for f in os.listdir(val_images_dir) if f.lower().endswith(exts)])
        
        if len(image_files) == 0:
            continue
        
        # 各ディレクトリから最初の1枚を使用
        img_file = image_files[0]
        img_path = os.path.join(val_images_dir, img_file)
        
        try:
            img = Image.open(img_path).convert("RGB")
            img = img.resize((args.width, args.height))
            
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
                    seed=42,
                    cfg_scale=5.0,
                    num_inference_steps=50,
                )
            
            dir_name = os.path.basename(val_dir)
            save_name = f"{dir_name}_{os.path.splitext(img_file)[0]}.mp4"
            save_path = os.path.join(val_out_dir, save_name)
            save_video(video, save_path, fps=5, quality=5)
            
            if args.use_wandb:
                import wandb
                accelerator.log({
                    f"validation/{save_name}": wandb.Video(save_path, caption=f"{dir_name}/{img_file}", format="mp4")
                }, step=step)
                
        except Exception as e:
            accelerator.print(f"[Validation] Error generating video for {val_dir}/{img_file}: {e}")
            import traceback
            traceback.print_exc()
    
    accelerator.print(f"[Validation] Part 2 Finished. Saved to {val_out_dir}")

    # --- Part 3: 全データに対してnum_variations分の動画生成 ---
    num_variations = getattr(args, 'num_variations', 0)
    base_seed = getattr(args, 'base_seed', 42)
    
    if num_variations > 0:
        all_val_out_dir = os.path.join(args.output_path, "validation_full", f"step_{step}")
        os.makedirs(all_val_out_dir, exist_ok=True)
        
        total_images = 0
        for val_dir in all_val_dirs:
            val_images_dir = os.path.join(val_dir, "images")
            if os.path.exists(val_images_dir):
                exts = ('.png', '.jpg', '.jpeg', '.webp')
                total_images += len([f for f in os.listdir(val_images_dir) if f.lower().endswith(exts)])
        
        accelerator.print(f"[Validation] Part 3: Generating {total_images} images x {num_variations} variations = {total_images * num_variations} videos...")
        
        for val_dir in all_val_dirs:
            val_images_dir = os.path.join(val_dir, "images")
            if not os.path.exists(val_images_dir):
                continue
            
            dir_name = os.path.basename(val_dir)
            exts = ('.png', '.jpg', '.jpeg', '.webp')
            image_files = sorted([f for f in os.listdir(val_images_dir) if f.lower().endswith(exts)])
            
            for img_file in image_files:
                img_path = os.path.join(val_images_dir, img_file)
                img_basename = os.path.splitext(img_file)[0]
                
                try:
                    accelerator.print(f"[Validation] Processing {dir_name}/{img_file}...")
                    img = Image.open(img_path).convert("RGB")
                    img = img.resize((args.width, args.height))
                    
                    for i in range(num_variations):
                        seed = base_seed + i
                        accelerator.print(f"  Variation {i+1}/{num_variations} (Seed: {seed})")
                        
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
                                cfg_scale=5.0,
                                num_inference_steps=50,
                            )
                        
                        save_name = f"{dir_name}_{img_basename}_seed{seed}.mp4"
                        save_path = os.path.join(all_val_out_dir, save_name)
                        save_video(video, save_path, fps=5, quality=5)
                        
                except Exception as e:
                    accelerator.print(f"[Validation] Error generating video for {dir_name}/{img_file}: {e}")
                    import traceback
                    traceback.print_exc()
        
        accelerator.print(f"[Validation] Part 3 Finished. Saved to {all_val_out_dir}")
    
    accelerator.print(f"[Validation] All validation completed.")
    
    if was_training:
        pipe.train()
        pipe.scheduler.set_timesteps(1000, training=True)
    torch.cuda.empty_cache()
    
    return val_loss


# --- Logger Extension ---
class ValidationModelLogger(ModelLogger):
    def __init__(self, output_path, remove_prefix_in_ckpt=None, args=None, early_stopping_handler=None):
        super().__init__(output_path, remove_prefix_in_ckpt)
        self.args = args
        self.early_stopping_handler = early_stopping_handler
        self.should_stop = False

    def on_step_end(self, accelerator, model, save_steps=None):
        # 親クラスの保存処理（チェックポイント保存）
        super().on_step_end(accelerator, model, save_steps)

        # 検証処理のフック
        if self.args.validation_steps is not None and self.num_steps % self.args.validation_steps == 0:
            val_loss_primary = run_validation(accelerator, model, self.args, self.num_steps)
            
            # Early Stopping チェック (Primary Loss のみ使用)
            if self.early_stopping_handler is not None and val_loss_primary is not None:
                if self.early_stopping_handler.should_stop(val_loss_primary):
                    accelerator.print(f"\n[Early Stopping] val_loss (test_000) did not improve for {self.early_stopping_handler.patience} validations. Stopping training.")
                    self.should_stop = True
                else:
                    if self.early_stopping_handler.counter == 0:
                        accelerator.print(f"[Early Stopping] New best val_loss (test_000): {val_loss_primary:.6f}")
                    else:
                        accelerator.print(f"[Early Stopping] No improvement. Counter: {self.early_stopping_handler.counter}/{self.early_stopping_handler.patience}")


# --- Training Loop ---
def launch_training_task_with_wandb(
    accelerator: accelerate.Accelerator,
    dataset: torch.utils.data.Dataset,
    model: torch.nn.Module,
    model_logger: ModelLogger,
    learning_rate: float = 1e-5,
    weight_decay: float = 1e-2,
    num_workers: int = 1,
    save_steps: int = None,
    num_epochs: int = 1,
    args = None,
):
    if args is not None:
        learning_rate = args.learning_rate
        weight_decay = args.weight_decay
        num_workers = args.dataset_num_workers
        save_steps = args.save_steps
        num_epochs = args.num_epochs

    optimizer = torch.optim.AdamW(model.trainable_modules(), lr=learning_rate, weight_decay=weight_decay)
    
    # Linear Warmup Scheduler
    warmup_steps = getattr(args, 'warmup_steps', 500)
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps)
    constant_scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=999999)
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup_scheduler, constant_scheduler], milestones=[warmup_steps])
    
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=True, collate_fn=lambda x: x[0], num_workers=num_workers)

    model, optimizer, dataloader, scheduler = accelerator.prepare(model, optimizer, dataloader, scheduler)

    # WandBの初期化 (メインプロセスのみで実行されます)
    if args.use_wandb:
        accelerator.init_trackers(
            project_name=args.wandb_project,
            config=vars(args),
            init_kwargs={"wandb": {"name": args.wandb_run_name}} if args.wandb_run_name else {}
        )

    global_step = 0
    for epoch_id in range(num_epochs):
        for data in tqdm(dataloader, disable=not accelerator.is_local_main_process):
            with accelerator.accumulate(model):
                optimizer.zero_grad()
                # ConcatDataset の場合は load_from_cache 属性がないため、getattr で安全にアクセス
                load_from_cache = getattr(dataset, 'load_from_cache', False)
                if load_from_cache:
                    loss = model({}, inputs=data)
                else:
                    loss = model(data)

                accelerator.backward(loss)

                # Gradient Clipping (必要に応じて)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), 1.0)

                optimizer.step()
                scheduler.step()

                # --- WandB Logging ---
                # accumulate中でも sync_gradients が True のとき（実際の更新ステップ）のみログを取る
                if accelerator.sync_gradients:
                    global_step += 1
                    if args.use_wandb:
                        logs = {
                            "loss": loss.item(),
                            "lr": scheduler.get_last_lr()[0],
                            "epoch": epoch_id
                        }
                        accelerator.log(logs, step=global_step)
                # ---------------------

                model_logger.on_step_end(accelerator, model, save_steps)
                
                # Early Stopping check
                if model_logger.should_stop:
                    accelerator.print("[Training] Early stopping triggered. Breaking out of training loop.")
                    break
        
        # Check early stopping at epoch level too
        if model_logger.should_stop:
            break

        if save_steps is None:
            model_logger.on_epoch_end(accelerator, model, epoch_id)

    model_logger.on_training_end(accelerator, model, save_steps)

    if args.use_wandb:
        accelerator.end_training()


def cache_prompts(args, device):
    """
    プロンプトをエンコードしてキャッシュする関数。
    """
    p_path = getattr(args, "prompt_path", "examples/wanvideo/model_training/prompt.txt")
    cache_dir = os.path.dirname(p_path)
    if not cache_dir:
        cache_dir = "./"
    os.makedirs(cache_dir, exist_ok=True)

    pos_cache_path = os.path.join(cache_dir, "pos_emb.pt")
    neg_cache_path = os.path.join(cache_dir, "neg_emb.pt")

    # 1. キャッシュが存在する場合のロード処理（旧コードの堅牢なロードロジックを採用）
    if os.path.exists(pos_cache_path) and os.path.exists(neg_cache_path):
        if accelerate.Accelerator().is_main_process:
            print(f"Loading cached prompt embeddings from {pos_cache_path} and {neg_cache_path}")
        try:
            pos_emb = torch.load(pos_cache_path, map_location="cpu", weights_only=True)
            neg_emb = torch.load(neg_cache_path, map_location="cpu", weights_only=True)
        except Exception:
            pos_emb = torch.load(pos_cache_path, map_location="cpu", weights_only=False)
            neg_emb = torch.load(neg_cache_path, map_location="cpu", weights_only=False)
        return pos_emb, neg_emb

    if accelerate.Accelerator().is_main_process:
        print("Cache not found. Encoding prompts...")

    # 2. プロンプトテキストの読み込み
    # argsからパスを取得。デフォルト値は parser で設定されているはずだが、念のため getattr で取得
    p_path = getattr(args, "prompt_path", "examples/wanvideo/model_training/prompt.txt")
    n_path = getattr(args, "negative_prompt_path", "examples/wanvideo/model_training/nega_prompt.txt")

    if not os.path.exists(p_path):
        raise FileNotFoundError(f"Positive prompt file not found at: {p_path}")
    if not os.path.exists(n_path):
        raise FileNotFoundError(f"Negative prompt file not found at: {n_path}")

    with open(p_path, "r", encoding="utf-8") as f:
        pos_prompt = f.read().strip()
    with open(n_path, "r", encoding="utf-8") as f:
        neg_prompt = f.read().strip()

    # 3. エンコード用の軽量パイプライン構築
    # Text EncoderとTokenizerのみをロード
    tokenizer_config = ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/")
    text_encoder_config = ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth")

    # モデルロード（ここだけ一時的にVRAMまたはCPUを使用）
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=[text_encoder_config],
        tokenizer_config=tokenizer_config,
    )

    # 4. エンコード処理 (WanVideoUnit_PromptEmbedderのロジックを再現)
    # これにより学習時と推論時の整合性が保たれます
    def _encode(prompt):
        ids, mask = pipe.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids.to(device)
        mask = mask.to(device)

        # エンコード実行
        prompt_emb = pipe.text_encoder(ids, mask)

        # マスキング処理 (WanVideo特有の処理: パディング部分を0にする)
        seq_lens = mask.gt(0).sum(dim=1).long()
        for i, v in enumerate(seq_lens):
            prompt_emb[:, v:] = 0

        return prompt_emb

    with torch.no_grad():
        pos_emb = _encode(pos_prompt)
        neg_emb = _encode(neg_prompt)

    # 5. CPUへ退避して保存
    pos_emb = pos_emb.cpu()
    neg_emb = neg_emb.cpu()

    if accelerate.Accelerator().is_main_process:
        torch.save(pos_emb, pos_cache_path)
        torch.save(neg_emb, neg_cache_path)
        print(f"Saved prompt embeddings to {pos_cache_path} and {neg_cache_path}")

    # 6. メモリ解放
    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    return pos_emb, neg_emb


class WanTrainingModule(DiffusionTrainingModule):
    def __init__(
        self,
        model_paths=None, model_id_with_origin_paths=None,
        tokenizer_path=None,
        trainable_models=None,
        lora_base_model=None, lora_target_modules="", lora_rank=32, lora_checkpoint=None,
        preset_lora_path=None, preset_lora_model=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        fp8_models=None,
        offload_models=None,
        device="cpu",
        task="sft",
        max_timestep_boundary=1.0,
        min_timestep_boundary=0.0,
        # Added: cached embeddings
        cached_pos_emb=None,
        cached_neg_emb=None,
        # Added: resume checkpoint
        resume_checkpoint=None,
    ):
        super().__init__()
        # if not use_gradient_checkpointing:
        #     warnings.warn("Gradient checkpointing is detected as disabled. To prevent out-of-memory errors, the training framework will forcibly enable gradient checkpointing.")
        #     use_gradient_checkpointing = True
        
        # Load models
        model_configs = self.parse_model_configs(model_paths, model_id_with_origin_paths, fp8_models=fp8_models, offload_models=offload_models, device=device)

        # Optimization: Remove Text Encoder from configs if we have cached embeddings
        if cached_pos_emb is not None and cached_neg_emb is not None:
            print("Cached embeddings found. Skipping Text Encoder loading.")

            def is_text_encoder_config(c):
                # ファイル名パターンやパスに "t5" や "text_encoder" が含まれているかで判定
                pattern = str(c.origin_file_pattern or "")
                path = str(c.path or "")
                return "t5" in pattern or "text_encoder" in pattern or "t5" in path or "text_encoder" in path

            model_configs = [c for c in model_configs if not is_text_encoder_config(c)]
            tokenizer_config = None
        else:
            tokenizer_config = ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/") if tokenizer_path is None else ModelConfig(tokenizer_path)

        self.pipe = WanVideoPipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device, model_configs=model_configs, tokenizer_config=tokenizer_config)
        
        # Load checkpoint if provided
        if resume_checkpoint is not None:
            from diffsynth.core.loader.file import load_state_dict
            print(f"Loading checkpoint from {resume_checkpoint}...")
            ckpt_state_dict = load_state_dict(resume_checkpoint, torch_dtype=torch.bfloat16, device=device)
            self.pipe.dit.load_state_dict(ckpt_state_dict, strict=False)
            print(f"Checkpoint loaded successfully.")
        
        self.pipe = self.split_pipeline_units(task, self.pipe, trainable_models, lora_base_model)

        # Training mode
        self.switch_pipe_to_training_mode(
            self.pipe, trainable_models,
            lora_base_model, lora_target_modules, lora_rank, lora_checkpoint,
            preset_lora_path, preset_lora_model,
            task=task,
        )
        
        # Store other configs
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        self.fp8_models = fp8_models
        self.task = task
        self.task_to_loss = {
            "sft:data_process": lambda pipe, *args: args,
            "direct_distill:data_process": lambda pipe, *args: args,
            "sft": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi),
            "sft:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi),
            "direct_distill": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(pipe, **inputs_shared, **inputs_posi),
            "direct_distill:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(pipe, **inputs_shared, **inputs_posi),
        }
        self.max_timestep_boundary = max_timestep_boundary
        self.min_timestep_boundary = min_timestep_boundary
        
        # Store cached embeddings
        self.cached_pos_emb = cached_pos_emb
        self.cached_neg_emb = cached_neg_emb

    def get_pipeline_inputs(self, data):
        inputs_posi = {"context": self.cached_pos_emb.to(self.pipe.device, dtype=self.pipe.torch_dtype)}
        inputs_nega = {"context": self.cached_neg_emb.to(self.pipe.device, dtype=self.pipe.torch_dtype)}

        # metadata.jsonlのキーは "file_name" だが、UnifiedDatasetの処理でどう渡ってくるか確認
        # UnifiedDatasetはdictを返す。
        video_key = "file_name" if "file_name" in data else "video"

        inputs_shared = {
            "input_video": data[video_key],
            "height": data[video_key][0].size[1],
            "width": data[video_key][0].size[0],
            "num_frames": len(data[video_key]),
            "cfg_scale": 1,
            "tiled": False,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "cfg_merge": False,
            "vace_scale": 1,
            "max_timestep_boundary": self.max_timestep_boundary,
            "min_timestep_boundary": self.min_timestep_boundary,
        }

        for extra_input in self.extra_inputs:
            if extra_input == "input_image":
                inputs_shared["input_image"] = data[video_key][0]

        return inputs_shared, inputs_posi, inputs_nega

    def forward(self, data, inputs=None):
        if inputs is None: inputs = self.get_pipeline_inputs(data)
        inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)
        for unit in self.pipe.units:
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
        loss = self.task_to_loss[self.task](self.pipe, *inputs)
        return loss


def wan_parser():
    parser = argparse.ArgumentParser(description="Wan2.2 Training Script")
    parser = add_general_config(parser)
    parser = add_video_size_config(parser)
    
    # --dataset_base_path の required を False に上書き（--dataset_base_paths を優先するため）
    for action in parser._actions:
        if action.dest == 'dataset_base_path':
            action.required = False
            action.default = ""
            break
    
    parser.add_argument("--tokenizer_path", type=str, default=None, help="Path to tokenizer.")
    parser.add_argument("--max_timestep_boundary", type=float, default=1.0, help="Max timestep boundary.")
    parser.add_argument("--min_timestep_boundary", type=float, default=0.0, help="Min timestep boundary.")
    parser.add_argument("--initialize_model_on_cpu", default=False, action="store_true", help="Whether to initialize models on CPU.")

    # プロンプト関連
    parser.add_argument("--prompt_path", type=str, default="examples/wanvideo/model_training/prompt.txt", help="Path to positive prompt text file.")
    parser.add_argument("--negative_prompt_path", type=str, default="examples/wanvideo/model_training/nega_prompt.txt", help="Path to negative prompt text file.")
    parser.add_argument("--prompt_cache_dir", type=str, default=None, help="Directory to save/load cached prompt embeddings. If None, uses output_path.")

    # WandB関連
    parser.add_argument("--use_wandb", action="store_true", help="Use Weights & Biases for logging.")
    parser.add_argument("--wandb_project", type=str, default="wan2.2-training", help="WandB project name.")
    parser.add_argument("--wandb_run_name", type=str, default=None, help="WandB run name.")

    # Validation関連
    parser.add_argument("--validation_dataset_path", type=str, default=None, help="Path to validation dataset directory (e.g. .../test_000). (deprecated, use --validation_dataset_paths or --primary_validation_dataset_paths)")
    parser.add_argument("--validation_dataset_paths", type=str, default=None, help="Comma-separated list of validation dataset directories. (deprecated/fallback)")
    parser.add_argument("--primary_validation_dataset_paths", type=str, default=None, help="Comma-separated list of validation dataset directories for Early Stopping (e.g. .../test_000).")
    parser.add_argument("--secondary_validation_dataset_paths", type=str, default=None, help="Comma-separated list of validation dataset directories for Monitoring only (e.g. .../test_001,.../test_009).")
    parser.add_argument("--validation_steps", type=int, default=None, help="Run validation every X steps.")
    parser.add_argument("--num_validation_videos", type=int, default=10, help="Number of videos to generate during validation.")
    parser.add_argument("--validation_repeat", type=int, default=4, help="Number of repeats for validation loss calculation (reduces randomness).")
    parser.add_argument("--num_variations", type=int, default=0, help="Number of seed variations for full video generation (0 to skip).")
    parser.add_argument("--base_seed", type=int, default=42, help="Base seed for video generation.")
    
    # Warmup関連
    parser.add_argument("--warmup_steps", type=int, default=500, help="Number of warmup steps for learning rate scheduler.")
    
    # Early Stopping関連
    parser.add_argument("--early_stopping_patience", type=int, default=2, help="Number of validations without improvement before stopping.")

    # チェックポイント再開
    parser.add_argument("--resume_checkpoint", type=str, default=None, help="Path to a safetensors checkpoint to resume training from.")

    # 複数学習データセット対応（--dataset_base_pathを上書き）
    parser.add_argument("--dataset_base_paths", type=str, default=None, help="Comma-separated list of dataset base paths (e.g. .../train_000,.../train_001). If not specified, falls back to --dataset_base_path.")

    return parser


if __name__ == "__main__":
    parser = wan_parser()
    args = parser.parse_args()

    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)],
        log_with="wandb" if args.use_wandb else None, # AcceleratorにWandBを使用することを通知
        project_dir=args.output_path # ログの保存先（WandBのローカルファイルなど）
    )

    if args.prompt_cache_dir is None:
        args.prompt_cache_dir = args.output_path

    # 1. Cache Prompts (Run on main process first, or handle properly in multi-gpu)
    # Since we save to file, we can let main process do it and others wait, or just let rank 0 do it.
    cached_pos_emb = None
    cached_neg_emb = None

    # メインプロセスでキャッシュを作成/確認
    if accelerator.is_main_process:
        cache_prompts(args, accelerator.device)
    accelerator.wait_for_everyone()

    # 全プロセスでキャッシュをロード
    cached_pos_emb, cached_neg_emb = cache_prompts(args, "cpu")

    # 2. データセット設定
    # args.dataset_base_paths がカンマ区切りで複数フォルダを指定可能
    # --dataset_base_paths が未指定の場合は --dataset_base_path にフォールバック（後方互換性）
    if args.dataset_base_paths:
        dataset_paths_str = args.dataset_base_paths
    else:
        dataset_paths_str = args.dataset_base_path
        accelerator.print("[Dataset] Using --dataset_base_path (single path mode). Use --dataset_base_paths for multiple paths.")
    
    # 各フォルダ構造: .../train_XXX/videos/metadata.jsonl
    dataset_paths = [p.strip() for p in dataset_paths_str.split(",") if p.strip()]
    
    if len(dataset_paths) == 0:
        raise ValueError("No dataset paths specified. Use --dataset_base_paths to specify one or more paths.")
    
    datasets = []
    total_samples = 0
    for base_path in dataset_paths:
        video_dir = os.path.join(base_path, "videos")
        metadata_path = os.path.join(video_dir, "metadata.jsonl")
        
        if not os.path.exists(metadata_path):
            accelerator.print(f"[Dataset] Warning: Metadata not found at {metadata_path}. Skipping.")
            continue
        
        ds = UnifiedDataset(
            base_path=base_path,
            metadata_path=metadata_path,
            repeat=args.dataset_repeat,
            data_file_keys=args.data_file_keys.split(","),
            main_data_operator=UnifiedDataset.default_video_operator(
                base_path=video_dir,
                max_pixels=args.max_pixels,
                height=args.height,
                width=args.width,
                height_division_factor=16,
                width_division_factor=16,
                num_frames=args.num_frames,
                time_division_factor=4,
                time_division_remainder=1,
            ),
            special_operator_map={
                "animate_face_video": ToAbsolutePath(base_path) >> LoadVideo(args.num_frames, 4, 1, frame_processor=ImageCropAndResize(512, 512, None, 16, 16)),
                "input_audio": ToAbsolutePath(base_path) >> LoadAudio(sr=16000),
            }
        )
        datasets.append(ds)
        total_samples += len(ds.data)
        accelerator.print(f"[Dataset] Loaded {len(ds.data)} samples from {base_path}")
    
    if len(datasets) == 0:
        raise FileNotFoundError("No valid datasets found. Please check your dataset paths and structure.")
    
    # 単一または複数データセットを統合
    if len(datasets) == 1:
        dataset = datasets[0]
    else:
        dataset = ConcatDataset(datasets)
    
    accelerator.print(f"[Dataset] Total training samples: {total_samples}")

    model = WanTrainingModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        tokenizer_path=args.tokenizer_path,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path,
        preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        fp8_models=args.fp8_models,
        offload_models=args.offload_models,
        task=args.task,
        device="cpu" if args.initialize_model_on_cpu else accelerator.device,
        max_timestep_boundary=args.max_timestep_boundary,
        min_timestep_boundary=args.min_timestep_boundary,
        # Pass cached embeddings
        cached_pos_emb=cached_pos_emb,
        cached_neg_emb=cached_neg_emb,
        # Pass resume checkpoint
        resume_checkpoint=args.resume_checkpoint,
    )

    # ModelLoggerの代わりに拡張したValidationModelLoggerを使用
    early_stopping_handler = EarlyStoppingHandler(patience=args.early_stopping_patience)
    model_logger = ValidationModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        args=args,
        early_stopping_handler=early_stopping_handler
    )

    launcher_map = {
        "sft:data_process": launch_data_process_task,
        "direct_distill:data_process": launch_data_process_task,
        "sft": launch_training_task_with_wandb,
        "sft:train": launch_training_task_with_wandb,
        "direct_distill": launch_training_task_with_wandb,
        "direct_distill:train": launch_training_task_with_wandb,
    }
    launcher_map[args.task](accelerator, dataset, model, model_logger, args=args)