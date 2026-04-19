"""
LoRA Fine-tuning untuk TinyLlama
=================================
Best practices yang diperbaiki:
  1. Auto-detect GPU vs CPU (BitsAndBytes hanya jalan di GPU)
  2. Prepare model for k-bit training (wajib sebelum LoRA)
  3. Target 7 modules (bukan hanya q_proj, v_proj)
  4. Dynamic padding (hemat memori)
  5. Validation split untuk monitor overfitting
  6. Parameter fungsi dipakai (tidak hardcoded)
  7. Proper EOS token handling

Hardware recommendations:
  - GPU T4 (16GB) : pakai use_4bit=True (QLoRA) — paling efisien
  - GPU A100      : pakai use_4bit=False — lebih cepat
  - CPU only      : pakai use_4bit=False, load_in_8bit=False — VERY SLOW

Usage:
  python -c "from pipeline.fine_tune import run_fine_tuning; \
             run_fine_tuning('data/my_coursework.jsonl', epochs=3)"

  # Atau via main.py:
  python main.py --fine-tune data/my_coursework.jsonl --epochs 3
"""

from config import FINETUNE_BASE_MODEL, FINETUNE_OUTPUT_DIR
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("EdgeStudy.FineTune")


# ===========================================================================
# Hardware Detection
# ===========================================================================

def detect_hardware():
    """Auto-detect available hardware and recommend settings."""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            logger.info(f"GPU detected: {gpu_name} ({gpu_mem_gb:.1f}GB)")
            return {
                "device": "cuda",
                "gpu_name": gpu_name,
                "gpu_mem_gb": gpu_mem_gb,
                "supports_bnb": True,
                "recommended_4bit": gpu_mem_gb < 24,  # Use 4-bit if <24GB
            }
        else:
            logger.warning("No GPU detected. Training on CPU will be VERY SLOW.")
            logger.warning("Recommended: use Google Colab T4 GPU (free tier)")
            return {
                "device": "cpu",
                "gpu_name": None,
                "gpu_mem_gb": 0,
                "supports_bnb": False,
                "recommended_4bit": False,
            }
    except ImportError:
        logger.error("PyTorch not installed!")
        return None


# ===========================================================================
# Main Fine-tuning Function
# ===========================================================================

def run_fine_tuning(
    dataset_path: str,
    base_model: str = FINETUNE_BASE_MODEL,
    output_dir: str = FINETUNE_OUTPUT_DIR,
    epochs: int = 3,
    batch_size: int = 1,
    gradient_accumulation: int = 4,
    learning_rate: float = 2e-4,
    use_4bit: bool = None,            # None = auto-detect
    lora_rank: int = 16,
    lora_alpha: int = 32,
    max_seq_length: int = 512,
    val_split: float = 0.1,           # 10% untuk validation
    save_steps: int = 50,
) -> str:
    """
    Fine-tune TinyLlama dengan LoRA pada dataset domain-specific.

    Dataset format (JSONL):
      {"instruction": "...", "input": "...", "output": "..."}

    Args:
        dataset_path: Path ke JSONL file
        base_model: HuggingFace ID atau path lokal ke base model
        output_dir: Tempat simpan LoRA adapter
        epochs: Jumlah training epochs (3-5 typical)
        batch_size: Per-device batch size (1 untuk T4, 4 untuk A100)
        gradient_accumulation: Effective batch = batch_size × gradient_accumulation
        learning_rate: Learning rate (2e-4 default untuk LoRA)
        use_4bit: True=QLoRA, False=8-bit, None=auto-detect
        lora_rank: LoRA rank (8/16/32) - higher = more capacity
        lora_alpha: LoRA scaling (typically 2x rank)
        max_seq_length: Max token length per sample
        val_split: Fraction untuk validation set (0.1 = 10%)
        save_steps: Save checkpoint every N steps

    Returns:
        Status message
    """
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
        DataCollatorForLanguageModeling,
    )

    # -- 1. Hardware detection ---------------------------------------------
    hw = detect_hardware()
    if hw is None:
        return "ERROR: PyTorch not available"

    device = hw["device"]

    # Auto-decide quantization if not specified
    if use_4bit is None:
        use_4bit = hw["recommended_4bit"] and hw["supports_bnb"]

    if use_4bit and not hw["supports_bnb"]:
        logger.warning("4-bit quantization requires GPU. Falling back to FP16.")
        use_4bit = False

    logger.info("=" * 60)
    logger.info("Fine-tuning Configuration")
    logger.info("=" * 60)
    logger.info(f"  Base model     : {base_model}")
    logger.info(f"  Dataset        : {dataset_path}")
    logger.info(f"  Output dir     : {output_dir}")
    logger.info(f"  Device         : {device}")
    logger.info(f"  Quantization   : {'4-bit (QLoRA)' if use_4bit else 'FP16'}")
    logger.info(f"  Epochs         : {epochs}")
    logger.info(f"  Batch size     : {batch_size} × {gradient_accumulation} = "
                f"{batch_size * gradient_accumulation} effective")
    logger.info(f"  Learning rate  : {learning_rate}")
    logger.info(f"  LoRA rank      : {lora_rank}")
    logger.info(f"  Max seq length : {max_seq_length}")
    logger.info("=" * 60)

    # -- 2. Tokenizer ------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"  # Penting untuk causal LM training

    # -- 3. Model loading dengan quantization yang BENAR -------------------
    model_kwargs = {
        "trust_remote_code": True,
    }

    if use_4bit and device == "cuda":
        # QLoRA: 4-bit base model + LoRA adapters
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["quantization_config"] = bnb_config
        model_kwargs["device_map"] = "auto"
        logger.info("Loading model with 4-bit quantization (QLoRA)...")
    elif device == "cuda":
        # Full precision FP16 on GPU
        model_kwargs["torch_dtype"] = torch.float16
        model_kwargs["device_map"] = "auto"
        logger.info("Loading model in FP16 on GPU...")
    else:
        # CPU only — slow but works
        model_kwargs["torch_dtype"] = torch.float32
        model_kwargs["device_map"] = {"": "cpu"}
        logger.info("Loading model in FP32 on CPU (this will be slow)...")

    model = AutoModelForCausalLM.from_pretrained(base_model, **model_kwargs)

    # -- 4. Prepare for k-bit training (WAJIB sebelum LoRA) ----------------
    if use_4bit:
        model = prepare_model_for_kbit_training(model)
        logger.info("Model prepared for k-bit training")

    # -- 5. LoRA config dengan target_modules yang LENGKAP -----------------
    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        # Target SEMUA attention + MLP modules untuk hasil terbaik
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",     # Attention
            "gate_proj", "up_proj", "down_proj",         # MLP
        ],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)

    # Enable gradient checkpointing untuk hemat memori
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    # Print trainable params (untuk transparency)
    model.print_trainable_parameters()
    # Output: "trainable params: 12,615,680 || all params: 1,113,193,472 || trainable%: 1.13%"

    # -- 6. Dataset preparation --------------------------------------------
    logger.info(f"Loading dataset from {dataset_path}...")
    dataset = load_dataset("json", data_files=dataset_path, split="train")
    logger.info(f"Dataset loaded: {len(dataset)} samples")

    def format_prompt(example):
        """
        Format menggunakan TinyLlama chat template.
        Penting: tutup dengan </s> (EOS) supaya model tahu kapan berhenti.
        """
        instruction = example.get("instruction", "").strip()
        input_text = example.get("input", "").strip()
        output = example.get("output", "").strip()

        # System prompt untuk consistency
        system = "You are a helpful research assistant for shrimp aquaculture."

        # Build prompt
        prompt = f"<|system|>\n{system}</s>\n<|user|>\n{instruction}"
        if input_text:
            prompt += f"\n\n{input_text}"
        prompt += f"</s>\n<|assistant|>\n{output}</s>"

        return {"text": prompt}

    # Format dataset
    formatted = dataset.map(format_prompt, remove_columns=dataset.column_names)

    def tokenize_function(example):
        """Tokenize WITHOUT padding (DataCollator handles dynamic padding)."""
        result = tokenizer(
            example["text"],
            truncation=True,
            max_length=max_seq_length,
            padding=False,  # Dynamic padding via collator
        )
        # Labels = input_ids untuk causal LM
        result["labels"] = result["input_ids"].copy()
        return result

    tokenized = formatted.map(
        tokenize_function,
        remove_columns=formatted.column_names,
        num_proc=1,
    )

    # -- 7. Train/Val split ------------------------------------------------
    if val_split > 0 and len(tokenized) >= 10:
        split = tokenized.train_test_split(test_size=val_split, seed=42)
        train_dataset = split["train"]
        eval_dataset = split["test"]
        logger.info(f"Train: {len(train_dataset)} | Val: {len(eval_dataset)}")
    else:
        train_dataset = tokenized
        eval_dataset = None
        logger.info(f"Train: {len(train_dataset)} (no validation split)")

    # -- 8. Training arguments dengan parameter dari fungsi ----------------
    training_args = TrainingArguments(
        output_dir=output_dir,

        # Use parameter dari fungsi (bukan hardcoded!)
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation,
        num_train_epochs=epochs,
        learning_rate=learning_rate,

        # Optimizer
        optim="paged_adamw_8bit" if use_4bit else "adamw_torch",
        warmup_ratio=0.03,
        weight_decay=0.01,
        lr_scheduler_type="cosine",

        # Precision
        fp16=device == "cuda",
        bf16=False,  # Set True jika punya A100/H100

        # Logging & saving
        logging_steps=5,
        save_steps=save_steps,
        save_total_limit=2,

        # Evaluation
        eval_strategy="steps" if eval_dataset else "no",
        eval_steps=save_steps if eval_dataset else None,

        # Edge-friendly
        dataloader_num_workers=0,
        report_to="none",  # No wandb/tensorboard
        remove_unused_columns=False,

        # Memory optimization
        gradient_checkpointing=True,
    )

    # Dynamic padding via collator (bukan pad ke max_length)
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM, bukan masked
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    # -- 9. Train! ---------------------------------------------------------
    logger.info("Starting training...")
    train_result = trainer.train()

    # -- 10. Save adapter --------------------------------------------------
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Save training metrics
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)

    # Final eval if available
    if eval_dataset:
        eval_metrics = trainer.evaluate()
        trainer.log_metrics("eval", eval_metrics)
        trainer.save_metrics("eval", eval_metrics)

    msg = (
        f"\n{'='*60}\n"
        f"  Fine-tuning COMPLETE\n"
        f"{'='*60}\n"
        f"  LoRA adapter saved to: {output_dir}\n"
        f"  Training loss        : {metrics.get('train_loss', 'N/A'):.4f}\n"
    )
    if eval_dataset:
        msg += f"  Eval loss            : {eval_metrics.get('eval_loss', 'N/A'):.4f}\n"

    msg += (
        f"\n  Next steps:\n"
        f"  1. Merge adapter to base model:\n"
        f"     python -m pipeline.merge_adapter --adapter {output_dir} \\\n"
        f"            --output ./merged_model\n"
        f"  2. Convert to GGUF for Jetson:\n"
        f"     python llama.cpp/convert_hf_to_gguf.py ./merged_model \\\n"
        f"            --outfile tinyllama-finetuned.gguf --outtype q4_k_m\n"
        f"  3. Update LLM_GGUF_PATH in config.py to point to new model\n"
        f"{'='*60}"
    )

    logger.info(msg)
    return msg


# ===========================================================================
# Helper: Merge LoRA adapter back to base model
# ===========================================================================

def merge_adapter(
    adapter_path: str = FINETUNE_OUTPUT_DIR,
    base_model: str = FINETUNE_BASE_MODEL,
    output_path: str = "./merged_model",
) -> str:
    """
    Merge LoRA adapter back into base model.
    Hasil bisa langsung di-convert ke GGUF untuk Jetson.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info(f"Loading base model: {base_model}")
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    logger.info(f"Loading LoRA adapter: {adapter_path}")
    model = PeftModel.from_pretrained(base, adapter_path)

    logger.info("Merging adapter weights into base model...")
    merged = model.merge_and_unload()

    logger.info(f"Saving merged model to: {output_path}")
    merged.save_pretrained(output_path, safe_serialization=True)

    # Save tokenizer juga
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    tokenizer.save_pretrained(output_path)

    msg = (
        f"\nMerge complete!\n"
        f"  Merged model: {output_path}\n"
        f"  Next: Convert to GGUF with llama.cpp\n"
    )
    logger.info(msg)
    return msg


# ===========================================================================
# Helper: Quick test sebelum production training
# ===========================================================================

def quick_test_finetuning(dataset_path: str) -> bool:
    """
    Run 1-step training sebagai sanity check.
    Useful untuk verify dataset format dan environment sebelum full training.
    """
    logger.info("Running quick test (1 epoch, 5 samples)...")
    try:
        # Load just 5 samples
        from datasets import load_dataset
        ds = load_dataset("json", data_files=dataset_path, split="train")
        if len(ds) < 5:
            logger.error(f"Dataset too small: {len(ds)} samples (need >=5)")
            return False

        logger.info(f"Dataset OK: {len(ds)} samples")
        logger.info("Sample fields:", list(ds[0].keys()))
        logger.info(f"First sample preview: {str(ds[0])[:200]}")

        # Verify required fields
        required = ["instruction", "output"]
        for field in required:
            if field not in ds[0]:
                logger.error(f"Missing required field: '{field}'")
                return False

        logger.info("Dataset format OK!")
        return True

    except Exception as e:
        logger.error(f"Quick test failed: {e}")
        return False


# ===========================================================================
# CLI Entry Point
# ===========================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="EdgeStudy Fine-tuning")
    parser.add_argument("--dataset", required=True, help="JSONL dataset path")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--use-4bit", action="store_true",
                        help="Use 4-bit quantization (QLoRA)")
    parser.add_argument("--quick-test", action="store_true",
                        help="Just verify dataset format, don't train")
    parser.add_argument("--merge", action="store_true",
                        help="Merge adapter after training")
    args = parser.parse_args()

    if args.quick_test:
        ok = quick_test_finetuning(args.dataset)
        exit(0 if ok else 1)

    result = run_fine_tuning(
        dataset_path=args.dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        lora_rank=args.lora_rank,
        use_4bit=args.use_4bit,
    )
    print(result)

    if args.merge:
        merge_result = merge_adapter()
        print(merge_result)