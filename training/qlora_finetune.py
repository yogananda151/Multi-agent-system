"""
qlora_finetune.py
QLoRA Supervised Fine-Tuning Script (Priority 8) using HuggingFace PEFT + TRL + BitsAndBytes.
Consumes stratified SFT JSONL splits built by build_sft_dataset.py:
  - outputs/sft_augmented_train.jsonl
  - outputs/sft_augmented_val.jsonl
Recipe (Paper Table V / Priority 8):
  - Base Model: Qwen/Qwen2.5-3B-Instruct (or google/gemma-2-2b-it)
  - Quantization: 4-bit NF4 via BitsAndBytesConfig
  - LoRA: r=16, lora_alpha=32, target_modules=['q_proj', 'v_proj']
  - Training: 3 epochs, batch_size=4, lr=2e-4
  - Output: outputs/chemistry_lora_adapter/
"""

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import json
import argparse
from typing import Dict, Any

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from config import (
    SFT_AUGMENTED_TRAIN_JSONL,
    SFT_AUGMENTED_VAL_JSONL,
    LORA_ADAPTER_DIR,
)


def format_sft_prompt(example: Dict[str, Any]) -> str:
    """Formats an Alpaca-style chemistry SFT record into instruction-tuning chat text."""
    instruction = str(example.get("instruction", "")).strip()
    inp = str(example.get("input", "")).strip()
    output = str(example.get("output", "")).strip()
    return (
        f"### Instruction:\n{instruction}\n\n"
        f"### Problem:\n{inp}\n\n"
        f"### Solution:\n{output}"
    )


def build_lora_config(r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.05) -> LoraConfig:
    """Constructs PEFT LoRA configuration matching Paper Table V recipe."""
    return LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "v_proj"],
    )


def build_bnb_config() -> BitsAndBytesConfig:
    """Constructs 4-bit NF4 quantization config via bitsandbytes."""
    compute_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )


def build_sft_training_args(
    output_dir: str = LORA_ADAPTER_DIR,
    epochs: int = 3,
    batch_size: int = 4,
    learning_rate: float = 2e-4,
    max_length: int = 1024,
) -> SFTConfig:
    """Constructs TRL SFTConfig training arguments."""
    use_gpu = torch.cuda.is_available()
    use_bf16 = bool(use_gpu and torch.cuda.is_bf16_supported())
    use_fp16 = bool(use_gpu and not use_bf16)

    return SFTConfig(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=2,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        fp16=use_fp16,
        bf16=use_bf16,
        max_length=max_length,
        dataset_text_field="text",
        report_to="none",
    )


def load_sft_splits(train_path: str = SFT_AUGMENTED_TRAIN_JSONL, val_path: str = SFT_AUGMENTED_VAL_JSONL):
    """Loads train and validation JSONL splits and formats into 'text' column."""
    if not os.path.exists(train_path) or not os.path.exists(val_path):
        from training.build_sft_dataset import build_sft_splits
        build_sft_splits()

    ds = load_dataset("json", data_files={"train": train_path, "validation": val_path})
    ds = ds.map(lambda ex: {"text": format_sft_prompt(ex)})
    return ds["train"], ds["validation"]


def run_qlora_finetuning(
    model_name: str = "Qwen/Qwen2.5-3B-Instruct",
    train_path: str = SFT_AUGMENTED_TRAIN_JSONL,
    val_path: str = SFT_AUGMENTED_VAL_JSONL,
    output_dir: str = LORA_ADAPTER_DIR,
    epochs: int = 3,
    batch_size: int = 4,
    learning_rate: float = 2e-4,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """
    Executes QLoRA fine-tuning on GPU or validates the full pipeline & configs in --dry-run mode.
    """
    train_ds, val_ds = load_sft_splits(train_path, val_path)
    lora_config = build_lora_config(r=16, lora_alpha=32)
    bnb_config = build_bnb_config()
    training_args = build_sft_training_args(
        output_dir=output_dir,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
    )

    recipe_summary = {
        "base_model": model_name,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "lora": {
            "r": lora_config.r,
            "lora_alpha": lora_config.lora_alpha,
            "target_modules": list(lora_config.target_modules),
        },
        "quantization": "4-bit NF4 (bitsandbytes)",
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "cuda_available": torch.cuda.is_available(),
        "output_dir": output_dir,
    }

    if dry_run or not torch.cuda.is_available():
        os.makedirs(output_dir, exist_ok=True)
        manifest_path = os.path.join(output_dir, "qlora_training_config.json")
        recipe_summary["status"] = "dry_run_validated" if dry_run else "skipped_no_cuda_saved_recipe"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(recipe_summary, f, indent=4)
        print(f"[QLoRA] Validated SFT datasets ({len(train_ds)} train / {len(val_ds)} val) and saved recipe -> {manifest_path}")
        return recipe_summary

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    train_result = trainer.train()
    os.makedirs(output_dir, exist_ok=True)
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    recipe_summary["status"] = "completed"
    recipe_summary["train_loss"] = float(getattr(train_result, "training_loss", 0.0))
    with open(os.path.join(output_dir, "qlora_training_config.json"), "w", encoding="utf-8") as f:
        json.dump(recipe_summary, f, indent=4)
    print(f"[QLoRA] LoRA adapter saved to: {output_dir}")
    return recipe_summary


def main():
    parser = argparse.ArgumentParser(description="QLoRA Fine-Tuning for JEE Main Chemistry LLM.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct", help="HuggingFace base model ID.")
    parser.add_argument("--train", type=str, default=SFT_AUGMENTED_TRAIN_JSONL, help="Train JSONL path.")
    parser.add_argument("--val", type=str, default=SFT_AUGMENTED_VAL_JSONL, help="Validation JSONL path.")
    parser.add_argument("--output", type=str, default=LORA_ADAPTER_DIR, help="Output LoRA adapter directory.")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=4, help="Per-device batch size.")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate.")
    parser.add_argument("--dry-run", action="store_true", help="Validate data and QLoRA configs without training.")
    args = parser.parse_args()

    run_qlora_finetuning(
        model_name=args.model,
        train_path=args.train,
        val_path=args.val,
        output_dir=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        dry_run=args.dry_run,
    )


train_qlora = run_qlora_finetuning


if __name__ == "__main__":
    main()
