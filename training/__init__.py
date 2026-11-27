"""
Training Package
================
Fine-tuning and dataset preparation:
- Stratified 80/10/10 SFT dataset builder
- Parameter-efficient QLoRA fine-tuning for chemistry domain LLMs
"""

from .build_sft_dataset import build_sft_splits
from .qlora_finetune import run_qlora_finetuning, train_qlora

__all__ = [
    "build_sft_splits",
    "run_qlora_finetuning",
    "train_qlora",
]
