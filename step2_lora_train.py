# train.py
# -*- coding: utf-8 -*-
"""
DeepSpeed-ready train script (no LoRA).

- Full-parameter SFT while only chemistry embedding rows are trainable (model.py).
- Namespace & boundary tokens are configurable via CLI (and utils.py defaults).
- DeepSpeed config is passed via --ds_config (a JSON path).
- Uses a tiny JSONL format for data (caption/gen).

"""

# import transformers

# # 确保先 import 这两个模块
# from transformers.utils import import_utils
# import transformers.trainer as trainer_mod

# def _no_check():
#     """
#     WARNING: Safety check for torch.load has been disabled manually.
#     Only do this if you fully trust all .bin checkpoints you load.
#     """
#     return None

# # 1) patch import_utils 里那个
# import_utils.check_torch_load_is_safe = _no_check

# # 2) patch trainer.py 模块里引用的那个
# trainer_mod.check_torch_load_is_safe = _no_check

import os
import sys
import json
import math
import argparse
import random
import numpy as np
from dataclasses import dataclass
from typing import List, Dict

import torch
from torch.utils.data import ConcatDataset
from transformers import AutoModelForCausalLM, AutoTokenizer   
from transformers import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
from transformers import Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model

from model import ChemUniModel
from tokenizer.aggregated_tokenizer import SmilesAwareTokenizer
from dataset.step2_lora_dataset import LoRADataset, BalancedTaskSampler
from utils.smiles_utils import (
    rewrite_smiles_spans, collect_chem_token_ids,
    DEFAULT_PREFIX, DEFAULT_SUFFIX, DEFAULT_SMILES_START, DEFAULT_SMILES_END,
    DEFAULT_SMILES_REGEX
)
from utils.model_utils import (
    SplitEmbedding, SplitLMHead,
    install_split_embeddings, build_optimizer_for_split
)


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.random.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# -------------------------
# Collator
# -------------------------
@dataclass
class PadCollator:
    pad_id: int
    def __call__(self, batch: List[Dict]):
        L = max(len(x["input_ids"]) for x in batch)
        input_ids, attn, labels = [], [], []
        for x in batch:
            n = len(x["input_ids"])
            pad_n = L - n
            input_ids.append(x["input_ids"] + [self.pad_id]*pad_n)
            attn.append([1]*n + [0]*pad_n)
            labels.append(x["labels"] + [-100]*pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

# -------------------------
# Custom Trainer to build optimizer with param groups (DeepSpeed-compatible)
# -------------------------
class CustomLoaderTrainer(Trainer):
    def __init__(self, *args, train_dataloader=None, eval_dataloader=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._train_dataloader = train_dataloader
        self._eval_dataloader = eval_dataloader

    def get_train_dataloader(self):
        if self._train_dataloader is None:
            return super().get_train_dataloader()
        return self._train_dataloader

    def get_eval_dataloader(self, eval_dataset=None):
        if self._eval_dataloader is None:
            return super().get_eval_dataloader(eval_dataset)
        return self._eval_dataloader


# -------------------------
# Main
# -------------------------
def main(args):
    seed_all(args.seed)
    # Tokenizer
    if SmilesAwareTokenizer is not None:
        tok = SmilesAwareTokenizer.from_pretrained(
            args.tokenizer_dir,
            use_fast=True,
        )
    else:
        tok = AutoTokenizer.from_pretrained(
            args.tokenizer_dir,
            use_fast=True,
        )
    if tok.pad_token_id is None:
        tok.add_special_tokens({"pad_token": "<PAD>"})

    # Datasets
    train_jsonl_map = {
        os.path.splitext(fn)[0]: os.path.join(args.train_dir, fn)
        for fn in os.listdir(args.train_dir)
        if fn.endswith(".jsonl")
    }
    train_ds = LoRADataset(
            task_jsonl_map=train_jsonl_map,
            tokenizer=tok,
            max_len=args.max_len,
            chem_prefix=args.chem_prefix,
            chem_suffix=args.chem_suffix,
            smiles_start=args.smiles_start,
            smiles_end=args.smiles_end,
            regex=args.smiles_regex
        )
    train_sampler = BalancedTaskSampler(
        dataset=train_ds,
        generator=torch.Generator().manual_seed(42),
    )
    num_samples_per_epoch = train_sampler.num_samples

    # collator
    collator = PadCollator(pad_id=tok.pad_token_id)

    # Model (device_map=None for DeepSpeed control). bf16 if Ampere+.
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )

    # 冻结 input/output embeddings + lm_head
    input_emb = base_model.get_input_embeddings()
    if input_emb is not None:
        for p in input_emb.parameters():
            p.requires_grad = False

    output_emb = base_model.get_output_embeddings()
    if output_emb is not None:
        for p in output_emb.parameters():
            p.requires_grad = False

    if hasattr(base_model, "lm_head"):
        for p in base_model.lm_head.parameters():
            p.requires_grad = False

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        task_type="CAUSAL_LM",
    )
    base_model = get_peft_model(base_model, lora_config)

    # 对某些 HF 版本，LoRA + checkpointing 还需要：
    if hasattr(base_model, "enable_input_require_grads"):
        base_model.enable_input_require_grads()

    # old_vocab_size = base_model.get_input_embeddings().weight.size(0)
    # new_vocab_size = len(tok)
    
    # # assert new_vocab_size > old_vocab_size, "tokenizer vocab size must be larger after merging"

    # split_frozen_model = install_split_embeddings(base_model, tokenizer_len=new_vocab_size, original_vocab_size=old_vocab_size)

    # # Optimizer
    # split_frozen_optimizer = build_optimizer_for_split(split_frozen_model, lr=args.lr, weight_decay=args.weight_decay)

    # total_train_steps = len(train_ds) // args.batch_size * args.epochs
    # warmup_steps = int(0.1 * total_train_steps)

    # print(f"epochs: {args.epochs}, training steps per epoch: {len(train_ds) // args.batch_size}")
    # print(f"Total training steps: {total_train_steps}, Warmup steps: {warmup_steps}")

    # HF TrainingArguments
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        bf16=True, 
        logging_dir=args.log_dir,
        logging_steps=10,
        save_steps=args.save_steps,
        eval_strategy="no",
        eval_steps=args.save_steps,
        deepspeed=args.deepspeed_path,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
    )

    # split_frozen_scheduler = get_linear_schedule_with_warmup(
    #     split_frozen_optimizer, 
    #     num_warmup_steps=warmup_steps,  # Warmup 步数
    #     num_training_steps=total_train_steps  # 总训练步数
    # )

    training_args.emb_lr_factor = args.emb_lr_factor

    trainer = CustomLoaderTrainer(
        model=base_model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=None,
        data_collator=collator,
        tokenizer=tok,
    )

    base_model.gradient_checkpointing_enable()

    trainer.train()
    trainer.save_model(os.path.join(args.output_dir, "final_model"))
    tok.save_pretrained(os.path.join(args.output_dir, "final_tok"))



if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--tokenizer_dir", type=str, default="tokenizer/aggregated_tokenizer")
    parser.add_argument("--model_path", type=str, default="/data2/zengyu/models/Llama-2-7B-hf")
    parser.add_argument("--train_dir", type=str, default="data/step1_sft/train")
    parser.add_argument("--valid_dir", type=str, default="data/step1_sft/valid")
    parser.add_argument("--test_dir", type=str, default="data/step1_sft/test")
    # parser.add_argument("--zeroshot_dir", type=str, default="data/step1_sft/zeroshot")
    parser.add_argument("--log_dir", type=str, default="log/step1_sft")
    parser.add_argument("--output_dir", type=str, default="checkpoint/step1_sft")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--max_len", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--emb_lr_factor", type=float, default=0.3, help="embedding 学习率缩放系数，emb_lr = lr * emb_lr_factor")
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--save_steps", type=int, default=1000)

    parser.add_argument("--deepspeed_path", type=str, default="config/deepspeed_step2.json")
    # add local_rank to avoid DS argparse error
    parser.add_argument("--local_rank", type=int, default=-1, help="provided by deepspeed/torchrun")

    # Configurable namespace/boundaries/regex
    parser.add_argument("--chem_prefix", type=str, default=DEFAULT_PREFIX)
    parser.add_argument("--chem_suffix", type=str, default=DEFAULT_SUFFIX)
    parser.add_argument("--smiles_start", type=str, default=DEFAULT_SMILES_START)
    parser.add_argument("--smiles_end", type=str, default=DEFAULT_SMILES_END)
    parser.add_argument("--smiles_regex", type=str, default=DEFAULT_SMILES_REGEX)

    args = parser.parse_args()

    main(args)
