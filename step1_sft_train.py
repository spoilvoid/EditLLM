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

from model import ChemUniModel
from tokenizer.aggregated_tokenizer import SmilesAwareTokenizer
from dataset.step1_sft_dataset import SFTDataset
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
class EmbAwareTrainer(Trainer):
    """
    自定义 create_optimizer，将 embedding（含新 SMILES token）放在一个 param group，
    使用 learning_rate * emb_lr_factor，其余参数使用 learning_rate。
    """

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer

        model = self.model

        # 对 LLaMAForCausalLM 一般是 "model.embed_tokens" + "lm_head"
        emb_keywords = ["model.embed_tokens", "embed_tokens", "lm_head"]

        # no_decay 规则
        no_decay_keywords = [
            "bias",
            "LayerNorm.weight",
            "layer_norm.weight",
            "ln_f.weight",
        ]

        emb_params_decay = []
        emb_params_no_decay = []
        other_params_decay = []
        other_params_no_decay = []

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue

            is_emb = any(k in name for k in emb_keywords)
            is_no_decay = any(nd in name for nd in no_decay_keywords)

            if is_emb:
                if is_no_decay:
                    emb_params_no_decay.append(param)
                else:
                    emb_params_decay.append(param)
            else:
                if is_no_decay:
                    other_params_no_decay.append(param)
                else:
                    other_params_decay.append(param)

        base_lr = self.args.learning_rate
        emb_lr_factor = getattr(self.args, "emb_lr_factor", 0.3)
        emb_lr = base_lr * emb_lr_factor

        print(
            f"[EmbAwareTrainer] base_lr={base_lr}, emb_lr_factor={emb_lr_factor}, emb_lr={emb_lr}"
        )
        print(
            f"[EmbAwareTrainer] emb_params_decay={len(emb_params_decay)}, "
            f"emb_params_no_decay={len(emb_params_no_decay)}, "
            f"other_params_decay={len(other_params_decay)}, "
            f"other_params_no_decay={len(other_params_no_decay)}"
        )

        optimizer_grouped_parameters = []

        if emb_params_decay:
            optimizer_grouped_parameters.append(
                {
                    "params": emb_params_decay,
                    "lr": emb_lr,
                    "weight_decay": self.args.weight_decay,
                }
            )
        if emb_params_no_decay:
            optimizer_grouped_parameters.append(
                {
                    "params": emb_params_no_decay,
                    "lr": emb_lr,
                    "weight_decay": 0.0,
                }
            )
        if other_params_decay:
            optimizer_grouped_parameters.append(
                {
                    "params": other_params_decay,
                    "lr": base_lr,
                    "weight_decay": self.args.weight_decay,
                }
            )
        if other_params_no_decay:
            optimizer_grouped_parameters.append(
                {
                    "params": other_params_no_decay,
                    "lr": base_lr,
                    "weight_decay": 0.0,
                }
            )

        optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)
        self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)
        return self.optimizer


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
    train_ds_list = []
    for filename in os.listdir(args.train_dir):
        train_path = os.path.join(args.train_dir, filename)
        train_ds = SFTDataset(
            path=train_path,
            tokenizer=tok,
            max_len=args.max_len,
            chem_prefix=args.chem_prefix,
            chem_suffix=args.chem_suffix,
            smiles_start=args.smiles_start,
            smiles_end=args.smiles_end,
            regex=args.smiles_regex
        )
        train_ds_list.append(train_ds)
    train_ds = ConcatDataset(train_ds_list)

    valid_ds_list = []
    for filename in os.listdir(args.valid_dir):
        valid_path = os.path.join(args.valid_dir, filename)
        valid_ds = SFTDataset(
            path=valid_path,
            tokenizer=tok,
            max_len=args.max_len,
            chem_prefix=args.chem_prefix,
            chem_suffix=args.chem_suffix,
            smiles_start=args.smiles_start,
            smiles_end=args.smiles_end,
            regex=args.smiles_regex
        )
        valid_ds_list.append(valid_ds)
    valid_ds = ConcatDataset(valid_ds_list)

    test_ds_list = []
    for filename in os.listdir(args.test_dir):
        test_path = os.path.join(args.test_dir, filename)
        test_ds = SFTDataset(
            path=test_path,
            tokenizer=tok,
            max_len=args.max_len,
            chem_prefix=args.chem_prefix,
            chem_suffix=args.chem_suffix,
            smiles_start=args.smiles_start,
            smiles_end=args.smiles_end,
            regex=args.smiles_regex
        )
        test_ds_list.append(test_ds)
    test_ds = ConcatDataset(test_ds_list)

    # zeroshot_ds_list = []
    # for filename in os.listdir(args.zeroshot_dir):
    #     zeroshot_path = os.path.join(args.zeroshot_dir, filename)
    #     zeroshot_ds = SFTDataset(
    #         path=zeroshot_path,
    #         tokenizer=tok,
    #         max_len=args.max_len,
    #         chem_prefix=args.chem_prefix,
    #         chem_suffix=args.chem_suffix,
    #         smiles_start=args.smiles_start,
    #         smiles_end=args.smiles_end,
    #         regex=args.smiles_regex
    #     )
    #     zeroshot_ds_list.append(zeroshot_ds)
    # zeroshot_ds = ConcatDataset(zeroshot_ds_list)

    # collator
    collator = PadCollator(pad_id=tok.pad_token_id)

    # Model (device_map=None for DeepSpeed control). bf16 if Ampere+.
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )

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
        eval_strategy="no" if valid_ds is None else "steps",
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

    trainer = EmbAwareTrainer(
        model=base_model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        data_collator=collator,
        tokenizer=tok,
    )

    # trainer = Trainer(
    #     model=split_frozen_model,                # 不要 .to(device)
    #     args=training_args,
    #     train_dataset=train_ds,
    #     eval_dataset=test_ds,
    #     data_collator=collator,
    #     # optimizers=(split_frozen_optimizer, split_frozen_scheduler),
    #     optimizers=(split_frozen_optimizer, None),
    #     tokenizer=tok,
    # )
    
    # # detailed config
    # split_frozen_model.gradient_checkpointing_enable()

    base_model.gradient_checkpointing_enable()

    trainer.train()
    trainer.save_model(os.path.join(args.output_dir, "final_model"))
    tok.save_pretrained(os.path.join(args.output_dir, "final_tok"))

    if test_ds is not None:
        metrics = trainer.evaluate(eval_dataset=test_ds)
        if "eval_loss" in metrics:
            ppl = math.exp(metrics["eval_loss"])
            print(f"[Eval] loss={metrics['eval_loss']:.4f} | ppl={ppl:.2f}")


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

    parser.add_argument("--deepspeed_path", type=str, default="config/deepspeed.json")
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
