# step0_pretrain_train.py
# -*- coding: utf-8 -*-
"""
Stage0: 纯 SMILES 预热训练

- 使用 SplitEmbedding + SplitLMHead 绑定新 token embedding
- 只训练：新增 SMILES token embedding + Transformer 顶层若干层
- DeepSpeed-ready，风格对齐 step1_sft_train.py
"""

import os
import math
import argparse
from dataclasses import dataclass
from typing import List, Dict

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import ConcatDataset
from transformers import (
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    set_seed,
    PreTrainedTokenizerBase,
)
from transformers.trainer_pt_utils import get_parameter_names

from tokenizer.aggregated_tokenizer import SmilesAwareTokenizer
from dataset.step0_pretrain_dataset import PretrainDataset
from utils.smiles_utils import (
    DEFAULT_PREFIX, DEFAULT_SUFFIX,
    DEFAULT_SMILES_START, DEFAULT_SMILES_END,
    DEFAULT_SMILES_REGEX,
    DEFAULT_START, DEFAULT_END,
)
from utils.model_utils import (
    SplitEmbedding, SplitLMHead,
    install_split_embeddings, build_optimizer_for_split,
)


# =========================
# Collator：纯 LM，labels = input_ids
# =========================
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

# =========================
# 冻结策略：只训最后 N 层 + 新增 embedding
# =========================

def freeze_for_stage0_partial(model, train_last_n_layers: int = 4):
    """
    - 先把所有参数 requires_grad=False
    - 解冻：
        1) SplitEmbedding.new_emb（新增 token 的 embedding）
        2) Transformer 最后 N 层
        3) 最终 norm（如果有）
    """
    # 1) 先全部冻结
    for p in model.parameters():
        p.requires_grad = False

    # 2) 解冻 token embedding
    in_emb = model.get_input_embeddings()
    for p in in_emb.parameters():
        p.requires_grad = True

    # 3) 找 base transformer 模块
    base = getattr(model, "model", None) or getattr(model, "transformer", None)
    if base is None:
        raise ValueError("Cannot find base transformer module (`model` or `transformer`).")

    # 4) 找层列表：LLaMA 是 base.layers，GPT 类模型是 base.h
    if hasattr(base, "layers"):
        layers = list(base.layers)
    elif hasattr(base, "h"):
        layers = list(base.h)
    else:
        raise ValueError("Cannot find `layers` or `h` on base transformer module.")

    # 5) 解冻最后 N 层
    if train_last_n_layers > 0:
        for layer in layers[-train_last_n_layers:]:
            for p in layer.parameters():
                p.requires_grad = True

    # 6) 解冻最终 norm（如果存在）
    for attr in ["norm", "ln_f", "final_layer_norm"]:
        if hasattr(base, attr):
            for p in getattr(base, attr).parameters():
                p.requires_grad = True

    # 7) 打印一下可训练参数占比
    total, trainable = 0, 0
    for p in model.parameters():
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
    print(f"[Stage0] params: total={total/1e6:.2f}M, trainable={trainable/1e6:.2f}M "
          f"({100.0 * trainable / total:.2f}%)")


def build_standard_optimizer(model: nn.Module, lr: float = 2e-5, weight_decay: float = 0.01) -> AdamW:
    """
    只对 requires_grad=True 的参数建 AdamW，norm/bias 不做 weight decay
    """
    decay_parameters = get_parameter_names(model, [nn.LayerNorm])
    decay_parameters = [n for n in decay_parameters if "bias" not in n]

    decay_params = []
    no_decay_params = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n in decay_parameters:
            decay_params.append(p)
        else:
            no_decay_params.append(p)

    optimizer_grouped_parameters = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    optimizer = AdamW(optimizer_grouped_parameters, lr=lr)
    return optimizer

# =========================
# 主训练逻辑
# =========================

def main(args):
    set_seed(args.seed)

    # -------- Tokenizer --------
    tok = SmilesAwareTokenizer.from_pretrained(args.tokenizer_dir, use_fast=True)
    if tok.pad_token_id is None:
        tok.add_special_tokens({"pad_token": "<PAD>"})
    tok.padding_side = "right"

    # -------- Dataset --------
    # 和 step1 一样：遍历 train_dir 下所有文件，然后 ConcatDataset
    train_ds_list = []
    for filename in sorted(os.listdir(args.train_dir)):
        train_path = os.path.join(args.train_dir, filename)
        if not os.path.isfile(train_path):
            continue
        if not (filename.endswith(".csv") or filename.endswith(".jsonl")):
            continue

        ds = PretrainDataset(
            path=train_path,
            tokenizer=tok,
            max_len=args.max_len,
            chem_prefix=args.chem_prefix,
            chem_suffix=args.chem_suffix,
            smiles_start=args.smiles_start,
            smiles_end=args.smiles_end,
            regex=args.smiles_regex,
        )
        train_ds_list.append(ds)
        print(f"[Dataset] add {train_path}, size={len(ds)}")

    assert len(train_ds_list) > 0, "No training files found in train_dir"
    train_ds = ConcatDataset(train_ds_list)
    print(f"[Dataset] Total train samples: {len(train_ds)}")

    test_ds_list = []
    for filename in sorted(os.listdir(args.test_dir)):
        test_path = os.path.join(args.test_dir, filename)
        if not os.path.isfile(test_path):
            continue
        if not (filename.endswith(".csv") or filename.endswith(".jsonl")):
            continue

        ds = PretrainDataset(
            path=test_path,
            tokenizer=tok,
            max_len=args.max_len,
            chem_prefix=args.chem_prefix,
            chem_suffix=args.chem_suffix,
            smiles_start=args.smiles_start,
            smiles_end=args.smiles_end,
            regex=args.smiles_regex,
        )
        test_ds_list.append(ds)
        print(f"[Dataset] add {test_path}, size={len(ds)}")

    assert len(test_ds_list) > 0, "No test files found in test_dir"
    test_ds = ConcatDataset(test_ds_list)
    print(f"[Dataset] Total test samples: {len(test_ds)}")

    collator = PadCollator(pad_id=tok.pad_token_id)

    # -------- Model + SplitEmbedding --------
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    
    old_vocab_size = base_model.get_input_embeddings().weight.size(0)
    new_vocab_size = len(tok)
    print(f"[Vocab] old={old_vocab_size}, new={new_vocab_size}")
    if new_vocab_size < old_vocab_size:
        raise ValueError("New tokenizer vocab size must be >= original vocab size")
    elif new_vocab_size > old_vocab_size:
        # 安装 SplitEmbedding + SplitLMHead
        base_model.resize_token_embeddings(new_vocab_size)
        if hasattr(base_model, "config"):
            base_model.config.vocab_size = new_vocab_size
    else:
        old_vocab_size = args.original_vocab_size
        split_model = base_model

    # -------- 冻结策略：只训顶层 + 新增 embedding --------
    freeze_for_stage0_partial(split_model, train_last_n_layers=args.train_last_n_layers)

    # -------- Optimizer（带新表单独 param group）--------
    split_optimizer = build_standard_optimizer(
        split_model,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # 仅做日志用：估一个 total steps & warmup steps
    steps_per_epoch = max(1, len(train_ds) // (args.batch_size * max(args.grad_accum, 1)))
    total_train_steps = steps_per_epoch * args.epochs
    warmup_steps = int(args.warmup_ratio * total_train_steps)
    print(f"[TrainStats] epochs={args.epochs}, steps/epoch≈{steps_per_epoch}, "
            f"total_steps≈{total_train_steps}, warmup_steps≈{warmup_steps}")

    # -------- HF TrainingArguments --------
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        bf16=True,
        logging_dir=args.log_dir,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_strategy="no" if test_ds is None else "steps",
        eval_steps=args.save_steps,
        deepspeed=args.deepspeed_path, # 和 step1 一致
        lr_scheduler_type="linear",
        warmup_ratio=args.warmup_ratio,
    )

    # -------- Trainer --------
    trainer = Trainer(
        model=split_model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        data_collator=collator,
        optimizers=(split_optimizer, None),  # optimizer 用 build_optimizer_for_split，scheduler 交给 Trainer
        tokenizer=tok,
    )

    # gradient checkpointing（参考 step1）
    split_model.gradient_checkpointing_enable()

    # -------- Run --------
    trainer.train()
    trainer.save_model(os.path.join(args.output_dir, "final_model"))
    tok.save_pretrained(os.path.join(args.output_dir, "final_tok"))

    print("[Stage0] Training finished.")

    if test_ds is not None:
        metrics = trainer.evaluate()
        if "eval_loss" in metrics:
            ppl = math.exp(metrics["eval_loss"])
            print(f"[Eval] loss={metrics['eval_loss']:.4f} | ppl={ppl:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # 基础路径
    parser.add_argument("--tokenizer_dir", type=str, default="tokenizer/aggregated_tokenizer")
    parser.add_argument("--model_path", type=str, default="/data2/zengyu/models/Llama-2-7B-hf")
    parser.add_argument("--train_dir", type=str, default="data/step0_pretrain/train")
    parser.add_argument("--test_dir", type=str, default="data/step0_pretrain/test")
    # 训练超参数
    parser.add_argument("--output_dir", type=str, default="checkpoint/step0_pretrain")
    parser.add_argument("--log_dir", type=str, default="logs/step0_pretrain")
    parser.add_argument("--original_vocab_size", type=int, default=32000)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--save_steps", type=int, default=1000)
    parser.add_argument("--logging_steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)

    # 部分解冻控制
    parser.add_argument("--train_last_n_layers", type=int, default=4,
                        help="Stage0 只训练 Transformer 顶层的层数（再加上新增 embedding）")

    # DeepSpeed
    parser.add_argument("--deepspeed_path", type=str, default="config/deepspeed.json")
    parser.add_argument("--local_rank", type=int, default=-1,
                        help="provided by deepspeed/torchrun")

    # Namespace / SMILES 边界（和 step1 保持一致）
    parser.add_argument("--chem_prefix", type=str, default=DEFAULT_PREFIX)
    parser.add_argument("--chem_suffix", type=str, default=DEFAULT_SUFFIX)
    parser.add_argument("--smiles_start", type=str, default=DEFAULT_SMILES_START)
    parser.add_argument("--smiles_end", type=str, default=DEFAULT_SMILES_END)
    parser.add_argument("--smiles_regex", type=str, default=DEFAULT_SMILES_REGEX)

    args = parser.parse_args()
    main(args)
