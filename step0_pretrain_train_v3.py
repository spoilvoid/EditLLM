# step0_pretrain_train_v3.py
# -*- coding: utf-8 -*-
"""
Stage0 / Stage0.5: 自回归预训练

在你原来的 Stage0（SMILES-only）代码基础上做了两件事：
1) 明确返回 labels（避免 collator 依赖 tokenizer 的“隐式 labels”）
2) 可选启用 Stage0.5：SMILES + PubMed abstracts 混合，并使用 packing 提升 token 利用率
   - TEXT 不加任何 <TEXT> 标签（完全按原始文本训练）
   - 通过 token-budget ratio 控制 SMILES:TEXT 的占比（默认 0.6:0.4）
   - 训练时建议使用 --max_steps（IterableDataset 无限流）

其余：SplitEmbedding/SplitLMHead、冻结策略、DeepSpeed 参数保持与你 step0 版本一致。
"""

import os
import argparse
from dataclasses import dataclass
from typing import List, Dict

import torch
from torch.utils.data import ConcatDataset, IterableDataset
from transformers import (
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    set_seed,
)

from tokenizer.aggregated_tokenizer import SmilesAwareTokenizer
from dataset.step0_pretrain_dataset_v3 import SmilesDataset, TextDataset, PackedMixIterableDataset
from utils.smiles_utils import (
    DEFAULT_PREFIX, DEFAULT_SUFFIX,
    DEFAULT_SMILES_START, DEFAULT_SMILES_END,
    DEFAULT_SMILES_REGEX,
    DEFAULT_START, DEFAULT_END,
)
from utils.model_utils import (
    SplitEmbedding,
    install_split_embeddings,
    build_optimizer_for_split,
)


# =========================
# Collator：纯 LM，labels = input_ids（已在 dataset 内做了 copy，这里只 pad）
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
            input_ids.append(x["input_ids"] + [self.pad_id] * pad_n)
            attn.append([1] * n + [0] * pad_n)
            labels.append(x["labels"] + [-100] * pad_n)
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
    for p in model.parameters():
        p.requires_grad = False

    # 解冻新增 token embedding
    in_emb = model.get_input_embeddings()
    if isinstance(in_emb, SplitEmbedding):
        for p in in_emb.new_emb.parameters():
            p.requires_grad = True
    else:
        for p in in_emb.parameters():
            p.requires_grad = True

    # 找 base transformer 模块
    base = getattr(model, "model", None) or getattr(model, "transformer", None)
    if base is None:
        base = model

    # 解冻最后 N 层
    layers = None
    for attr in ["layers", "h", "encoder_layers", "transformer_blocks"]:
        if hasattr(base, attr):
            layers = getattr(base, attr)
            break
    if layers is not None and hasattr(layers, "__len__"):
        n_total = len(layers)
        n_train = min(train_last_n_layers, n_total)
        for i in range(n_total - n_train, n_total):
            for p in layers[i].parameters():
                p.requires_grad = True

    # 解冻最终 norm（如果存在）
    for attr in ["norm", "ln_f", "final_layer_norm"]:
        if hasattr(base, attr):
            for p in getattr(base, attr).parameters():
                p.requires_grad = True

    # 打印可训练参数占比
    total, trainable = 0, 0
    for p in model.parameters():
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
    print(f"[Stage0] params: total={total/1e6:.2f}M, trainable={trainable/1e6:.2f}M ({100.0*trainable/total:.2f}%)")


def _list_data_files(dir_path: str):
    exts = (".csv", ".jsonl", ".txt")
    files = []
    if dir_path and os.path.isdir(dir_path):
        for fn in sorted(os.listdir(dir_path)):
            fp = os.path.join(dir_path, fn)
            if os.path.isfile(fp) and fn.lower().endswith(exts):
                files.append(fp)
    return files


def main(args):
    set_seed(args.seed)

    # -------- Tokenizer --------
    tok = SmilesAwareTokenizer.from_pretrained(args.tokenizer_dir, use_fast=True)
    if tok.pad_token_id is None:
        tok.add_special_tokens({"pad_token": "<PAD>"})
    tok.padding_side = "right"

    # -------- Dataset --------
    smiles_files = _list_data_files(args.train_dir)
    assert len(smiles_files) > 0, "No training files found in train_dir (expect .csv/.jsonl/.txt)"
    text_files = _list_data_files(args.text_train_dir) if args.text_train_dir else []

    if args.text_train_dir:
        assert len(text_files) > 0, "text_train_dir provided but no files found (expect .jsonl/.txt/.csv)"

        # Stage0.5: packed infinite stream
        train_ds = PackedMixIterableDataset(
            smiles_files=smiles_files,
            text_files=text_files,
            tokenizer=tok,
            max_len=args.max_len,
            smiles_start=args.smiles_start,
            smiles_end=args.smiles_end,
            end_token=args.end_token,
            smiles_token_ratio=args.smiles_token_ratio,
            add_eos_between_samples=args.add_eos_between_samples,
            truncate_long_samples=True,
            text_key=args.text_key,
            smiles_key=args.smiles_key,
        )
        assert args.max_steps > 0, "Using PackedMixIterableDataset requires --max_steps > 0"
        is_iterable = True
        print(f"[Dataset] Stage0.5 packed mix: smiles_files={len(smiles_files)}, text_files={len(text_files)}, "
              f"smiles_token_ratio={args.smiles_token_ratio}")
    else:
        # Stage0: SMILES-only map-style datasets + concat
        train_ds_list = []
        for fp in smiles_files:
            ds = SmilesDataset(
                path=fp,
                tokenizer=tok,
                max_len=args.max_len,
                chem_prefix=args.chem_prefix,
                chem_suffix=args.chem_suffix,
                smiles_start=args.smiles_start,
                smiles_end=args.smiles_end,
                regex=args.smiles_regex,
                start_token=args.start_token,
                end_token=args.end_token,
            )
            train_ds_list.append(ds)
            print(f"[Dataset] add {fp}, size={len(ds)}")

        train_ds = ConcatDataset(train_ds_list)
        is_iterable = False
        print(f"[Dataset] Total train samples: {len(train_ds)}")

    # -------- Test dataset（SMILES + optional TEXT mix）--------
    test_ds = None
    eval_parts = []

    # smiles test
    if args.test_dir and os.path.isdir(args.test_dir):
        test_files = _list_data_files(args.test_dir)
        if len(test_files) > 0:
            test_ds_list = []
            for fp in test_files:
                ds = SmilesDataset(
                    path=fp,
                    tokenizer=tok,
                    max_len=args.max_len,
                    chem_prefix=args.chem_prefix,
                    chem_suffix=args.chem_suffix,
                    smiles_start=args.smiles_start,
                    smiles_end=args.smiles_end,
                    regex=args.smiles_regex,
                    start_token=args.start_token,
                    end_token=args.end_token,
                )
                test_ds_list.append(ds)
                print(f"[Dataset] test(smiles) add {fp}, size={len(ds)}")
            eval_parts.append(ConcatDataset(test_ds_list))

    # text test
    if args.text_test_dir and os.path.isdir(args.text_test_dir):
        text_test_files = _list_data_files(args.text_test_dir)
        if len(text_test_files) > 0:
            text_ds_list = []
            for fp in text_test_files:
                ds = TextDataset(
                    path=fp,
                    tokenizer=tok,
                    max_len=args.max_len,
                    text_key=args.text_key,
                )
                text_ds_list.append(ds)
                print(f"[Dataset] test(text) add {fp}, size={len(ds)}")
            eval_parts.append(ConcatDataset(text_ds_list))

    if len(eval_parts) == 1:
        test_ds = eval_parts[0]
    elif len(eval_parts) > 1:
        test_ds = ConcatDataset(eval_parts)
        print(f"[Dataset] Total mixed eval parts: {len(eval_parts)}")
        print(f"[Dataset] Total mixed eval samples: {len(test_ds)}")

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
    assert new_vocab_size >= old_vocab_size, "tokenizer vocab must be >= original vocab size"

    split_model = install_split_embeddings(
        base_model,
        tokenizer_len=new_vocab_size,
        original_vocab_size=old_vocab_size,
    )

    # -------- 冻结策略 --------
    if args.freeze_strategy == "partial":
        freeze_for_stage0_partial(split_model, train_last_n_layers=args.train_last_n_layers)
    elif args.freeze_strategy == "none":
        for p in split_model.parameters():
            p.requires_grad = True
        total = sum(p.numel() for p in split_model.parameters())
        trainable = sum(p.numel() for p in split_model.parameters() if p.requires_grad)
        print(f"[Stage0] freeze_strategy=none: total={total/1e6:.2f}M, trainable={trainable/1e6:.2f}M")
    else:
        raise ValueError(f"Unknown freeze_strategy: {args.freeze_strategy}")

    # -------- Optimizer（带新表单独 param group）--------
    split_optimizer = build_optimizer_for_split(
        split_model,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # 仅做日志用：估一个 total steps & warmup steps
    if is_iterable:
        total_train_steps = args.max_steps
        warmup_steps = int(args.warmup_ratio * total_train_steps)
        print(f"[TrainStats] iterable=True, max_steps={args.max_steps}, warmup_steps≈{warmup_steps}")
    else:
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
        num_train_epochs=args.epochs if not is_iterable else 1,
        max_steps=args.max_steps if is_iterable else -1,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        bf16=True,
        logging_dir=args.log_dir,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_strategy="no" if test_ds is None else "steps",
        eval_steps=args.save_steps,
        deepspeed=args.deepspeed_path,
        dataloader_num_workers=args.dataloader_num_workers,
        remove_unused_columns=False,
        lr_scheduler_type="linear",
        warmup_ratio=args.warmup_ratio,
        accelerator_config={"dispatch_batches": False, "split_batches": False},
    )

    # -------- Trainer --------
    trainer = Trainer(
        model=split_model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        data_collator=collator,
        optimizers=(split_optimizer, None),
        tokenizer=tok,
    )

    # gradient checkpointing（参考 step1）
    if args.grad_checkpoint:
        split_model.gradient_checkpointing_enable()

    # -------- Run --------
    trainer.train()
    trainer.save_model(os.path.join(args.output_dir, "final_model"))
    tok.save_pretrained(os.path.join(args.output_dir, "final_tok"))

    print("[Stage0] Training finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # 基础路径
    parser.add_argument("--tokenizer_dir", type=str, default="tokenizer/aggregated_tokenizer")
    parser.add_argument("--model_path", type=str, default="/data2/zengyu/models/Llama-2-7B-hf")
    parser.add_argument("--train_dir", type=str, default="data/step0_pretrain/train")
    parser.add_argument("--test_dir", type=str, default="data/step0_pretrain/test")
    parser.add_argument("--text_train_dir", type=str, default="",
                        help="(optional) directory for PubMed abstracts jsonl/txt; enables Stage0.5 packed mix")
    parser.add_argument("--text_test_dir", type=str, default="",
                        help="(optional) directory for PubMed abstracts jsonl/txt for evaluation mix")
    # 训练超参数
    parser.add_argument("--output_dir", type=str, default="checkpoint/step0_pretrain")
    parser.add_argument("--log_dir", type=str, default="logs/step0_pretrain")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=0,
                        help="required when using text_train_dir (IterableDataset); set >0 to stop training")

    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--save_steps", type=int, default=1000)
    parser.add_argument("--logging_steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataloader_num_workers", type=int, default=0)
    parser.add_argument("--grad_checkpoint", action="store_true")

    # Stage0.5 mixing controls
    parser.add_argument("--smiles_token_ratio", type=float, default=0.6,
                        help="token-budget ratio for SMILES vs TEXT in packed stream (0~1)")
    parser.add_argument("--add_eos_between_samples", action="store_true",
                        help="insert eos_token_id between packed samples (recommended)")
    parser.set_defaults(add_eos_between_samples=True)

    parser.add_argument("--text_key", type=str, default="text")
    parser.add_argument("--smiles_key", type=str, default="smiles")

    # 冻结策略（默认保持你 step0 的 partial）
    parser.add_argument("--freeze_strategy", type=str, default="partial", choices=["partial", "none"])
    parser.add_argument("--train_last_n_layers", type=int, default=4,
                        help="Stage0 partial: only train last N transformer layers (+ new embedding)")

    # DeepSpeed
    parser.add_argument("--deepspeed_path", type=str, default="config/deepspeed_step0.json")
    parser.add_argument("--local_rank", type=int, default=-1, help="provided by deepspeed/torchrun")

    # Namespace / SMILES 边界（和 step1 保持一致）
    parser.add_argument("--chem_prefix", type=str, default=DEFAULT_PREFIX)
    parser.add_argument("--chem_suffix", type=str, default=DEFAULT_SUFFIX)
    parser.add_argument("--smiles_start", type=str, default=DEFAULT_SMILES_START)
    parser.add_argument("--smiles_end", type=str, default=DEFAULT_SMILES_END)
    parser.add_argument("--smiles_regex", type=str, default=DEFAULT_SMILES_REGEX)

    # 显式暴露 start/end token（保持与你原 dataset 行为一致）
    parser.add_argument("--start_token", type=str, default=DEFAULT_START)
    parser.add_argument("--end_token", type=str, default=DEFAULT_END)

    args = parser.parse_args()
    main(args)
