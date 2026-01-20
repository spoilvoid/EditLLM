# train.py
# -*- coding: utf-8 -*-
"""
DeepSpeed-ready train script (no LoRA).

- Full-parameter SFT while only chemistry embedding rows are trainable (model.py).
- Namespace & boundary tokens are configurable via CLI (and utils.py defaults).
- DeepSpeed config is passed via --ds_config (a JSON path).
- Uses a tiny JSONL format for data (caption/gen).

Typical single-GPU launch:
  export TOKENIZERS_PARALLELISM=false
  export CUDA_VISIBLE_DEVICES=0
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  MASTER_PORT=$(shuf -n 1 -i 10000-65535)
  deepspeed --include localhost:0 \
    --master_addr 127.0.0.1 --master_port $MASTER_PORT \
    train.py \
      --tokenizer_dir /path/to/merged_tokenizer \
      --base_model    /path/to/Llama-2-7B-hf \
      --train_jsonl   /path/to/sample_train.jsonl \
      --eval_jsonl    /path/to/sample_eval.jsonl  \
      --output_dir    ./checkpoint \
      --epochs 1 \
      --batch_size 1 \
      --grad_accum 16 \
      --max_len 1024 \
      --lr_backbone 5e-6 \
      --lr_embeddings 2e-4 \
      --chem_prefix "<smi:" --chem_suffix ">" \
      --smiles_start "<SMILES>" --smiles_end "</SMILES>" \
      --smiles_regex "\\[[^\\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\\(|\\)|\\.|=|#|-|\\+|\\\\|\\/|:|~|@|\\?|>|\\*|\\$|\\%[0-9]{2}|[0-9]" \
      --ds_config /path/to/ds_config.json
"""

import os, json, argparse
from dataclasses import dataclass
from typing import List, Dict
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, Trainer, TrainingArguments

from model import ChemUniModel
from utils import (
    rewrite_smiles_spans,
    mask_labels_caption, mask_labels_gen,
    DEFAULT_PREFIX, DEFAULT_SUFFIX, DEFAULT_SMILES_START, DEFAULT_SMILES_END,
    DEFAULT_SMILES_REGEX
)

# -------------------------
# Prompt templates
# -------------------------
SYS_PROMPT = "You are ChemLLM. Follow the instruction precisely.\n"

def build_prompt_caption(smiles: str) -> str:
    return (
        f"{SYS_PROMPT}"
        f"### Instruction:\nDescribe the following molecule.\n"
        f"### Molecule:\n<SMILES>{smiles}</SMILES>\n"
        f"### Answer:\n"
    )

def build_prompt_gen(text: str) -> str:
    return (
        f"{SYS_PROMPT}"
        f"### Instruction:\n{text.strip()}\n"
        f"### Answer (return SMILES inside tags):\n"
    )

# -------------------------
# Dataset
# -------------------------
class UniDataset(Dataset):
    """
    JSONL rows of:
      {"task":"caption","smiles":"CC(=O)O","text":"Acetic acid ..."}
      {"task":"gen","text":"Generate ...","smiles":"CC(=O)O"}
    """
    def __init__(self,
                 path: str,
                 tokenizer: AutoTokenizer,
                 max_len: int,
                 chem_prefix: str,
                 chem_suffix: str,
                 smiles_start: str,
                 smiles_end: str,
                 regex: str):
        super().__init__()
        self.rows = [json.loads(l) for l in open(path, "r", encoding="utf-8") if l.strip()]
        self.tok = tokenizer
        self.max_len = max_len
        self.chem_prefix = chem_prefix
        self.chem_suffix = chem_suffix
        self.smiles_start = smiles_start
        self.smiles_end = smiles_end
        self.regex = regex

        self.id_smiles_b = self.tok.convert_tokens_to_ids(self.smiles_start)
        self.id_smiles_e = self.tok.convert_tokens_to_ids(self.smiles_end)
        assert self.id_smiles_b != self.tok.unk_token_id and self.id_smiles_e != self.tok.unk_token_id, \
            "Tokenizer must contain <SMILES> and </SMILES> as real tokens."

    def __len__(self): return len(self.rows)

    def __getitem__(self, idx: int) -> Dict:
        item = self.rows[idx]
        if item["task"] == "caption":
            prompt = build_prompt_caption(item["smiles"])
            target = item["text"].strip()
        elif item["task"] == "gen":
            prompt = build_prompt_gen(item["text"])
            target = f"{self.smiles_start}{item['smiles']}{self.smiles_end}"
        else:
            raise ValueError(f"Unknown task: {item['task']}")

        # Rewrite BEFORE tokenization using configurable namespace/boundaries
        full_text = rewrite_smiles_spans(
            prompt + target,
            prefix=self.chem_prefix, suffix=self.chem_suffix,
            smiles_start=self.smiles_start, smiles_end=self.smiles_end,
            regex=self.regex
        )
        enc = self.tok(full_text, truncation=True, max_length=self.max_len)

        # Build labels with -100 masking
        rewritten_prompt = rewrite_smiles_spans(
            prompt,
            prefix=self.chem_prefix, suffix=self.chem_suffix,
            smiles_start=self.smiles_start, smiles_end=self.smiles_end,
            regex=self.regex
        )
        if item["task"] == "caption":
            labels = mask_labels_caption(self.tok, rewritten_prompt, enc["input_ids"])
        else:
            labels = mask_labels_gen(self.tok, rewritten_prompt, enc["input_ids"],
                                     smiles_start_id=self.id_smiles_b, smiles_end_id=self.id_smiles_e)

        enc["labels"] = labels
        return enc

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
class ChemTrainer(Trainer):
    """Override create_optimizer to assign different LR to embeddings vs backbone."""
    def create_optimizer(self):
        if self.optimizer is not None:
            return

        # Underlying HF model (ChemUniModel wraps it at .model)
        core = getattr(self.model, "_core", getattr(self.model, "model", self.model))

        in_emb = core.get_input_embeddings()
        out_emb = core.get_output_embeddings() or in_emb

        emb_params = [in_emb.weight]
        if out_emb is not in_emb:
            emb_params.append(out_emb.weight)
        emb_param_ids = {id(p) for p in emb_params}

        backbone_params = [p for p in core.parameters() if id(p) not in emb_param_ids]

        # From TrainingArguments (HF expects base LR here)
        wd = self.args.weight_decay
        lr_bb = self.args.learning_rate
        # lr for embeddings is provided after construction: trainer.lr_embeddings
        lr_emb = getattr(self, "lr_embeddings", lr_bb)

        optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args)
        self.optimizer = optimizer_cls(
            [
                {"params": backbone_params, "lr": lr_bb, "weight_decay": wd},
                {"params": emb_params,     "lr": lr_emb, "weight_decay": 0.0},
            ],
            **optimizer_kwargs
        )
        # DeepSpeed/FSDP will wrap this optimizer afterwards

# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer_dir", type=str, required=True)
    ap.add_argument("--base_model", type=str, required=True)
    ap.add_argument("--train_jsonl", type=str, required=True)
    ap.add_argument("--eval_jsonl", type=str, required=True)
    ap.add_argument("--output_dir", type=str, required=True)

    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=1024)

    ap.add_argument("--lr_backbone", type=float, default=1e-5)
    ap.add_argument("--lr_embeddings", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)

    ap.add_argument("--ds_config", type=str, default=None)
    # add local_rank to avoid DS argparse error
    ap.add_argument("--local_rank", type=int, default=-1, help="provided by deepspeed/torchrun")

    # Configurable namespace/boundaries/regex
    ap.add_argument("--chem_prefix", type=str, default=DEFAULT_PREFIX)
    ap.add_argument("--chem_suffix", type=str, default=DEFAULT_SUFFIX)
    ap.add_argument("--smiles_start", type=str, default=DEFAULT_SMILES_START)
    ap.add_argument("--smiles_end", type=str, default=DEFAULT_SMILES_END)
    ap.add_argument("--smiles_regex", type=str, default=DEFAULT_SMILES_REGEX)

    # be tolerant to extra args injected by launchers
    args, _ = ap.parse_known_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir, use_fast=True)
    if tok.pad_token is None:
        tok.add_special_tokens({"pad_token": "<PAD>"})

    # Datasets
    train_ds = UniDataset(args.train_jsonl, tok, args.max_len,
                          args.chem_prefix, args.chem_suffix,
                          args.smiles_start, args.smiles_end, args.smiles_regex)
    eval_ds  = UniDataset(args.eval_jsonl, tok, args.max_len,
                          args.chem_prefix, args.chem_suffix,
                          args.smiles_start, args.smiles_end, args.smiles_regex)
    collator = PadCollator(pad_id=tok.pad_token_id)

    # Model (device_map=None for DeepSpeed control). bf16 if Ampere+.
    use_bf16 = torch.cuda.get_device_capability()[0] >= 8
    model = ChemUniModel(
        args.base_model, tok,
        chem_prefix=args.chem_prefix, chem_suffix=args.chem_suffix,
        boundary_tokens=(args.smiles_start, args.smiles_end),
        torch_dtype=(torch.bfloat16 if use_bf16 else torch.float16),
        device_map=None
    )

    # HF TrainingArguments; pass ds_config path; do NOT pass optimizers=...
    targs = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr_backbone,          # backbone LR; embeddings LR set on trainer below
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        num_train_epochs=args.epochs,
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=200,
        save_steps=200,
        save_total_limit=2,
        gradient_checkpointing=True,
        bf16=use_bf16,
        deepspeed=args.ds_config,                # <- give DS config path here
        report_to=[],
        weight_decay=args.weight_decay,
    )

    trainer = ChemTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
        tokenizer=tok,
    )
    # provide embedding LR to our custom optimizer builder
    trainer.lr_embeddings = args.lr_embeddings

    trainer.train()
    trainer.save_model(os.path.join(args.output_dir, "final"))
    tok.save_pretrained(os.path.join(args.output_dir, "final_tok"))

if __name__ == "__main__":
    main()
