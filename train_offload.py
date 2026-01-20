# train.py
# -*- coding: utf-8 -*-
"""
DeepSpeed-ready training script (no LoRA).

Features
--------
- Full-parameter SFT by default; add --freeze_backbone to shrink memory.
- Only chemistry namespace tokens (<smi:...>) and boundary tokens
  (<SMILES>, </SMILES>) receive gradients in embedding matrices (see model.py).
- Namespace/Boundary/Regex configurable via CLI.
- Accepts --local_rank (injected by DeepSpeed/torchrun).
- Custom ChemTrainer that creates param-group optimizer (embeddings vs backbone),
  DeepSpeed wraps it internally. DO NOT put optimizer/scheduler blocks in ds_config.
- Self-contained: SMILES rewrite/masking utils are included here.

Data format (JSONL)
-------------------
{"task":"caption","smiles":"CC(=O)O","text":"Acetic acid ..."}
{"task":"gen","text":"Generate ...","smiles":"CC(=O)O"}
"""

import os, json, argparse, re
from dataclasses import dataclass
from typing import List, Dict
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, Trainer, TrainingArguments
from model import ChemUniModel

# -------------------------
# Defaults & utilities (self-contained)
# -------------------------
DEFAULT_PREFIX = "<smi:"
DEFAULT_SUFFIX = ">"
DEFAULT_SMILES_START = "<SMILES>"
DEFAULT_SMILES_END   = "</SMILES>"
DEFAULT_SMILES_REGEX = r"\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9]"

def _token_pat(regex: str) -> re.Pattern:
    return re.compile("(" + regex + r"|.)")

def rewrite_smiles_spans(text: str,
                         prefix: str = DEFAULT_PREFIX,
                         suffix: str = DEFAULT_SUFFIX,
                         smiles_start: str = DEFAULT_SMILES_START,
                         smiles_end: str = DEFAULT_SMILES_END,
                         regex: str = DEFAULT_SMILES_REGEX) -> str:
    """Convert <SMILES>...</SMILES> inner tokens into <smi:tok>... sequence (no spaces)."""
    span_pat = re.compile(re.escape(smiles_start) + r"(.*?)" + re.escape(smiles_end), re.DOTALL)
    tok_pat = _token_pat(regex)
    def repl(m):
        inner = m.group(1)
        toks = [t for t in tok_pat.findall(inner) if t != ""]
        return f"{smiles_start}" + "".join(f"{prefix}{t}{suffix}" for t in toks) + f"{smiles_end}"
    return span_pat.sub(repl, text)

def _tok(tokenizer: AutoTokenizer, s: str) -> List[int]:
    return tokenizer(s, add_special_tokens=False)["input_ids"]

def mask_labels_caption(tokenizer: AutoTokenizer,
                        prompt_text: str,
                        full_ids: List[int]) -> List[int]:
    """Only answer segment (after prompt) contributes to loss."""
    n_prompt = len(_tok(tokenizer, prompt_text))
    labels = full_ids[:]
    labels[:n_prompt] = [-100] * n_prompt
    return labels

def mask_labels_gen(tokenizer: AutoTokenizer,
                    prompt_text: str,
                    full_ids: List[int],
                    smiles_start_id: int,
                    smiles_end_id: int) -> List[int]:
    """Only tokens inside <SMILES>...</SMILES> (exclude boundaries) contribute to loss."""
    ids = full_ids[:]
    labels = [-100] * len(ids)
    n_prompt = len(_tok(tokenizer, prompt_text))
    try:
        ans_ids = ids[n_prompt:]
        st_rel = ans_ids.index(smiles_start_id)
        ed_rel = ans_ids.index(smiles_end_id, st_rel + 1)
        st = n_prompt + st_rel + 1
        ed = n_prompt + ed_rel
        for i in range(st, ed):
            labels[i] = ids[i]
    except ValueError:
        # span not found: no loss on answer
        pass
    return labels

# -------------------------
# Prompts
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
    JSONL rows:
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
            "Tokenizer must contain <SMILES> and </SMILES> as standalone tokens."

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
# Custom Trainer: build optimizer param groups (DeepSpeed wraps it)
# -------------------------
class ChemTrainer(Trainer):
    def create_optimizer(self):
        if self.optimizer is not None:
            return

        # Get underlying HF model from our wrapper
        core = getattr(self.model, "_core", getattr(self.model, "model", self.model))

        in_emb = core.get_input_embeddings()
        out_emb = core.get_output_embeddings() or in_emb

        emb_ids = {id(in_emb.weight)}
        if out_emb is not in_emb:
            emb_ids.add(id(out_emb.weight))

        emb_params, backbone_params = [], []
        for p in core.parameters():
            if not p.requires_grad:
                continue
            (emb_params if id(p) in emb_ids else backbone_params).append(p)

        wd = self.args.weight_decay
        lr_bb = self.args.learning_rate
        lr_emb = getattr(self, "lr_embeddings", lr_bb)

        optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args)
        groups = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": lr_bb, "weight_decay": wd})
        if emb_params:
            groups.append({"params": emb_params, "lr": lr_emb, "weight_decay": 0.0})
        self.optimizer = optimizer_cls(groups, **optimizer_kwargs)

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
    ap.add_argument("--max_len", type=int, default=768)  # lower default for OOM safety

    ap.add_argument("--lr_backbone", type=float, default=5e-6)
    ap.add_argument("--lr_embeddings", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)

    ap.add_argument("--ds_config", type=str, default=None)
    ap.add_argument("--local_rank", type=int, default=-1, help="provided by deepspeed/torchrun")

    # Namespace/boundaries/regex
    ap.add_argument("--chem_prefix", type=str, default=DEFAULT_PREFIX)
    ap.add_argument("--chem_suffix", type=str, default=DEFAULT_SUFFIX)
    ap.add_argument("--smiles_start", type=str, default=DEFAULT_SMILES_START)
    ap.add_argument("--smiles_end", type=str, default=DEFAULT_SMILES_END)
    ap.add_argument("--smiles_regex", type=str, default=DEFAULT_SMILES_REGEX)

    # Memory-saving toggles
    ap.add_argument("--freeze_backbone", action="store_true")
    ap.add_argument("--load_in_8bit", action="store_true")
    ap.add_argument("--load_in_4bit", action="store_true")

    # Optional eval control
    ap.add_argument("--evaluation_strategy", type=str, default="no", choices=["no", "steps", "epoch"])
    ap.add_argument("--eval_steps", type=int, default=200)

    # tolerate extra args injected by launchers
    args, _ = ap.parse_known_args()

    # Small stability tweaks
    torch.backends.cuda.matmul.allow_tf32 = True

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

    # Model (device_map=None for DeepSpeed control)
    amp_major = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
    use_bf16 = amp_major >= 8
    model = ChemUniModel(
        args.base_model, tok,
        chem_prefix=args.chem_prefix, chem_suffix=args.chem_suffix,
        boundary_tokens=(args.smiles_start, args.smiles_end),
        torch_dtype=(torch.bfloat16 if use_bf16 else torch.float16),
        device_map=None,
        freeze_backbone=args.freeze_backbone,
        load_in_8bit=args.load_in_8bit,
        load_in_4bit=args.load_in_4bit
    )

    # TrainingArguments (DeepSpeed path provided here)
    targs = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr_backbone,     # backbone LR; embedding LR set on Trainer
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        num_train_epochs=args.epochs,
        logging_steps=10,
        evaluation_strategy=args.evaluation_strategy,
        eval_steps=args.eval_steps if args.evaluation_strategy == "steps" else None,
        save_steps=200,
        save_total_limit=2,
        gradient_checkpointing=True,
        bf16=use_bf16,
        deepspeed=args.ds_config,           # give DS config path here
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
    # supply embedding LR to custom optimizer builder
    trainer.lr_embeddings = args.lr_embeddings

    trainer.train()
    trainer.save_model(os.path.join(args.output_dir, "final"))
    tok.save_pretrained(os.path.join(args.output_dir, "final_tok"))

if __name__ == "__main__":
    main()
