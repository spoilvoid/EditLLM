# train.py
# -*- coding: utf-8 -*-
"""
DeepSpeed-ready train script (no LoRA).

- Full-parameter SFT while only chemistry embedding rows are trainable (model.py).
- Namespace & boundary tokens are configurable via CLI (and utils.py defaults).
- DeepSpeed config is passed via --ds_config (a JSON path).
- Uses a tiny JSONL format for data (caption/gen).

"""

import os
import sys
import json
import math
import argparse
import random
import re
import numpy as np
from dataclasses import dataclass
from typing import List, Dict

import torch
from torch.utils.data import ConcatDataset, DataLoader
from transformers import AutoModelForCausalLM
from transformers import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
from transformers import Trainer, TrainingArguments

import pandas as pd

from tokenizer.aggregated_tokenizer import SmilesAwareTokenizer
from dataset.step1_sft_dataset import SFTEvalDataset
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
# Main
# -------------------------
def main(args):
    seed_all(args.seed)
    # Tokenizer
    tok = SmilesAwareTokenizer.from_pretrained(args.tokenizer_dir, use_fast=True)
    if tok.pad_token_id is None:
        tok.add_special_tokens({"pad_token": "<PAD>"})

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    device = torch.device('cuda' if torch.cuda.is_available() else "cpu") 
    base_model.to(device)
    base_model.eval()


    prompt = "<s><SMILES>"

    outs = []
    n_done = 0
    while n_done < args.n_samples:
        cur_bs = min(args.batch_size, args.n_samples - n_done)
        inputs = tok.encode([prompt] * cur_bs, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            gen = base_model.generate(
                **inputs,
                do_sample=True,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
                eos_token_id=[tok.eos_token_id, tok.smiles_end_id],
            )
        
        for gen_id in gen:
            # print([tok.bos_token_id, tok.smiles_start_id] + gen_id.tolist())
            gen_text = tok.decode([tok.bos_token_id, tok.smiles_start_id] + gen_id.tolist(), skip_special_tokens=False)
            if "</SMILES>" in gen_text:
                smi = gen_text.split("</SMILES>")[0].replace("<s><SMILES>", "").strip()
                print(smi)
                outs.append(smi)
                n_done += 1
        print(f"Generated {n_done} / {args.n_samples}", file=sys.stderr)

    df = pd.DataFrame({"generated_smiles": outs})
    os.makedirs(args.output_dir, exist_ok=True)
    df.to_csv(os.path.join(args.output_dir, "generated_smiles.csv"), index=False)  # , index=False



if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--tokenizer_dir", type=str, default="tokenizer/aggregated_tokenizer")
    parser.add_argument("--model_path", type=str, default="/data2/zengyu/models/Llama-2-7B-hf")
    parser.add_argument("--output_dir", type=str, default="checkpoint/step1_sft")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--max_len", type=int, default=1024)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--top_k", type=int, default=100)
    parser.add_argument("--n_samples", type=int, default=1000)
    parser.add_argument("--max_new_tokens", type=int, default=256)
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
