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
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from tokenizer.aggregated_tokenizer import SmilesAwareTokenizer


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer_dir", type=str, default="tokenizer/aggregated_tokenizer")
    parser.add_argument("--base_dir", type=str, default="/data2/zengyu/models/Llama-2-7B-hf")
    parser.add_argument("--lora_dir", type=str, default="checkpoint/step1_sft")
    parser.add_argument("--output_dir", type=str, default="checkpoint/step1_sft_merged")
    args = parser.parse_args()

    tokenizer = SmilesAwareTokenizer.from_pretrained(args.tokenizer_dir, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.add_special_tokens({"pad_token": "<PAD>"})
        
    base = AutoModelForCausalLM.from_pretrained(
        args.base_dir,
        torch_dtype=torch.float16,   # 或 bfloat16
        device_map="cpu"             # 合并时用 cpu 更稳，但慢；也可以 "auto"
    )

    peft = PeftModel.from_pretrained(base, args.lora_dir)
    merged = peft.merge_and_unload()   # 关键：把 LoRA 写进 base 权重并移除 adapter

    merged.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("Saved merged model to:", args.output_dir)