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
from transformers.modeling_utils import load_sharded_checkpoint

from tokenizer.aggregated_tokenizer import SmilesAwareTokenizer
from utils.model_utils import SplitEmbedding, install_split_embeddings

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer_dir", type=str, default="tokenizer/aggregated_tokenizer")
    parser.add_argument("--base_dir", type=str, default="/data2/zengyu/models/Llama-2-7B-hf")
    parser.add_argument("--finetuned_dir", type=str, default="checkpoint/step1_sft")
    parser.add_argument("--output_dir", type=str, default="checkpoint/step1_sft_merged")
    args = parser.parse_args()

    # 2. 先加载 tokenizer（带新 vocab）
    tokenizer = SmilesAwareTokenizer.from_pretrained(args.tokenizer_dir, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.add_special_tokens({"pad_token": "<PAD>"})
    new_vocab_size = len(tokenizer)
    old_vocab_size = 32000  # 你原始 Llama 的 vocab_size

    # 3. 先构造一个“干净的 base LLaMA”
    model = AutoModelForCausalLM.from_pretrained(
        args.base_dir,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )

    # 4. 按训练时一样，装上 SplitEmbedding + SplitLMHead
    model = install_split_embeddings(
        model,
        tokenizer_len=new_vocab_size,
        original_vocab_size=old_vocab_size,
    )

    load_sharded_checkpoint(model, args.finetuned_dir)
    # 6. 正常用
    model.to("cuda").eval()

    print("Merging SplitEmbedding into a single nn.Embedding...")

    # 5) 取出当前的 SplitEmbedding（就是你上面的那个类）
    split_emb = model.get_input_embeddings()
    assert isinstance(split_emb, SplitEmbedding), f"expected SplitEmbedding, got {type(split_emb)}"

    old_W = split_emb.old_emb.weight.data      # [V_old, C]
    new_W = split_emb.new_emb.weight.data      # [V_new - V_old, C]
    merged_W = torch.cat([old_W, new_W], dim=0)  # [V_total, C]

    V_total, C = merged_W.shape
    device = merged_W.device
    dtype = merged_W.dtype

    print("merged embedding shape:", merged_W.shape)

    # 6) 创建标准的 nn.Embedding，并把权重拷进去
    new_in_emb = nn.Embedding(V_total, C, device=device, dtype=dtype)
    new_in_emb.weight.data.copy_(merged_W)
    model.set_input_embeddings(new_in_emb)

    print("Replacing lm_head with a standard Linear...")

    # 7) 创建标准的 lm_head（LLaMA 默认 bias=False）
    new_lm_head = nn.Linear(C, V_total, bias=False, device=device, dtype=dtype)
    # 这里选择让 lm_head 初始权重 = embedding 权重的转置（保持和之前行为最接近）
    new_lm_head.weight.data.copy_(merged_W)

    model.lm_head = new_lm_head

    # 8) 更新 config
    model.config.vocab_size = V_total
    # 保持原来的 tie_word_embeddings 配置（你的 config 里是 false）
    # 如果你想显式关闭 tie：
    model.config.tie_word_embeddings = False

    # 9) 最终保存为“完全标准”的 HF 模型
    print("Saving merged model to:", args.output_dir)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print("Done.")



