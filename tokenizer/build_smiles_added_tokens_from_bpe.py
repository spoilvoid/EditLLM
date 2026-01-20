#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
从 SMILES BPE 结果构建 <smi:...> 形式的 added_tokens.json

支持两种输入：
1）单文件 BPE json（如：smiles_bpe.json，来自 Tokenizer.save()）
2）CharBPETokenizer 保存的目录，包含 vocab.json + merges.txt

同时会：
- 自动添加 <SMILES> / </SMILES> 两个 special token
- 自动去掉 vocab 中 token 的 </w> 后缀（end_of_word_suffix）
"""

import os
import json
import argparse
from typing import List, Dict, Optional

try:
    # 如果你有安装 tokenizers，可以用来直接读单文件 BPE json
    from tokenizers import Tokenizer as HFTokenizer
except ImportError:
    HFTokenizer = None


def _load_bpe_tokens_from_json(json_path: str) -> List[str]:
    """
    读取单文件 BPE json（Tokenizer.save 保存的格式），返回 vocab 中的 token 列表
    """
    if HFTokenizer is not None:
        tok = HFTokenizer.from_file(json_path)
        vocab = tok.get_vocab()
        tokens = list(vocab.keys())
        print(f"[load_bpe] Loaded {len(tokens)} tokens from BPE json: {json_path}")
        return tokens

    # 兜底：不用 Tokenizer.from_file，而是直接读 json
    with open(json_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    model = cfg.get("model", {})
    vocab = model.get("vocab", {})
    tokens = list(vocab.keys())
    print(f"[load_bpe] Loaded {len(tokens)} tokens from raw json: {json_path}")
    return tokens


def _load_bpe_tokens_from_char_bpe_dir(bpe_dir: str) -> List[str]:
    """
    从 CharBPETokenizer 保存的目录读取 vocab.json + merges.txt
    这里只需要 vocab.json 的 token 列表，merges.txt 不直接用，
    但可以检查一下是否存在帮助排错。
    """
    vocab_path = os.path.join(bpe_dir, "vocab.json")
    merges_path = os.path.join(bpe_dir, "merges.txt")

    if not os.path.isfile(vocab_path):
        raise FileNotFoundError(f"vocab.json not found in dir: {bpe_dir}")
    if not os.path.isfile(merges_path):
        print(f"[load_bpe] Warning: merges.txt not found in {bpe_dir}, "
              f"but we only need vocab.json for added tokens generation.")

    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    tokens = list(vocab.keys())
    print(f"[load_bpe] Loaded {len(tokens)} tokens from CharBPE vocab.json in {bpe_dir}")
    return tokens


def build_added_tokens_from_smiles_bpe(
    out_json_path: str,
    bpe_json_path: Optional[str] = None,
    char_bpe_dir: Optional[str] = None,
    include_smiles_tags: bool = True,
    ns_prefix: str = "<smi:",
    ns_suffix: str = ">",
) -> None:
    """
    基于 SMILES BPE vocab 构建 HuggingFace 风格的 added_tokens.json

    参数：
    - out_json_path: 输出的 added_tokens.json 路径
    - bpe_json_path: 单文件 BPE json（Tokenizer.save 保存）
    - char_bpe_dir: CharBPETokenizer 保存的目录（含 vocab.json + merges.txt）
    - include_smiles_tags: 是否添加 <SMILES> / </SMILES> 两个 special token
    - ns_prefix/ns_suffix: <smi:...> 的前后缀
    """

    if bpe_json_path is None and char_bpe_dir is None:
        raise ValueError("You must provide either bpe_json_path or char_bpe_dir.")

    if bpe_json_path is not None and char_bpe_dir is not None:
        raise ValueError("Provide only one of bpe_json_path or char_bpe_dir, not both.")

    # 1. 读取 BPE vocab 的所有 token
    if bpe_json_path is not None:
        tokens = _load_bpe_tokens_from_json(bpe_json_path)
    else:
        tokens = _load_bpe_tokens_from_char_bpe_dir(char_bpe_dir)

    added_tokens: List[Dict] = []

    # 2. 先添加 <SMILES> / </SMILES> 作为 special token（包裹 span）
    if include_smiles_tags:
        added_tokens.append({
            "id": None,
            "content": "<SMILES>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        })
        added_tokens.append({
            "id": None,
            "content": "</SMILES>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        })

    seen_contents = set()

    # 3. 把每个 BPE token 映射为 <smi:XXX>
    for tok in tokens:
        # 跳过 BPE 自己的 UNK
        if tok in ("[UNK]", "<unk>"):
            continue

        # 处理 end_of_word_suffix: </w>
        clean = tok
        if clean.endswith("</w>"):
            clean = clean[:-4]  # 去掉末尾 </w>

        # 防御性处理：strip 空白
        clean = clean.strip()

        if not clean:
            continue

        # 防止把带尖括号的 token 再包裹一层（理论上 SMILES 不应该有这些）
        if "<" in clean or ">" in clean:
            continue

        content = f"{ns_prefix}{clean}{ns_suffix}"

        # 去重，避免重复
        if content in seen_contents:
            continue
        seen_contents.add(content)

        added_tokens.append({
            "id": None,
            "content": content,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": False,
        })

    # 4. 写出为 added_tokens.json
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(added_tokens, f, ensure_ascii=False, indent=2)

    print(f"[build_added_tokens] Wrote {len(added_tokens)} added tokens to {out_json_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Build <smi:...> added tokens from SMILES BPE vocab"
    )
    parser.add_argument(
        "--out_json",
        type=str,
        default="smiles_added_tokens_bpe.json",
        help="Output added_tokens json path",
    )
    parser.add_argument(
        "--bpe_json",
        type=str,
        default=None,
        help="Path to single-file BPE json (e.g. smiles_bpe.json)",
    )
    parser.add_argument(
        "--char_bpe_dir",
        type=str,
        default="smiles_char_bpe",
        help="Dir containing vocab.json + merges.txt from CharBPETokenizer.save_model",
    )
    parser.add_argument(
        "--no_smiles_tags",
        action="store_true",
        help="If set, do NOT add <SMILES> and </SMILES> special tokens",
    )
    parser.add_argument(
        "--ns_prefix",
        type=str,
        default="<smi:",
        help="Namespace prefix for SMILES tokens, default '<smi:'",
    )
    parser.add_argument(
        "--ns_suffix",
        type=str,
        default=">",
        help="Namespace suffix for SMILES tokens, default '>'",
    )

    args = parser.parse_args()

    build_added_tokens_from_smiles_bpe(
        out_json_path=args.out_json,
        bpe_json_path=args.bpe_json,
        char_bpe_dir=args.char_bpe_dir,
        include_smiles_tags=not args.no_smiles_tags,
        ns_prefix=args.ns_prefix,
        ns_suffix=args.ns_suffix,
    )


if __name__ == "__main__":
    main()
