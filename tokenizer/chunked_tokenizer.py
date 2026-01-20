# -*- coding: utf-8 -*-
"""
aggregated_tokenizer.py  (ALL <smi:...> special; exact REGEX; tokenize API)

# - `load_merged_tokenizer(base_model_or_path, added_tokens_json, save_dir=...)`
#     Loads base tokenizer (e.g., LLaMA), adds tokens from `added_tokens.json`
#     (which includes <SMILES>, </SMILES> specials and <smi:...> chem tokens).

# - `SmilesAwareTokenizer(tokenizer_or_dir, ns_prefix="<smi:", ns_suffix=">")`
#     Rewrites <SMILES> spans into <smi:...> tokens before tokenization;
#     decode removes namespace and tightly concatenates SMILES back.

Inside <SMILES>...</SMILES>, tokens are rewritten to contiguous <smi:...> specials.
"""


import json, os, re
from typing import List, Union
from transformers import AutoTokenizer, AddedToken, PreTrainedTokenizer, PreTrainedTokenizerFast


# Exact regex from your tokeniser
DEFAULT_SMILES_REGEX = r"\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9]"


def load_merged_tokenizer(
    base_model_or_path: str,
    added_tokens_json: str,
    smiles_start: str = "<SMILES>",
    smiles_end: str = "</SMILES>",
    save_dir: str = None,
    ensure_pad: bool = True,
) -> PreTrainedTokenizer:
    tok = AutoTokenizer.from_pretrained(base_model_or_path, use_fast=True)
    if ensure_pad and tok.pad_token is None:
        tok.add_special_tokens({"pad_token": "<PAD>"})
    with open(added_tokens_json, "r", encoding="utf-8") as f:
        records = json.load(f)

    # Treat EVERYTHING in added_tokens_json as special to avoid SP splits
    to_add = []
    existing = set(tok.get_vocab().keys())
    for rec in records:
        content = rec["content"]
        if content in existing:
            continue
        to_add.append(
            AddedToken(
                content=content,
                single_word=rec.get("single_word", False),
                lstrip=rec.get("lstrip", False),
                rstrip=rec.get("rstrip", False),
                normalized=rec.get("normalized", False),
                special=True
            )
        )
    if to_add:
        tok.add_special_tokens({"additional_special_tokens": to_add})

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        tok.save_pretrained(save_dir)
        with open(os.path.join(save_dir, "added_tokens.json"), "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
        tok = AutoTokenizer.from_pretrained(save_dir, use_fast=True)

    # Boundary self-checks
    assert tok.convert_tokens_to_ids(smiles_start) != tok.unk_token_id, "Missing smiles_start id"
    assert tok.convert_tokens_to_ids(smiles_end) != tok.unk_token_id, "Missing smiles_end id"
    assert len(tok(smiles_start, add_special_tokens=False)["input_ids"]) == 1
    assert len(tok(smiles_end, add_special_tokens=False)["input_ids"]) == 1
    return tok


class SmilesAwareTokenizer:
    def __init__(self,
        tokenizer_or_dir: Union[str, PreTrainedTokenizer],
        smiles_regex: str = DEFAULT_SMILES_REGEX,
        ns_prefix: str = "<smi:",
        ns_suffix: str = ">",
        smiles_start: str = "<SMILES>",
        smiles_end: str = "</SMILES>",
        **kwargs
    ):
        if isinstance(tokenizer_or_dir, str):
            self.tok = AutoTokenizer.from_pretrained(tokenizer_or_dir, **kwargs)
        else:
            self.tok = tokenizer_or_dir
        self.smiles_start = smiles_start
        self.smiles_end = smiles_end
        self.ns_prefix = ns_prefix
        self.ns_suffix = ns_suffix
        self.regex = re.compile(r"(" + smiles_regex + r"|.)")
        self.span_pat = re.compile(re.escape(self.smiles_start) + r"(.*?)" + re.escape(self.smiles_end), re.DOTALL)
        self.ns_pat = re.compile(re.escape(self.ns_prefix) + r"(.*?)" + re.escape(self.ns_suffix))
        self.unk_token_id = self.tok.unk_token_id
        self.pad_token_id = self.tok.pad_token_id
        self.eos_token_id = self.tok.eos_token_id
        self.bos_token_id = self.tok.bos_token_id
        self.cls_token_id = self.tok.cls_token_id
        self.sep_token_id = self.tok.sep_token_id
        self.model_max_length = self.tok.model_max_length
        self.special_tokens_map = self.tok.special_tokens_map
    
    def __len__(self):
        return len(self.tok)

    def _ns(self, t: str) -> str:
        return f"{self.ns_prefix}{t}{self.ns_suffix}"

    def _dens(self, t: str) -> str:
        if t.startswith(self.ns_prefix) and t.endswith(self.ns_suffix):
            return t[len(self.ns_prefix):-len(self.ns_suffix)]
        return t

    def _rewrite_smiles_spans(self, text: str) -> str:
        # No spaces inside SMILES spans
        def repl(m):
            content = m.group(1)
            toks = [mm.group(0) for mm in self.regex.finditer(content) if mm.group(0) != ""]
            return f"{self.smiles_start}" + "".join(self._ns(t) for t in toks) + f"{self.smiles_end}"
        return self.span_pat.sub(repl, text)

    # ---- Public APIs ----
    def __call__(self, text_or_list, **hf_kwargs):
        # Encode path
        if isinstance(text_or_list, str):
            rewritten = self._rewrite_smiles_spans(text_or_list)
            return self.tok(rewritten, **hf_kwargs)
        else:
            rewritten = [self._rewrite_smiles_spans(t) for t in text_or_list]
            return self.tok(rewritten, **hf_kwargs)

    def encode(self, text: str, **hf_kwargs):
        return self.__call__(text, **hf_kwargs)

    def batch_encode(self, texts: List[str], **hf_kwargs):
        return self.__call__(texts, **hf_kwargs)

    def tokenize(self, text_or_list, add_special_tokens: bool = False):
        # Tokenize path (returns string tokens similar to HF .tokenize)
        if isinstance(text_or_list, str):
            rewritten = self._rewrite_smiles_spans(text_or_list)
            return self.tok.tokenize(rewritten, add_special_tokens=add_special_tokens)
        # list[str]
        return [self.tok.tokenize(self._rewrite_smiles_spans(t), add_special_tokens=add_special_tokens)
                for t in text_or_list]

    def batch_tokenize(self, texts: List[str], add_special_tokens: bool = False):
        return self.tokenize(texts, add_special_tokens=add_special_tokens)

    def decode(self, ids: List[int], **hf_kwargs) -> str:
        raw = self.tok.decode(ids, **hf_kwargs)
        def fix_span(m):
            inner = m.group(1)
            parts = self.ns_pat.findall(inner)
            return f"{self.smiles_start}" + "".join(parts) + f"{self.smiles_end}"
        return self.span_pat.sub(fix_span, raw)
    
    def batch_decode(self, batch_ids: List[List[int]], **hf_kwargs) -> List[str]:
        return [self.decode(ids, **hf_kwargs) for ids in batch_ids]

    def convert_ids_to_tokens(self, ids: List[int]):
        return self.tok.convert_ids_to_tokens(ids)
    
    def convert_tokens_to_ids(self, tokens: List[str]):
        return self.tok.convert_tokens_to_ids(tokens)

    # Testing helper: show raw SMILES split per regex
    def split_smiles(self, smiles: str) -> List[str]:
        return [t for t in self.regex.findall(smiles) if t != ""]
    
    def save_pretrained(self, save_directory: str):
        # 保存 tokenizer 的原始部分
        self.tok.save_pretrained(save_directory)

        # 保存自定义的配置
        with open(os.path.join(save_directory, 'smiles_aware_config.json'), 'w') as f:
            f.write(self.to_json_string())

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs):
        # 加载基础的 tokenizer
        tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path, **kwargs)

        # 加载自定义配置
        config_path = os.path.join(pretrained_model_name_or_path, 'smiles_aware_config.json')
        with open(config_path, 'r') as f:
            config_data = f.read()
        
        # 将配置数据传递给 SmilesAwareTokenizer
        config = cls.from_json_string(config_data)
        return cls(tokenizer_or_dir=tokenizer, **config)

    def to_json_string(self):
        return json.dumps({
            "smiles_regex": self.regex.pattern,
            "ns_prefix": self.ns_prefix,
            "ns_suffix": self.ns_suffix,
            "smiles_start": self.smiles_start,
            "smiles_end": self.smiles_end
        })

    @classmethod
    def from_json_string(cls, json_string: str):
        return json.loads(json_string)


# class SmilesAwareTokenizer(PreTrainedTokenizer):
#     def __init__(self,
#                  tokenizer_or_dir: Union[str, PreTrainedTokenizer],
#                  smiles_regex: str = DEFAULT_SMILES_REGEX,
#                  ns_prefix: str = "<smi:",
#                  ns_suffix: str = ">",
#                  smiles_start: str = "<SMILES>",
#                  smiles_end: str = "</SMILES>"):
#         if isinstance(tokenizer_or_dir, str):
#             self.tok = AutoTokenizer.from_pretrained(tokenizer_or_dir, use_fast=True)
#         else:
#             self.tok = tokenizer_or_dir
#         self.smiles_start = smiles_start
#         self.smiles_end = smiles_end
#         self.ns_prefix = ns_prefix
#         self.ns_suffix = ns_suffix
#         self.regex = re.compile(r"(" + smiles_regex + r"|.)")
#         self.span_pat = re.compile(re.escape(self.smiles_start) + r"(.*?)" + re.escape(self.smiles_end), re.DOTALL)
#         self.ns_pat = re.compile(re.escape(self.ns_prefix) + r"(.*?)" + re.escape(self.ns_suffix))

#     def _ns(self, t: str) -> str:
#         return f"{self.ns_prefix}{t}{self.ns_suffix}"

#     def _dens(self, t: str) -> str:
#         if t.startswith(self.ns_prefix) and t.endswith(self.ns_suffix):
#             return t[len(self.ns_prefix):-len(self.ns_suffix)]
#         return t

#     def _rewrite_smiles_spans(self, text: str) -> str:
#         def repl(m):
#             content = m.group(1)
#             toks = [t for t in self.regex.findall(content) if t != ""]
#             return f"{self.smiles_start}" + "".join(self._ns(t) for t in toks) + f"{self.smiles_end}"
#         return self.span_pat.sub(repl, text)

#     def __call__(self, text_or_list, **hf_kwargs):
#         if isinstance(text_or_list, str):
#             rewritten = self._rewrite_smiles_spans(text_or_list)
#             print("Rewritten text:", rewritten)
#             return self.tok(rewritten, **hf_kwargs)
#         else:
#             rewritten = [self._rewrite_smiles_spans(t) for t in text_or_list]
#             return self.tok(rewritten, **hf_kwargs)

#     def encode(self, text: str, **hf_kwargs):
#         return self.__call__(text, **hf_kwargs)

#     def batch_encode(self, texts: List[str], **hf_kwargs):
#         return self.__call__(texts, **hf_kwargs)

#     def tokenize(self, text_or_list, add_special_tokens: bool = False):
#         if isinstance(text_or_list, str):
#             rewritten = self._rewrite_smiles_spans(text_or_list)
#             return self.tok.tokenize(rewritten, add_special_tokens=add_special_tokens)
#         return [self.tok.tokenize(self._rewrite_smiles_spans(t), add_special_tokens=add_special_tokens) for t in text_or_list]

#     def batch_tokenize(self, texts: List[str], add_special_tokens: bool = False):
#         return self.tokenize(texts, add_special_tokens=add_special_tokens)

#     def decode(self, ids: List[int], **hf_kwargs) -> str:
#         raw = self.tok.decode(ids, **hf_kwargs)
#         def fix_span(m):
#             inner = m.group(1)
#             parts = self.ns_pat.findall(inner)
#             return f"{self.smiles_start}" + "".join(parts) + f"{self.smiles_end}"
#         return self.span_pat.sub(fix_span, raw)

#     def convert_ids_to_tokens(self, ids: List[int]):
#         return self.tok.convert_ids_to_tokens(ids)

#     def save_pretrained(self, save_directory: str):
#         # 保存 tokenizer 的原始部分
#         self.tok.save_pretrained(save_directory)

#         # 保存自定义的配置
#         with open(os.path.join(save_directory, 'config.json'), 'w') as f:
#             f.write(self.to_json_string())

#     @classmethod
#     def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs):
#         # 加载基础的 tokenizer
#         tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path, **kwargs)

#         # 加载自定义配置
#         config_path = os.path.join(pretrained_model_name_or_path, 'tokenizer_config.json')
#         with open(config_path, 'r') as f:
#             config_data = f.read()
        
#         # 将配置数据传递给 SmilesAwareTokenizer
#         config = cls.from_json_string(config_data)
#         return cls(tokenizer_or_dir=tokenizer, **config)

#     def to_json_string(self):
#         return json.dumps({
#             "smiles_regex": self.regex.pattern,
#             "ns_prefix": self.ns_prefix,
#             "ns_suffix": self.ns_suffix,
#             "smiles_start": self.smiles_start,
#             "smiles_end": self.smiles_end
#         })

#     @classmethod
#     def from_json_string(cls, json_string: str):
#         return json.loads(json_string)


# class SmilesAwareTokenizer(PreTrainedTokenizer):
#     def __init__(self,
#         tokenizer_or_dir: Union[str, PreTrainedTokenizer],
#         smiles_regex: str = DEFAULT_SMILES_REGEX,
#         ns_prefix: str = "<smi:",
#         ns_suffix: str = ">",
#         smiles_start: str = "<SMILES>",
#         smiles_end: str = "</SMILES>",
#     ):
#         if isinstance(tokenizer_or_dir, str):
#             self.tok = AutoTokenizer.from_pretrained(tokenizer_or_dir, use_fast=True)
#         else:
#             self.tok = tokenizer_or_dir
#         self.smiles_start = smiles_start
#         self.smiles_end = smiles_end
#         self.ns_prefix = ns_prefix
#         self.ns_suffix = ns_suffix
#         self.regex = re.compile(r"(" + smiles_regex + r"|.)")
#         self.span_pat = re.compile(re.escape(self.smiles_start) + r"(.*?)" + re.escape(self.smiles_end), re.DOTALL)
#         self.ns_pat = re.compile(re.escape(self.ns_prefix) + r"(.*?)" + re.escape(self.ns_suffix))
#         super().__init__()

#     def _ns(self, t: str) -> str:
#         return f"{self.ns_prefix}{t}{self.ns_suffix}"

#     def _dens(self, t: str) -> str:
#         if t.startswith(self.ns_prefix) and t.endswith(self.ns_suffix):
#             return t[len(self.ns_prefix):-len(self.ns_suffix)]
#         return t

#     def _rewrite_smiles_spans(self, text: str) -> str:
#         # No spaces inside SMILES spans
#         def repl(m):
#             content = m.group(1)
#             toks = [t for t in self.regex.findall(content) if t != ""]
#             return f"{self.smiles_start}" + "".join(self._ns(t) for t in toks) + f"{self.smiles_end}"
#         return self.span_pat.sub(repl, text)

#     # ---- Public APIs ----
#     def __call__(self, text_or_list, **hf_kwargs):
#         # Encode path
#         if isinstance(text_or_list, str):
#             rewritten = self._rewrite_smiles_spans(text_or_list)
#             return self.tok(rewritten, **hf_kwargs)
#         else:
#             rewritten = [self._rewrite_smiles_spans(t) for t in text_or_list]
#             return self.tok(rewritten, **hf_kwargs)

#     def encode(self, text: str, **hf_kwargs):
#         return self.__call__(text, **hf_kwargs)

#     def batch_encode(self, texts: List[str], **hf_kwargs):
#         return self.__call__(texts, **hf_kwargs)

#     def tokenize(self, text_or_list, add_special_tokens: bool = False):
#         # Tokenize path (returns string tokens similar to HF .tokenize)
#         if isinstance(text_or_list, str):
#             rewritten = self._rewrite_smiles_spans(text_or_list)
#             return self.tok.tokenize(rewritten, add_special_tokens=add_special_tokens)
#         # list[str]
#         return [self.tok.tokenize(self._rewrite_smiles_spans(t), add_special_tokens=add_special_tokens)
#                 for t in text_or_list]

#     def batch_tokenize(self, texts: List[str], add_special_tokens: bool = False):
#         return self.tokenize(texts, add_special_tokens=add_special_tokens)

#     def decode(self, ids: List[int], **hf_kwargs) -> str:
#         raw = self.tok.decode(ids, **hf_kwargs)
#         def fix_span(m):
#             inner = m.group(1)
#             parts = self.ns_pat.findall(inner)
#             return f"{self.smiles_start}" + "".join(parts) + f"{self.smiles_end}"
#         return self.span_pat.sub(fix_span, raw)

#     def convert_ids_to_tokens(self, ids: List[int]):
#         return self.tok.convert_ids_to_tokens(ids)

#     # Testing helper: show raw SMILES split per regex
#     def split_smiles(self, smiles: str) -> List[str]:
#         return [t for t in self.regex.findall(smiles) if t != ""]


    

# def create_and_save_tokenizer(base_model_or_path: str, added_tokens_json: str, save_dir: str):
#     # 加载基础的 AutoTokenizer
#     base_tokenizer = AutoTokenizer.from_pretrained(base_model_or_path, use_fast=True)

#     # 读取 SMILES 添加的 token
#     with open(added_tokens_json, "r") as f:
#         records = json.load(f)

#     # 扩展 tokenizer 加入 SMILES 特殊 token
#     to_add = []
#     existing = set(base_tokenizer.get_vocab().keys())
#     for rec in records:
#         content = rec["content"]
#         if content in existing:
#             continue
#         to_add.append(
#             AddedToken(
#                 content=content,
#                 single_word=rec.get("single_word", False),
#                 lstrip=rec.get("lstrip", False),
#                 rstrip=rec.get("rstrip", False),
#                 normalized=rec.get("normalized", False),
#                 special=True
#             )
#         )
#     if to_add:
#         base_tokenizer.add_special_tokens({"additional_special_tokens": to_add})

#     # 创建 SmilesAwareTokenizer 实例
#     smiles_tokenizer = SmilesAwareTokenizer(base_tokenizer)

#     # 保存 tokenizer 和相关设置
#     smiles_tokenizer.save_pretrained(save_dir)

#     return smiles_tokenizer
