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

import shutil
import json, os, re
from typing import List, Dict, Union, Optional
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
    """
    A wrapper around a Hugging Face tokenizer that:
      - Detects <SMILES>...</SMILES> spans in text
      - Rewrites the SMILES part into <SMILES><smi:chunk1><smi:chunk2>...</SMILES>
      - Where chunk_i come from a chunked SMILES vocab (e.g., BPE-trained),
        provided via smiles_tokens_json (e.g., smiles_added_tokens_bpe.json).

    If no smiles_tokens_json is given or found, it falls back to regex/char-level
    splitting inside <SMILES>...</SMILES>.
    """

    def __init__(
        self,
        tokenizer_or_dir: Union[str, PreTrainedTokenizer],
        smiles_regex: str = DEFAULT_SMILES_REGEX,
        ns_prefix: str = "<smi:",
        ns_suffix: str = ">",
        smiles_start: str = "<SMILES>",
        smiles_end: str = "</SMILES>",
        smiles_tokens_json: Optional[str] = None,   # 处理好的 BPE added_tokens json
        **kwargs,
    ):
        # ----- 底层 HF tokenizer -----
        if isinstance(tokenizer_or_dir, str):
            self.tok = AutoTokenizer.from_pretrained(tokenizer_or_dir, **kwargs)
        else:
            self.tok = tokenizer_or_dir

        # ----- 基本配置 -----
        self.smiles_start = smiles_start
        self.smiles_end = smiles_end
        self.ns_prefix = ns_prefix
        self.ns_suffix = ns_suffix

        # regex，用作 fallback（字符级 / 简单 token 级）
        self._smiles_regex_str = smiles_regex
        self.regex = re.compile(r"(" + smiles_regex + r"|.)")
        self.span_pat = re.compile(
            re.escape(self.smiles_start) + r"(.*?)" + re.escape(self.smiles_end),
            re.DOTALL,
        )
        self.ns_pat = re.compile(
            re.escape(self.ns_prefix) + r"(.*?)" + re.escape(self.ns_suffix)
        )

        # HF tokenizer 常用属性
        self.smiles_start_id = self.tok.convert_tokens_to_ids(self.smiles_start)
        self.smiles_end_id = self.tok.convert_tokens_to_ids(self.smiles_end)
        self.unk_token_id = self.tok.unk_token_id
        self.pad_token_id = self.tok.pad_token_id
        self.eos_token_id = self.tok.eos_token_id
        self.bos_token_id = self.tok.bos_token_id
        self.cls_token_id = getattr(self.tok, "cls_token_id", None)
        self.sep_token_id = getattr(self.tok, "sep_token_id", None)
        self.model_max_length = getattr(self.tok, "model_max_length", 2048)
        self.special_tokens_map = getattr(self.tok, "special_tokens_map", {})

        # ----- chunk 相关 -----
        self.smiles_tokens_json = smiles_tokens_json
        self.smiles_pieces_by_first: Optional[Dict[str, List[str]]] = None

        if smiles_tokens_json is not None:
            self._load_smiles_chunks_and_register_tokens(smiles_tokens_json)

    # -------------------------------------------------------------------------
    # 内部工具函数
    # -------------------------------------------------------------------------
    def _load_smiles_chunks_and_register_tokens(self, smiles_tokens_json: str):
        """
        从 smiles_tokens_json (e.g., smiles_added_tokens_bpe.json) 中：
          - 读取所有 content，注册为 HF tokenizer 的 additional_special_tokens
          - 提取所有 <smi:XXX> 的 XXX 作为 chunk，按首字符分组并按长度降序排序
        """
        if not os.path.isfile(smiles_tokens_json):
            print(
                f"[SmilesAwareTokenizer] Warning: smiles_tokens_json={smiles_tokens_json} "
                f"not found. Fallback to regex/char-level splitting."
            )
            self.smiles_pieces_by_first = None
            return

        with open(smiles_tokens_json, "r", encoding="utf-8") as f:
            added_tokens_cfg = json.load(f)

        all_contents: List[str] = []
        smiles_chunks: set[str] = set()

        for item in added_tokens_cfg:
            content = item.get("content", "")
            if not isinstance(content, str):
                continue
            all_contents.append(content)

            if content.startswith(self.ns_prefix) and content.endswith(self.ns_suffix):
                inner = content[len(self.ns_prefix) : -len(self.ns_suffix)]
                inner = inner.strip()
                if inner:
                    smiles_chunks.add(inner)

        # 把这些 token 注册到底层 HF tokenizer 里，防止被切碎
        if all_contents:
            self.tok.add_special_tokens(
                {"additional_special_tokens": all_contents}
            )
            print(
                f"[SmilesAwareTokenizer] Registered {len(all_contents)} "
                f"SMILES-related tokens into base tokenizer."
            )

        # 构建 chunk 词表
        by_first: Dict[str, List[str]] = {}
        for seg in smiles_chunks:
            first = seg[0]
            by_first.setdefault(first, []).append(seg)

        for k in by_first:
            # 长度降序，保证优先匹配最长（防止 'C' 抢掉 'CCC'）
            by_first[k].sort(key=len, reverse=True)

        self.smiles_pieces_by_first = by_first

        total_chunks = sum(len(v) for v in by_first.values())
        print(
            f"[SmilesAwareTokenizer] Loaded {total_chunks} SMILES chunks "
            f"from {smiles_tokens_json}"
        )

    def _ns(self, t: str) -> str:
        return f"{self.ns_prefix}{t}{self.ns_suffix}"

    def _dens(self, t: str) -> str:
        if t.startswith(self.ns_prefix) and t.endswith(self.ns_suffix):
            return t[len(self.ns_prefix) : -len(self.ns_suffix)]
        return t

    def _segment_smiles_chunked(self, smiles: str) -> List[str]:
        """
        使用 smiles_pieces_by_first 做贪心最长匹配：
        - 如果没有 smiles_pieces_by_first（没传 smiles_tokens_json），则退回 regex/字符级切分
        - 否则：从当前位置开始，优先匹配以该字符开头且最长的 chunk；
                如果一个也匹配不上，就退回单字符
        """
        if not self.smiles_pieces_by_first:
            return [
                mm.group(0)
                for mm in self.regex.finditer(smiles)
                if mm.group(0) != ""
            ]

        tokens: List[str] = []
        i = 0
        n = len(smiles)

        while i < n:
            ch = smiles[i]
            candidates = self.smiles_pieces_by_first.get(ch, [])
            matched = None

            for seg in candidates:
                if smiles.startswith(seg, i):
                    matched = seg
                    break

            if matched is None:
                matched = ch
                step = 1
            else:
                step = len(matched)

            tokens.append(matched)
            i += step

        return tokens

    def _rewrite_smiles_spans(self, text: str) -> str:
        """
        把 <SMILES>...</SMILES> 中的内容替换为：
        <SMILES><smi:chunk1><smi:chunk2>...</SMILES>

        chunk 来源：
          - 若配置了 smiles_tokens_json -> 用 _segment_smiles_chunked 做 BPE chunk 级切分
          - 否则退回旧的 regex/字符级切分
        """

        def repl(m):
            content = m.group(1)  # 原始 SMILES

            if self.smiles_pieces_by_first is not None:
                toks = self._segment_smiles_chunked(content)
            else:
                toks = [
                    mm.group(0)
                    for mm in self.regex.finditer(content)
                    if mm.group(0) != ""
                ]

            return (
                f"{self.smiles_start}"
                + "".join(self._ns(t) for t in toks)
                + f"{self.smiles_end}"
            )

        return self.span_pat.sub(repl, text)

    # -------------------------------------------------------------------------
    # 公共 API（encode/tokenize/decode）
    # -------------------------------------------------------------------------
    def __len__(self):
        return len(self.tok)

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
        return [
            self.tok.tokenize(
                self._rewrite_smiles_spans(t),
                add_special_tokens=add_special_tokens,
            )
            for t in text_or_list
        ]

    def batch_tokenize(self, texts: List[str], add_special_tokens: bool = False):
        return self.tokenize(texts, add_special_tokens=add_special_tokens)

    def decode(self, ids: List[int], **hf_kwargs) -> str:
        raw = self.tok.decode(ids, **hf_kwargs)

        def fix_span(m):
            inner = m.group(1)
            parts = self.ns_pat.findall(inner)
            return f"{self.smiles_start}" + "".join(parts) + f"{self.smiles_end}"

        return self.span_pat.sub(fix_span, raw)

    def origin_decode(self, ids: List[int], **hf_kwargs) -> str:
        raw = self.tok.decode(ids, **hf_kwargs)
        return raw
    
    def batch_decode(self, batch_ids: List[List[int]], **hf_kwargs) -> List[str]:
        return [self.decode(ids, **hf_kwargs) for ids in batch_ids]

    def convert_ids_to_tokens(self, ids: List[int]):
        return self.tok.convert_ids_to_tokens(ids)

    def convert_tokens_to_ids(self, tokens: List[str]):
        return self.tok.convert_tokens_to_ids(tokens)

    # Testing helper: show raw SMILES split per regex
    def split_smiles(self, smiles: str) -> List[str]:
        return [t for t in self.regex.findall(smiles) if t != ""]

    # -------------------------------------------------------------------------
    # 保存 / 加载
    # -------------------------------------------------------------------------
    def to_json_string(self) -> str:
        """
        保存自定义配置到 smiles_aware_config.json
        注意：这里只保存 smiles_tokens_json 的 basename，路径在 from_pretrained 时拼回
        """
        cfg = {
            "smiles_regex": self._smiles_regex_str,
            "ns_prefix": self.ns_prefix,
            "ns_suffix": self.ns_suffix,
            "smiles_start": self.smiles_start,
            "smiles_end": self.smiles_end,
        }
        if self.smiles_tokens_json is not None:
            cfg["smiles_tokens_json"] = os.path.basename(self.smiles_tokens_json)
        return json.dumps(cfg, ensure_ascii=False)

    @classmethod
    def from_json_string(cls, json_string: str) -> Dict:
        return json.loads(json_string)

    def save_pretrained(self, save_directory: str):
        """
        保存：
          - 底层 HF tokenizer（等价 AutoTokenizer.save_pretrained）
          - smiles_aware_config.json（存 regex/ns/smiles_tokens_json 文件名）
          - 如果当前实例有 smiles_tokens_json，则把该 json 一并拷贝到 save_directory
        """
        os.makedirs(save_directory, exist_ok=True)

        # 1) 若有 smiles_tokens_json，则复制到目标目录
        if self.smiles_tokens_json is not None and os.path.isfile(self.smiles_tokens_json):
            src = self.smiles_tokens_json
            basename = os.path.basename(src)
            dest = os.path.join(save_directory, basename)
            if os.path.abspath(src) != os.path.abspath(dest):
                shutil.copy2(src, dest)
                print(
                    f"[SmilesAwareTokenizer] Copied smiles_tokens_json from {src} to {dest}"
                )
            # 更新内部路径为新位置，确保 to_json_string 写出的 basename 是正确的
            self.smiles_tokens_json = dest
        elif self.smiles_tokens_json is not None:
            print(
                f"[SmilesAwareTokenizer] Warning: smiles_tokens_json={self.smiles_tokens_json} "
                f"does not exist on disk, nothing to copy."
            )

        # 2) 保存 HF tokenizer
        self.tok.save_pretrained(save_directory)

        # 3) 保存自定义配置
        cfg_path = os.path.join(save_directory, "smiles_aware_config.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            f.write(self.to_json_string())
        print(f"[SmilesAwareTokenizer] Saved config to {cfg_path}")

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        smiles_tokens_json: Optional[str] = None,  # 可显式覆盖
        **kwargs,
    ):
        """
        加载策略：

        1. 用 AutoTokenizer.from_pretrained 加载基础 tokenizer；
        2. 如果目录里有 smiles_aware_config.json，则读取其中配置（包括可选的 smiles_tokens_json 文件名）；
        3. 确定最终使用的 smiles_tokens_json 路径：
           - 若调用时显式传入 smiles_tokens_json，则优先用；
           - 否则若 config 里有 smiles_tokens_json 字段，则按 basename 拼到目录下；
           - 否则若目录下存在 smiles_added_tokens_bpe.json，则使用之；
           - 否则 -> smiles_tokens_json=None（退回 regex/char 版）。
        """
        # 1) 底层 HF tokenizer
        base_tok = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path, **kwargs
        )

        # 2) 默认配置
        cfg: Dict = {
            "smiles_regex": DEFAULT_SMILES_REGEX,
            "ns_prefix": "<smi:",
            "ns_suffix": ">",
            "smiles_start": "<SMILES>",
            "smiles_end": "</SMILES>",
        }

        # 3) 尝试读取 smiles_aware_config.json
        cfg_path = os.path.join(pretrained_model_name_or_path, "smiles_aware_config.json")
        if os.path.isfile(cfg_path):
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    cfg_loaded = json.load(f)
                cfg.update(cfg_loaded)
                print(f"[SmilesAwareTokenizer] Loaded config from {cfg_path}")
            except Exception as e:
                print(
                    f"[SmilesAwareTokenizer] Warning: failed to load config {cfg_path}: {e}"
                )

        # 4) 确定最终的 smiles_tokens_json 路径
        final_smiles_tokens_json: Optional[str] = None

        if smiles_tokens_json is not None:
            # 调用方显式指定，优先使用
            final_smiles_tokens_json = smiles_tokens_json
        else:
            # 尝试从 config 里找
            cfg_rel = cfg.get("smiles_tokens_json", None)
            if cfg_rel is not None:
                candidate = os.path.join(pretrained_model_name_or_path, cfg_rel)
                if os.path.isfile(candidate):
                    final_smiles_tokens_json = candidate
                else:
                    print(
                        f"[SmilesAwareTokenizer] Config refers to smiles_tokens_json={cfg_rel}, "
                        f"but file not found under {pretrained_model_name_or_path}"
                    )

            # 如果 config 没指定 / 文件不存在，再尝试默认文件名
            if final_smiles_tokens_json is None:
                default_candidate = os.path.join(
                    pretrained_model_name_or_path, "smiles_added_tokens_bpe.json"
                )
                if os.path.isfile(default_candidate):
                    final_smiles_tokens_json = default_candidate
                    print(
                        "[SmilesAwareTokenizer] Auto-detected "
                        f"smiles_tokens_json={default_candidate}"
                    )
                else:
                    print(
                        "[SmilesAwareTokenizer] No smiles_tokens_json found; "
                        "falling back to regex/char-level SMILES splitting."
                    )

        # 5) 实例化
        return cls(
            tokenizer_or_dir=base_tok,
            smiles_regex=cfg.get("smiles_regex", DEFAULT_SMILES_REGEX),
            ns_prefix=cfg.get("ns_prefix", "<smi:"),
            ns_suffix=cfg.get("ns_suffix", ">"),
            smiles_start=cfg.get("smiles_start", "<SMILES>"),
            smiles_end=cfg.get("smiles_end", "</SMILES>"),
            smiles_tokens_json=final_smiles_tokens_json,
        )