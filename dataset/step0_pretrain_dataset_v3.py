import os
import sys
import json
import pandas as pd
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
from torch.utils.data import Dataset, IterableDataset
from transformers import PreTrainedTokenizerBase

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(parent_dir)

from utils.smiles_utils import (
    DEFAULT_PREFIX, DEFAULT_SUFFIX,
    DEFAULT_SMILES_START, DEFAULT_SMILES_END,
    DEFAULT_SMILES_REGEX,
    DEFAULT_START, DEFAULT_END,
)


def _iter_lines_from_files(
    files: Sequence[str],
    kind: str,
    *,
    text_key: str = "text",
    smiles_key: str = "smiles",
    chunksize: int = 20000,
) -> Iterable[str]:
    """
    Stream records from multiple files, cycling forever.

    Supported:
      - .txt: one record per line
      - .jsonl: {"text": ...} or {"smiles": ...}
      - .csv: expects a column 'smiles' for kind='smiles'
    """
    if not files:
        raise ValueError(f"No input files for kind={kind}")

    i = 0
    while True:
        fp = files[i % len(files)]
        i += 1
        low = fp.lower()

        if low.endswith(".txt"):
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    s = line.strip()
                    if s:
                        yield s

        elif low.endswith(".jsonl"):
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    if kind == "text":
                        s = obj.get(text_key, "")
                    else:
                        s = obj.get(smiles_key, "")
                    if isinstance(s, str):
                        s = s.strip()
                        if s:
                            yield s

        elif low.endswith(".csv"):
            if kind != "smiles":
                continue
            for chunk in pd.read_csv(fp, chunksize=chunksize):
                col = None
                for cand in ["smiles", "SMILES", "canonical_smiles", "canonical_SMILES"]:
                    if cand in chunk.columns:
                        col = cand
                        break
                if col is None:
                    raise ValueError(f"CSV {fp} has no smiles column")
                for s in chunk[col].astype(str).tolist():
                    s = s.strip()
                    if s and s.lower() != "nan":
                        yield s
        else:
            continue


class SmilesDataset(Dataset):
    """
    Map-style SMILES dataset (loads into memory).
    Accepts csv/jsonl/txt; wraps as: <SMILES>... </SMILES> + end_token
    Returns dict with input_ids & labels (labels = input_ids).
    """
    def __init__(
        self,
        path: str,
        tokenizer: PreTrainedTokenizerBase,
        max_len: int,
        chem_prefix: str = DEFAULT_PREFIX,
        chem_suffix: str = DEFAULT_SUFFIX,
        smiles_start: str = DEFAULT_SMILES_START,
        smiles_end: str = DEFAULT_SMILES_END,
        regex: str = DEFAULT_SMILES_REGEX,
        start_token: str = DEFAULT_START,
        end_token: str = DEFAULT_END,
    ):
        super().__init__()
        self.tok = tokenizer
        self.max_len = max_len
        self.chem_prefix = chem_prefix
        self.chem_suffix = chem_suffix
        self.smiles_start = smiles_start
        self.smiles_end = smiles_end
        self.regex = regex
        self.start_token = start_token
        self.end_token = end_token

        self.smiles_list: List[str] = []
        low = path.lower()
        if low.endswith(".csv"):
            df = pd.read_csv(path)
            col = None
            for cand in ["smiles", "SMILES", "canonical_smiles", "canonical_SMILES"]:
                if cand in df.columns:
                    col = cand
                    break
            if col is None:
                raise ValueError(f"CSV {path} has no smiles column")
            self.smiles_list = [str(x).strip() for x in df[col].tolist() if str(x).strip() and str(x).lower() != "nan"]
        elif low.endswith(".jsonl"):
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    s = obj.get("smiles", "") or obj.get("SMILES", "")
                    if isinstance(s, str):
                        s = s.strip()
                        if s:
                            self.smiles_list.append(s)
        elif low.endswith(".txt"):
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    s = line.strip()
                    if s:
                        self.smiles_list.append(s)
        else:
            raise ValueError(f"Unsupported file type: {path}")

        # sanity check: tokenizer has SMILES boundary tokens
        id_b = self.tok.convert_tokens_to_ids(self.smiles_start)
        id_e = self.tok.convert_tokens_to_ids(self.smiles_end)
        if id_b == self.tok.unk_token_id or id_e == self.tok.unk_token_id:
            raise ValueError("Tokenizer must contain <SMILES> and </SMILES> as real tokens.")

    def __len__(self) -> int:
        return len(self.smiles_list)

    def __getitem__(self, idx: int) -> Dict:
        smi = self.smiles_list[idx]
        full_text = f"{self.smiles_start}{smi}{self.smiles_end}{self.end_token}"
        enc = self.tok(
            full_text,
            truncation=True,
            max_length=self.max_len,
            add_special_tokens=False,
        )
        input_ids = enc["input_ids"]
        return {
            "input_ids": input_ids,
            "labels": input_ids.copy(),
        }


class TextDataset(Dataset):
    """
    Map-style TEXT dataset (loads into memory).
    Accepts jsonl/txt.
      - jsonl: {"text": "..."} (默认 key="text")
      - txt : one text per line
    Returns dict with input_ids & labels (labels = input_ids).
    """
    def __init__(
        self,
        path: str,
        tokenizer: PreTrainedTokenizerBase,
        max_len: int,
        text_key: str = "text",
    ):
        super().__init__()
        self.tok = tokenizer
        self.max_len = max_len
        self.text_list: List[str] = []

        low = path.lower()
        if low.endswith(".jsonl"):
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    t = obj.get(text_key, "")
                    if isinstance(t, str):
                        t = t.strip()
                        if t:
                            self.text_list.append(t)

        elif low.endswith(".txt"):
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    t = line.strip()
                    if t:
                        self.text_list.append(t)
        else:
            raise ValueError(f"Unsupported file type for TextDataset: {path}")

    def __len__(self) -> int:
        return len(self.text_list)

    def __getitem__(self, idx: int) -> Dict:
        txt = self.text_list[idx]
        enc = self.tok(
            txt,
            truncation=True,
            max_length=self.max_len,
            add_special_tokens=False,
        )
        input_ids = enc["input_ids"]
        return {
            "input_ids": input_ids,
            "labels": input_ids.copy(),
        }
/data4/zengyu/AI4C/edit_llm/checkpoint

class PackedMixIterableDataset(IterableDataset):
    """
    Streaming packed dataset mixing:
      - SMILES from train_dir files
      - TEXT from text_train_dir files (PubMed abstracts etc)

    Key properties:
      - NO <TEXT> tags are added
      - Sample boundary uses eos_token_id as separator (recommended)
      - Mixing controlled by token-budget ratio (smiles_token_ratio)
      - Yields dict {"input_ids": [...], "labels": [...]} with length up to max_len

    NOTE:
      - This is an infinite stream; use TrainingArguments.max_steps to stop.
    """
    def __init__(
        self,
        smiles_files: Sequence[str],
        text_files: Sequence[str],
        tokenizer: PreTrainedTokenizerBase,
        max_len: int,
        smiles_start: str = DEFAULT_SMILES_START,
        smiles_end: str = DEFAULT_SMILES_END,
        end_token: str = DEFAULT_END,
        smiles_token_ratio: float = 0.6,
        text_key: str = "text",
        smiles_key: str = "smiles",
        add_eos_between_samples: bool = True,
        truncate_long_samples: bool = True,
        csv_chunksize: int = 20000,
    ):
        super().__init__()
        if not (0.0 < smiles_token_ratio < 1.0):
            raise ValueError("smiles_token_ratio must be in (0, 1)")
        self.smiles_files = list(smiles_files)
        self.text_files = list(text_files)
        self.tok = tokenizer
        self.max_len = int(max_len)
        self.smiles_start = smiles_start
        self.smiles_end = smiles_end
        self.end_token = end_token
        self.smiles_token_ratio = float(smiles_token_ratio)
        self.text_key = text_key
        self.smiles_key = smiles_key
        self.add_eos_between_samples = bool(add_eos_between_samples)
        self.truncate_long_samples = bool(truncate_long_samples)
        self.csv_chunksize = int(csv_chunksize)

        self.eos_id = self.tok.eos_token_id
        if self.eos_id is None:
            self.eos_id = self.tok(self.end_token, add_special_tokens=False)["input_ids"][-1]

        # sanity check smiles boundary tokens exist
        id_b = self.tok.convert_tokens_to_ids(self.smiles_start)
        id_e = self.tok.convert_tokens_to_ids(self.smiles_end)
        if id_b == self.tok.unk_token_id or id_e == self.tok.unk_token_id:
            raise ValueError("Tokenizer must contain <SMILES> and </SMILES> as real tokens.")

    def _encode_smiles(self, smi: str) -> List[int]:
        s = f"{self.smiles_start}{smi}{self.smiles_end}{self.end_token}"
        ids = self.tok(s, add_special_tokens=False)["input_ids"]
        return ids

    def _encode_text(self, txt: str) -> List[int]:
        # IMPORTANT: raw text only; no tags
        ids = self.tok(txt, add_special_tokens=False)["input_ids"]
        return ids

    def __iter__(self):
        smiles_stream = _iter_lines_from_files(
            self.smiles_files, kind="smiles", smiles_key=self.smiles_key, chunksize=self.csv_chunksize
        )
        text_stream = _iter_lines_from_files(
            self.text_files, kind="text", text_key=self.text_key, chunksize=self.csv_chunksize
        )

        buf: List[int] = []
        total_smiles_tokens = 0
        total_text_tokens = 0

        def choose_source() -> str:
            total = total_smiles_tokens + total_text_tokens + 1e-9
            cur_ratio = total_smiles_tokens / total
            return "smiles" if cur_ratio < self.smiles_token_ratio else "text"

        while True:
            src = choose_source()
            if src == "smiles":
                raw = next(smiles_stream)
                ids = self._encode_smiles(raw)
                total_smiles_tokens += len(ids)
            else:
                raw = next(text_stream)
                ids = self._encode_text(raw)
                total_text_tokens += len(ids)

            if self.truncate_long_samples and len(ids) > self.max_len - 1:
                ids = ids[: self.max_len - 1]

            sep = [self.eos_id] if self.add_eos_between_samples else []

            if not buf:
                if len(ids) + len(sep) > self.max_len:
                    ids = ids[: max(1, self.max_len - len(sep))]
                buf.extend(ids)
                buf.extend(sep)
                if len(buf) >= self.max_len:
                    out = buf[: self.max_len]
                    yield {"input_ids": out, "labels": out.copy()}
                    buf = buf[self.max_len :]
                continue

            if len(buf) + len(ids) + len(sep) > self.max_len:
                out = buf[: self.max_len]
                yield {"input_ids": out, "labels": out.copy()}
                buf = []
                if len(ids) + len(sep) > self.max_len:
                    ids = ids[: max(1, self.max_len - len(sep))]
                buf.extend(ids)
                buf.extend(sep)
                continue

            buf.extend(ids)
            buf.extend(sep)

            if len(buf) >= self.max_len:
                out = buf[: self.max_len]
                yield {"input_ids": out, "labels": out.copy()}
                buf = buf[self.max_len :]
