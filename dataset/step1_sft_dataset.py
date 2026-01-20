import os
import sys
import json
from dataclasses import dataclass
from typing import List, Dict
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(parent_dir)

from utils.smiles_utils import (
    mask_instruction_labels,
    DEFAULT_PREFIX, DEFAULT_SUFFIX, DEFAULT_SMILES_START, DEFAULT_SMILES_END,
    DEFAULT_SMILES_REGEX,
    DEFAULT_START, DEFAULT_END,
)


# -------------------------
# Prompt templates
# -------------------------
SYS_PROMPT = "You are a large language model specialized in chemical molecules. You can represent and understand molecules through SMILES sequences, and you can also interpret molecular semantic information from natural language descriptions and link it to the corresponding molecules. Your primary task is to strictly follow the Instruction template provided by the user and generate the required outputs accordingly."


def build_prompt(prefix_instruction: str) -> str:
    return f"{SYS_PROMPT}\n" + f"### Instruction:\n{prefix_instruction}\n" + f"### Answer:\n"


class SFTDataset(Dataset):
    """
    JSONL rows of:
        {"task": "caption", "input": "Provide me the description of the following molecular SMILES: <SMILES>……</SMILES>", "output": "The molecule is ……"}
        {"task": "generation", "input": "Provide me the molecular SMILES of the following description: The molecule is …….", "output": "<SMILES>……</SMILES>"}
        {"task": "scaffold", "input": "Provide me the scaffold SMILES of the following molecule: <SMILES>NC(CSSCC(N)C(=O)O)C(=O)O</SMILES>", "output": "<SMILES>……</SMILES>"}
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
    ):
        super().__init__()
        self.rows = [json.loads(l) for l in open(path, "r", encoding="utf-8") if l.strip()]
        self.tok = tokenizer
        self.max_len = max_len
        self.chem_prefix = chem_prefix
        self.chem_suffix = chem_suffix
        self.smiles_start = smiles_start
        self.smiles_end = smiles_end
        self.regex = regex

        self.start_token = self.tok.convert_ids_to_tokens(tokenizer.bos_token_id)
        self.end_token = self.tok.convert_ids_to_tokens(tokenizer.eos_token_id)
        self.id_smiles_b = self.tok.convert_tokens_to_ids(self.smiles_start)
        self.id_smiles_e = self.tok.convert_tokens_to_ids(self.smiles_end)
        assert self.id_smiles_b != self.tok.unk_token_id and self.id_smiles_e != self.tok.unk_token_id, \
            "Tokenizer must contain <SMILES> and </SMILES> as real tokens."
        
        filtered_rows = []
        dropped = 0
        for item in self.rows:
            prompt = build_prompt(item["input"])
            full_text = self.start_token + prompt + item["output"] + self.end_token

            # 这里不用截断，直接看真实长度
            enc = self.tok(
                full_text,
                truncation=False,
                add_special_tokens=False,
            )
            if len(enc["input_ids"]) <= self.max_len:
                filtered_rows.append(item)
            else:
                dropped += 1

        self.rows = filtered_rows
        print(f"[SFTDataset] loaded {len(self.rows)} samples, "f"dropped {dropped} samples longer than {self.max_len} tokens.")
        
    def __len__(self): return len(self.rows)

    def __getitem__(self, idx: int) -> Dict:
        item = self.rows[idx]
        
        prompt = build_prompt(item["input"])
        full_text = self.start_token + prompt + item["output"] + self.end_token

        enc = self.tok(
            full_text,
            truncation=True,
            max_length=self.max_len,
            add_special_tokens=False,
        )
        
        labels = mask_instruction_labels(
            self.tok,
            prefix_prompt=self.start_token+prompt,
            full_ids=enc["input_ids"],
        )        
        enc["labels"] = labels
        
        return enc
    

class SFTEvalDataset(Dataset):
    """
    JSONL rows of:
        {"task": "caption", "input": "Provide me the description of the following molecular SMILES: <SMILES>……</SMILES>", "output": "The molecule is ……"}
        {"task": "generation", "input": "Provide me the molecular SMILES of the following description: The molecule is …….", "output": "<SMILES>……</SMILES>"}
        {"task": "scaffold", "input": "Provide me the scaffold SMILES of the following molecule: <SMILES>NC(CSSCC(N)C(=O)O)C(=O)O</SMILES>", "output": "<SMILES>……</SMILES>"}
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
    ):
        super().__init__()
        self.rows = [json.loads(l) for l in open(path, "r", encoding="utf-8") if l.strip()]
        self.tok = tokenizer
        self.max_len = max_len
        self.chem_prefix = chem_prefix
        self.chem_suffix = chem_suffix
        self.smiles_start = smiles_start
        self.smiles_end = smiles_end
        self.regex = regex

        self.start_token = self.tok.convert_ids_to_tokens(tokenizer.bos_token_id)
        self.end_token = self.tok.convert_ids_to_tokens(tokenizer.eos_token_id)
        self.id_smiles_b = self.tok.convert_tokens_to_ids(self.smiles_start)
        self.id_smiles_e = self.tok.convert_tokens_to_ids(self.smiles_end)
        assert self.id_smiles_b != self.tok.unk_token_id and self.id_smiles_e != self.tok.unk_token_id, \
            "Tokenizer must contain <SMILES> and </SMILES> as real tokens."

    def __len__(self): return len(self.rows)

    def __getitem__(self, idx: int) -> Dict:
        item = self.rows[idx]
        
        prompt = build_prompt(item["input"])

        # 1) 这里显式拆分 source / target
        source_text = self.start_token + prompt
        target_text = item["output"] + self.end_token

        # 2) 拼成训练用的 full_text（保持你原来的行为）
        full_text = source_text + target_text

        enc = self.tok(full_text, truncation=True, max_length=self.max_len)
        
        labels = mask_instruction_labels(
            self.tok,
            prefix_prompt=source_text,   # 注意这里用 source_text
            full_ids=enc["input_ids"],
        )
        enc["labels"] = labels

        # 3) 额外返回 source / target 文本，主要用于 eval
        source_enc = self.tok(
            source_text,
            truncation=True,
            max_length=self.max_len,
            add_special_tokens=True,
        )
        target_enc = self.tok(
            target_text,
            truncation=True,
            max_length=self.max_len - len(source_enc["input_ids"]),
            add_special_tokens=True,
        )
        enc["source_text"] = source_text
        enc["target_text"] = target_text
        enc["source_ids"] = source_enc["input_ids"]
        enc["target_ids"] = target_enc["input_ids"]

        return enc