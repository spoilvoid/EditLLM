# utils.py
# -*- coding: utf-8 -*-
import re
from typing import List, Tuple
from transformers import PreTrainedTokenizerBase


DEFAULT_PREFIX = "<smi:"
DEFAULT_SUFFIX = ">"
DEFAULT_SMILES_START = "<SMILES>"
DEFAULT_SMILES_END = "</SMILES>"
DEFAULT_SMILES_REGEX = r"\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9]"
DEFAULT_START = "<s>"
DEFAULT_END = "</s>"


# fallback segmentation
def _token_pat(regex: str) -> re.Pattern:
    return re.compile("(" + regex + r"|.)")


# convert text to special smiles tokens (simulate tokenization function of tokenizer)
def rewrite_smiles_spans(
    text: str,
    prefix: str = DEFAULT_PREFIX,
    suffix: str = DEFAULT_SUFFIX,
    smiles_start: str = DEFAULT_SMILES_START,
    smiles_end: str = DEFAULT_SMILES_END,
    regex: str = DEFAULT_SMILES_REGEX,
) -> str:
    span_pat = re.compile(re.escape(smiles_start) + r"(.*?)" + re.escape(smiles_end), re.DOTALL)
    tok_pat = _token_pat(regex)
    def repl(m):
        inner = m.group(1)
        toks = [t for t in tok_pat.findall(inner) if t != ""]
        return f"{smiles_start}" + "".join(f"{prefix}{t}{suffix}" for t in toks) + f"{smiles_end}"
    return span_pat.sub(repl, text)


# get chem token ids from vocab of tokenizer
def collect_chem_token_ids(
    tokenizer: PreTrainedTokenizerBase,
    chem_prefix: str = DEFAULT_PREFIX,
    chem_suffix: str = DEFAULT_SUFFIX,
    smiles_start: str = DEFAULT_SMILES_START,
    smiles_end: str = DEFAULT_SMILES_END,
) -> List[int]:
    ids: List[int] = []
    vocab = tokenizer.get_vocab()
    special_token_set = set([smiles_start, smiles_end])
    for s, i in vocab.items():
        if (s.startswith(chem_prefix) and s.endswith(chem_suffix)) or s in special_token_set:
            ids.append(i)
    ids = sorted(set(ids))
    return ids


# tokenize func without adding special tokens
def _tok(tokenizer: PreTrainedTokenizerBase, s: str) -> List[int]:
    return tokenizer(s, add_special_tokens=False)["input_ids"]


# tokenize full text and mask prefix and suffix parts
def mask_instruction_labels(
    tokenizer: PreTrainedTokenizerBase,
    prefix_prompt: str,
    full_ids: List[int],
    max_len: int = 1024,
) -> List[int]:
    n_prefix = len(_tok(tokenizer, prefix_prompt))
    labels = full_ids[:]
    labels[:n_prefix] = [-100] * n_prefix
    return labels


# in molecular caption task, assume prompt text is prefix text and answer are concatenated, mask prompt part to focus on answer part
def mask_labels_caption(
    tokenizer: PreTrainedTokenizerBase,
    prompt_text: str,
    full_ids: List[int],
) -> List[int]:
    n_prompt = len(_tok(tokenizer, prompt_text))
    labels = full_ids[:]
    labels[:n_prompt] = [-100] * n_prompt
    return labels


# in molecular generation task, mask prompt part and non-SMILES part and focus on smiles answer
def mask_labels_gen(
    tokenizer: PreTrainedTokenizerBase,
    prompt_text: str,
    full_ids: List[int],
    smiles_start_id: int,
    smiles_end_id: int,
) -> List[int]:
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
        pass
    return labels
