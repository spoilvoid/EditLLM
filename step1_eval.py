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
from tqdm import tqdm
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM
from transformers import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
from transformers import Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model, PeftModel

import sacrebleu
from rouge_score import rouge_scorer
from fcd_torch import FCD
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score

import rdkit
from rdkit import Chem
from rdkit import DataStructs
from rdkit.Chem import MACCSkeys, AllChem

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


def _tokenize_for_nltk(text: str):
    # 这里简单用空格切分；如果你 caption 本身已经是按空格 token 化的英文，这样即可
    return text.split()

def _tokenize_text(text: str):
    """
    自然语言文本：按空格切分。
    如果你有更复杂的分词器，可以在这里替换。
    """
    return text.split()


def _tokenize_smiles(s: str):
    """
    SMILES：按字符切分，避免整个 SMILES 被当作一个 token。
    """
    return list(s.strip())


def compute_bleu_n(pred_texts, ref_texts, n=4, mode="text"):
    """
    使用 NLTK 的 corpus_bleu 计算 BLEU-n（返回 0~100）

    参数：
      pred_texts: List[str]  预测文本/SMILES
      ref_texts:  List[str]  参考文本/SMILES
      n:          int        n-gram 阶数（常用 2 或 4）
      mode:       str        "text" 或 "smiles"
                          - "text": 自然语言（空格分词）
                          - "smiles": SMILES 字符级分词
    """
    assert len(pred_texts) == len(ref_texts)

    weights_map = {
        1: (1.0, 0.0, 0.0, 0.0),
        2: (0.5, 0.5, 0.0, 0.0),
        3: (1.0 / 3, 1.0 / 3, 1.0 / 3, 0.0),
        4: (0.25, 0.25, 0.25, 0.25),
    }
    weights = weights_map.get(n, (0.25, 0.25, 0.25, 0.25))

    if mode == "text":
        tokenizer = _tokenize_text
    elif mode == "smiles":
        tokenizer = _tokenize_smiles
    else:
        raise ValueError(f"Unknown mode for compute_bleu_n: {mode}")

    list_of_references = [[tokenizer(r)] for r in ref_texts]
    hypotheses = [tokenizer(p) for p in pred_texts]

    smoothie = SmoothingFunction().method1
    score = corpus_bleu(
        list_of_references,
        hypotheses,
        weights=weights,
        smoothing_function=smoothie,
    )
    return score * 100.0


def compute_meteor(pred_texts, ref_texts):
    """
    逐样本 METEOR，最后取平均，返回 0~100
    """
    scores = []
    for hyp, ref in zip(pred_texts, ref_texts):
        scores.append(
            meteor_score(
                [ _tokenize_for_nltk(ref) ],
                _tokenize_for_nltk(hyp)
            )
        )
    if not scores:
        return 0.0
    return float(np.mean(scores) * 100.0)


scorer = rouge_scorer.RougeScorer(
    ['rouge1', 'rouge2', 'rougeL'],
    use_stemmer=True
)

def compute_rouge_all(pred_texts, ref_texts):
    assert len(pred_texts) == len(ref_texts)
    n = len(pred_texts)

    sum_r1, sum_r2, sum_rl = 0.0, 0.0, 0.0
    for pred, ref in zip(pred_texts, ref_texts):
        scores = scorer.score(ref, pred)  # 注意顺序: (target, prediction)
        sum_r1 += scores['rouge1'].fmeasure
        sum_r2 += scores['rouge2'].fmeasure
        sum_rl += scores['rougeL'].fmeasure

    return {
        "rouge1": sum_r1 / n,
        "rouge2": sum_r2 / n,
        "rougeL": sum_rl / n,
    }


# def compute_bleu(pred_texts, ref_texts):
#     # sacrebleu 的接口是：预测列表，和「参考列表的列表」
#     bleu = sacrebleu.corpus_bleu(pred_texts, [ref_texts])
#     return bleu.score


def levenshtein_distance(a: str, b: str) -> int:
    """标准 Levenshtein 编辑距离（未归一化）"""
    if a == b:
        return 0
    if len(a) == 0:
        return len(b)
    if len(b) == 0:
        return len(a)

    prev_row = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr_row = [i]
        for j, cb in enumerate(b, start=1):
            insert_cost = curr_row[j - 1] + 1
            delete_cost = prev_row[j] + 1
            replace_cost = prev_row[j - 1] + (0 if ca == cb else 1)
            curr_row.append(min(insert_cost, delete_cost, replace_cost))
        prev_row = curr_row
    return prev_row[-1]



def _fps_to_numpy(fps, n_bits: int):
    arr = np.zeros((len(fps), n_bits), dtype=np.float32)
    for i, fp in enumerate(fps):
        v = np.zeros((n_bits,), dtype=int)
        DataStructs.ConvertToNumpyArray(fp, v)
        arr[i] = v
    return arr


def compute_fcd_chemnet(ref_smiles, gen_smiles, device: str | None = None, n_jobs: int = 8):
    """
    使用 fcd_torch 基于 ChemNet 计算 Fréchet ChemNet Distance.

    参数：
      ref_smiles: List[str]    参考数据集的 SMILES（canonical SMILES 最好）
      gen_smiles: List[str]    生成分子的 SMILES
      device:     str or None  例如 'cuda:0' 或 'cpu'；None 时自动选择
      n_jobs:     int          多进程 / 多线程数

    返回：
      float，FCD 数值，一般在 0~几之间，越小越好。
    """
    if len(ref_smiles) == 0 or len(gen_smiles) == 0:
        return None

    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    fcd_model = FCD(device=device, n_jobs=n_jobs)
    # fcd_torch 的调用方式：FCD(ref=..., gen=...)
    fcd_val = float(fcd_model(ref=ref_smiles, gen=gen_smiles))
    return fcd_val


def compute_fcd_chemnet(ref_smiles, gen_smiles, device: str | None = None, n_jobs: int = 8):
    """
    使用 fcd_torch 基于 ChemNet 计算 Fréchet ChemNet Distance.

    参数：
      ref_smiles: List[str]    参考数据集的 SMILES（canonical SMILES 最好）
      gen_smiles: List[str]    生成分子的 SMILES
      device:     str or None  例如 'cuda:0' 或 'cpu'；None 时自动选择
      n_jobs:     int          多进程 / 多线程数

    返回：
      float，FCD 数值，一般在 0~几之间，越小越好。
    """
    if len(ref_smiles) == 0 or len(gen_smiles) == 0:
        return None

    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    fcd_model = FCD(device=device, n_jobs=n_jobs)
    # fcd_torch 的调用方式：FCD(ref=..., gen=...)
    fcd_val = float(fcd_model(ref=ref_smiles, gen=gen_smiles))
    return fcd_val


def compute_molecule_metrics(output_smiles_list, target_smiles_list):
    """
    对一整个数据集，计算：
      - VALIDITY：输出 SMILES 可以被 RDKit 解析的比例
      - EXACT：canonical SMILES 完全匹配比例
      - BLEU-4：SMILES 字符级 BLEU-4（0~100）
      - LEVENSHTEIN：平均 Levenshtein 距离（未归一化，10+ / 20+ 这种量级）
      - MACCS FTS / RDK FTS / MORGAN FTS：按 Tanimoto 相似度的平均值
      - FCD：Fréchet ChemNet Distance（ChemNet，使用 fcd_torch 实现）
    """
    assert len(output_smiles_list) == len(target_smiles_list)
    total_count = len(output_smiles_list)

    valid_count = 0
    exact_count = 0

    lev_dists = []      # 改成存“距离”（int/float），不再是 1 - d/len 的相似度
    maccs_sims = []
    rdk_sims = []
    morgan_sims = []

    gen_mols = []
    ref_mols = []

    canon_preds = []
    canon_refs = []

    for out_smi, ref_smi in zip(output_smiles_list, target_smiles_list):
        out_mol = Chem.MolFromSmiles(out_smi) if out_smi else None
        ref_mol = Chem.MolFromSmiles(ref_smi) if ref_smi else None

        # VALIDITY
        if out_mol is not None:
            valid_count += 1

        # 只有当 both valid 时才算后面的 EXACT/LEV/FTS/FCD
        if out_mol is not None and ref_mol is not None:
            can_out = Chem.MolToSmiles(out_mol, canonical=True)
            can_ref = Chem.MolToSmiles(ref_mol, canonical=True)

            canon_preds.append(can_out)
            canon_refs.append(can_ref)

            # EXACT（canonical SMILES 完全相同）
            if can_out == can_ref:
                exact_count += 1

            # Levenshtein 距离（未归一化）
            d = levenshtein_distance(can_out, can_ref)
            lev_dists.append(float(d))

            # Fingerprints & Tanimoto
            maccs1 = MACCSkeys.GenMACCSKeys(out_mol)
            maccs2 = MACCSkeys.GenMACCSKeys(ref_mol)
            rdk1 = Chem.RDKFingerprint(out_mol)
            rdk2 = Chem.RDKFingerprint(ref_mol)
            morgan1 = AllChem.GetMorganFingerprintAsBitVect(out_mol, 2, nBits=2048)
            morgan2 = AllChem.GetMorganFingerprintAsBitVect(ref_mol, 2, nBits=2048)

            maccs_sims.append(DataStructs.TanimotoSimilarity(maccs1, maccs2))
            rdk_sims.append(DataStructs.TanimotoSimilarity(rdk1, rdk2))
            morgan_sims.append(DataStructs.TanimotoSimilarity(morgan1, morgan2))

            gen_mols.append(out_mol)
            ref_mols.append(ref_mol)

    # ---- 汇总各个指标 ----
    validity = valid_count / total_count if total_count > 0 else 0.0
    exact = exact_count / total_count if total_count > 0 else 0.0

    # SMILES 字符级 BLEU-4（注意这里假定你已经实现了 mode="smiles" 的 compute_bleu_n）
    if canon_preds and canon_refs:
        bleu4 = compute_bleu_n(canon_preds, canon_refs, n=4, mode="smiles")
    else:
        bleu4 = 0.0

    # 平均 Levenshtein 距离（可能是 10+ / 20+）
    lev_mean = float(np.mean(lev_dists)) if lev_dists else None

    maccs_mean = float(np.mean(maccs_sims)) if maccs_sims else None
    rdk_mean = float(np.mean(rdk_sims)) if rdk_sims else None
    morgan_mean = float(np.mean(morgan_sims)) if morgan_sims else None

    # FCD：Fréchet ChemNet Distance
    if gen_mols and ref_mols:
        # 为了和 fcd_torch 一致，先转 canonical SMILES
        valid_gen_smiles = [Chem.MolToSmiles(m, canonical=True) for m in gen_mols]
        valid_ref_smiles = [Chem.MolToSmiles(m, canonical=True) for m in ref_mols]
        fcd_val = compute_fcd_chemnet(valid_ref_smiles, valid_gen_smiles)
    else:
        fcd_val = None

    return {
        "validity": validity,          # 0~1
        "exact": exact,                # 0~1
        "bleu4": bleu4,                # 0~100（字符级 SMILES BLEU-4）
        "levenshtein": lev_mean,       # 平均 Levenshtein 距离（未归一化）
        "maccs": maccs_mean,           # 平均 Tanimoto
        "rdk": rdk_mean,               # 平均 Tanimoto
        "morgan": morgan_mean,         # 平均 Tanimoto
        "fcd": fcd_val,                # Fréchet ChemNet Distance
    }

# -------------------------
# Collator
# -------------------------
@dataclass
class EvalPadCollator:
    pad_id: int
    padding_side: str = "left"
    def __call__(self, batch: List[Dict]):
        max_src = max(len(x["source_ids"]) for x in batch)
        max_tgt = max(len(x["target_ids"]) for x in batch)

        src_ids, src_attn = [], []
        tgt_ids, tgt_lens = [], []

        for x in batch:
            s = x["source_ids"]
            t = x["target_ids"]

            pad_src = max_src - len(s)
            pad_tgt = max_tgt - len(t)
            if self.padding_side == "left":
                src_ids.append([self.pad_id] * pad_src + s)
                src_attn.append([0] * pad_src + [1] * len(s))
                tgt_ids.append([self.pad_id] * pad_tgt + t)
            elif self.padding_side == "right":
                src_ids.append(s + [self.pad_id] * pad_src)
                src_attn.append([1] * len(s) + [0] * pad_src)
                tgt_ids.append(t + [self.pad_id] * pad_tgt)
            else:
                raise ValueError(f"Invalid padding_side: {self.padding_side}")

            tgt_lens.append(len(t)) 

        return {
            "source_ids": torch.tensor(src_ids, dtype=torch.long),
            "source_mask": torch.tensor(src_attn, dtype=torch.long),
            "target_ids": torch.tensor(tgt_ids, dtype=torch.long),
            "target_lens": torch.tensor(tgt_lens, dtype=torch.long),
            "source_text": [x["source_text"] for x in batch],
            "target_text": [x["target_text"] for x in batch],
        }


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
    if args.lora_path != "":
        base_model = PeftModel.from_pretrained(
            base_model,
            args.lora_path,
        )

    device = torch.device('cuda' if torch.cuda.is_available() else "cpu") 
    base_model.to(device)
    base_model.eval()

    # collator
    collator = EvalPadCollator(pad_id=tok.pad_token_id, padding_side=args.padding_side)

    # Datasets
    task_names = ["caption", "generation", "scaffold"]
    for task in task_names:
        test_path = os.path.join(args.test_dir, f"{task}_dataset.jsonl")
        test_ds = SFTEvalDataset(
            path=test_path,
            tokenizer=tok,
            max_len=args.max_len,
            chem_prefix=args.chem_prefix,
            chem_suffix=args.chem_suffix,
            smiles_start=args.smiles_start,
            smiles_end=args.smiles_end,
            regex=args.smiles_regex
        )
        test_loader = DataLoader(dataset=test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator)
        all_preds, all_refs = [], []
        # count = 0
        for idx, batch in tqdm(enumerate(test_loader)):
            source_ids = batch["source_ids"].to(device)
            source_masks = batch["source_mask"].to(device)
            target_ids = batch["target_ids"].to(device)

            batch_size = source_ids.size(0)
            max_source_len = source_ids.size(1)

            if task == "caption":
                outputs = base_model.generate(
                    input_ids=source_ids,
                    attention_mask=source_masks,
                    max_new_tokens=args.max_len - max_source_len,
                    # do_sample=True,
                    temperature = args.temperature,
                    top_p = args.top_p,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
            elif task in ["generation", "scaffold"]:
                smiles_end_id = tok.convert_tokens_to_ids([tok.smiles_end])[0]
                outputs = base_model.generate(
                    input_ids=source_ids,
                    attention_mask=source_masks,
                    max_new_tokens=args.max_len - max_source_len,
                    # do_sample=True,
                    temperature = args.temperature,
                    top_p = args.top_p,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=[tok.eos_token_id, smiles_end_id]
                )

            for i in range(batch_size):
                # 每个样本自己的 prompt_len
                prompt_len = source_ids.size(1)

                # 该样本生成的全部 new tokens
                # if outputs[i, -1] == tok.convert_ids_to_tokens([tok.eos_token_id])[0]:
                #     gen_seq = outputs[i, prompt_len:-1]
                # else:
                gen_seq = outputs[i, prompt_len:]

                for pre_index in range(len(gen_seq)):
                    if gen_seq[pre_index].item() != tok.pad_token_id:
                        break
                for post_index in range(len(gen_seq)-1, -1, -1):
                    if gen_seq[post_index].item() != tok.pad_token_id:
                        break
                gen_seq = gen_seq[pre_index:post_index+1]
                # gold target
                # if target_ids[i, -1] == tok.convert_ids_to_tokens([tok.eos_token_id])[0]:
                #     ref_ids = target_ids[i, :-1]
                # else:
                #     ref_ids = target_ids[i, :]
                ref_ids = target_ids[i, :]
                for pre_index in range(len(ref_ids)):
                    if ref_ids[pre_index].item() != tok.pad_token_id:
                        break
                for post_index in range(len(ref_ids)-1, -1, -1):
                    if ref_ids[post_index].item() != tok.pad_token_id:
                        break
                ref_ids = ref_ids[pre_index:post_index+1]

                # decode
                ref_text = tok.decode(
                    ref_ids.tolist()
                )
                if task in ["generation", "scaffold"]:
                    pred_text = tok.decode(
                        [tok.bos_token_id] + gen_seq.tolist() + [tok.eos_token_id]
                    )
                else:
                    pred_text = tok.decode(
                        [tok.bos_token_id] + gen_seq.tolist()
                    )
                # print("ref_text:", ref_text)
                # print("pred_text:", pred_text)
                all_refs.append(ref_text)
                all_preds.append(pred_text)
        gen_df = pd.DataFrame({
            "target": all_refs,
            "prediction": all_preds,
        })
        gen_out_path = os.path.join(args.output_dir, f"step1_eval_zeroshot_{task}_predictions.csv")
        os.makedirs(args.output_dir, exist_ok=True)
        gen_df.to_csv(gen_out_path, index=False)
            # count += 1
            # if count % 10 == 0:
            #     break
        # print("all preds:", all_preds)
        # print("all refs:", all_refs)
        if task == "caption":
            rouge_scores = compute_rouge_all(all_preds, all_refs)
            bleu2 = compute_bleu_n(all_preds, all_refs, n=2)
            bleu4 = compute_bleu_n(all_preds, all_refs, n=4)
            meteor = compute_meteor(all_preds, all_refs)

            caption_metrics = {
                "rouge1": rouge_scores["rouge1"],
                "rouge2": rouge_scores["rouge2"],
                "rougeL": rouge_scores["rougeL"],
                "bleu2": bleu2,
                "bleu4": bleu4,
                "meteor": meteor,
            }

            print(
                f"[{task}] ROUGE-1: {rouge_scores['rouge1']:.4f}, "
                f"ROUGE-2: {rouge_scores['rouge2']:.4f}, "
                f"ROUGE-L: {rouge_scores['rougeL']:.4f}, "
                f"BLEU-2: {bleu2:.2f}, "
                f"BLEU-4: {bleu4:.2f}, "
                f"METEOR: {meteor:.2f}"
            )
            os.makedirs(args.output_dir, exist_ok=True)
            out_path = os.path.join(args.output_dir, f"step1_eval_zeroshot_{task}.json")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(caption_metrics, f, ensure_ascii=False, indent=2)

        elif task in ["generation", "scaffold"]:
            pattern = re.compile(r"<SMILES>(.*?)</SMILES>", re.DOTALL)
            output_smiles_list = [pattern.search(pred).group(1).strip() if pattern.search(pred) else "" for pred in all_preds]
            target_smiles_list = [pattern.search(ref).group(1).strip() if pattern.search(ref) else "" for ref in all_refs]

            mol_metrics = compute_molecule_metrics(output_smiles_list, target_smiles_list)

            print(
                f"[{task}] "
                f"VALIDITY: {mol_metrics['validity']:.4f}, "
                f"EXACT: {mol_metrics['exact']:.4f}, "
                f"BLEU-4: {mol_metrics['bleu4']:.2f}, "
                f"LEVENSHTEIN: {0.0 if mol_metrics['levenshtein'] is None else mol_metrics['levenshtein']:.4f}, "
                f"MACCS_FTS: {0.0 if mol_metrics['maccs'] is None else mol_metrics['maccs']:.4f}, "
                f"RDK_FTS: {0.0 if mol_metrics['rdk'] is None else mol_metrics['rdk']:.4f}, "
                f"MORGAN_FTS: {0.0 if mol_metrics['morgan'] is None else mol_metrics['morgan']:.4f}, "
                f"FCD: {0.0 if mol_metrics['fcd'] is None else mol_metrics['fcd']:.4f}"
            )

            os.makedirs(args.output_dir, exist_ok=True)
            out_path = os.path.join(args.output_dir, f"step1_eval_zeroshot_{task}.json")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(mol_metrics, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--tokenizer_dir", type=str, default="tokenizer/aggregated_tokenizer")
    parser.add_argument("--model_path", type=str, default="/data2/zengyu/models/Llama-2-7B-hf")
    parser.add_argument("--lora_path", type=str, default="")
    parser.add_argument("--test_dir", type=str, default="data/step1_sft/test")
    parser.add_argument("--log_dir", type=str, default="log/step1_sft")
    parser.add_argument("--output_dir", type=str, default="checkpoint/step1_sft")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--padding_side", type=str, default="left", choices=["left", "right"])
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_len", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--num_beams", type=int, default=5)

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
