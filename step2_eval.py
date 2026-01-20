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
import re
import json
import math
import argparse
import random
import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM
from transformers import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
from transformers.trainer_pt_utils import get_parameter_names
from transformers import Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model, PeftModel

from tokenizer.aggregated_tokenizer import SmilesAwareTokenizer
# from dataset.step1_sft_dataset import SFTDataset
from dataset.step2_grpo_dataset import GRPOEvalDataset, SOFT_THRESHOLD_TASK_DICT, HARD_THRESHOLD_TASK_DICT
from utils.smiles_utils import (
    rewrite_smiles_spans, collect_chem_token_ids,
    DEFAULT_PREFIX, DEFAULT_SUFFIX, DEFAULT_SMILES_START, DEFAULT_SMILES_END,
    DEFAULT_SMILES_REGEX
)
# from utils.model_utils import (
#     SplitEmbedding, SplitLMHead,
#     install_split_embeddings, build_optimizer_for_split
# )

import rdkit
from rdkit import Chem
from rdkit.Chem import QED
from rdkit.Chem import AllChem, DataStructs
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem import BRICS
from rdkit import RDLogger

lg = RDLogger.logger()
lg.setLevel(RDLogger.CRITICAL)


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.random.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class EvalPadCollator:
    pad_id: int
    padding_side: str = "left"
    def __call__(self, batch: List[Dict]):
        L = max(len(x["input_ids"]) for x in batch)
        input_ids, attn = [], []
        for x in batch:
            n = len(x["input_ids"])
            pad_n = L - n
            if self.padding_side == "left":
                input_ids.append([self.pad_id]*pad_n + x["input_ids"])
                attn.append([0]*pad_n + [1]*n)
            elif self.padding_side == "right":
                input_ids.append(x["input_ids"] + [self.pad_id]*pad_n)
                attn.append([1]*n + [0]*pad_n)
            else:
                raise ValueError(f"Invalid padding_side: {self.padding_side}")
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "source": [x["source"] for x in batch],
        }


def murcko_scaffold_with_attachments(smiles: str, generic: bool=False, isomeric: bool=True):
    """
    Input:
        smiles: input molecule SMILES
        generic: whether to use MakeScaffoldGeneric to generalize scaffold atoms/bonds
        isomeric: whether to keep stereochemistry information in output SMILES
    Output:
        scaffold_smi_with_star: Murcko scaffold SMILES with attachment points [*]
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if not mol:
            raise ValueError("Invalid SMILES")

        # 1) Generate the Murcko scaffold (framework of rings and linkers)
        core = MurckoScaffold.GetScaffoldForMol(mol)
        if core is None or core.GetNumAtoms() == 0:
            # If no scaffold is found, return ""
            return ""

        if generic:
            # Convert scaffold into a generic form (all atoms → C, all bonds → single)
            core = MurckoScaffold.MakeScaffoldGeneric(core)

        # 2) Map the scaffold back onto the original molecule
        #    substructure match gives mapping: core atom index → original mol atom index
        matches = mol.GetSubstructMatches(core, useChirality=isomeric)
        if not matches:
            # If mapping fails, just return the scaffold itself
            return Chem.MolToSmiles(core, isomericSmiles=isomeric)
        match = matches[0]
        coreAtomInMol = set(match)  # set of atom indices in the original mol that belong to scaffold

        # Build mapping: original mol atom index → core atom index
        molIdx_to_coreIdx = {mol_idx: core_idx for core_idx, mol_idx in enumerate(match)}

        # 3) Identify bonds between scaffold atoms and non-scaffold atoms in the original molecule
        attach_counts = {}  # record how many attachment points each core atom should have
        for bond in mol.GetBonds():
            a = bond.GetBeginAtomIdx()
            b = bond.GetEndAtomIdx()
            a_in = a in coreAtomInMol
            b_in = b in coreAtomInMol
            if a_in ^ b_in:  # XOR: one atom is in scaffold, the other is not
                core_mol_idx = a if a_in else b
                core_atom_idx = molIdx_to_coreIdx.get(core_mol_idx, None)
                if core_atom_idx is not None:
                    attach_counts[core_atom_idx] = attach_counts.get(core_atom_idx, 0) + 1

        # 4) For each connection, add a dummy atom [*] onto the scaffold atom
        rw = Chem.RWMol(core)
        for core_atom_idx, nstar in attach_counts.items():
            for _ in range(nstar):
                star = Chem.Atom(0)  # atomic number 0 = dummy atom [*]
                star_idx = rw.AddAtom(star)
                rw.AddBond(core_atom_idx, star_idx, order=Chem.BondType.SINGLE)

        # 5) Convert back to SMILES
        mol_with_star = rw.GetMol()
        Chem.SanitizeMol(mol_with_star, catchErrors=True)  # clean up valence/aromaticity issues
        scaffold_smi_with_star = Chem.MolToSmiles(mol_with_star, isomericSmiles=isomeric)
    except Exception as e:
        print(f"Error processing SMILES {smiles}: {e}")
        scaffold_smi_with_star = ""

    return scaffold_smi_with_star


def brics_scaffold_with_attachments(smiles: str, isomeric: bool=True):
    """
    Input: 
        - smiles: SMILES string
        - isomeric: Whether to consider stereochemistry in the output SMILES
    Output:
        - scaffold_smi: BRICS scaffold SMILES with dummy atoms [*] at cleavage points
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError("Invalid SMILES")

        # 1) Identify BRICS bonds to be cleaved
        brics_bonds = BRICS.FindBRICSBonds(mol)
        bond_indices = []
        dummy_labels = []

        for (a_idx, b_idx), (a_lab, b_lab) in brics_bonds:
            bond = mol.GetBondBetweenAtoms(a_idx, b_idx)
            bond_indices.append(bond.GetIdx())
            # For each cleaved bond, add a pair of dummy atoms with BRICS labels
            dummy_labels.append((int(a_lab), int(b_lab)))

        # 2) If no BRICS bonds are found, return ""
        if not bond_indices:
            scaffold_smi = Chem.MolToSmiles(mol, isomericSmiles=isomeric)
            brics_frags = sorted(BRICS.BRICSDecompose(mol))
            return ""

        # 3) Cleave the bonds and insert dummy atoms [*] with BRICS labels
        broken = Chem.FragmentOnBonds(
            mol,
            bondIndices=bond_indices,
            addDummies=True,
            dummyLabels=dummy_labels
        )

        # Scaffold SMILES: molecule broken at BRICS bonds with [*] dummy atoms
        scaffold_smi = Chem.MolToSmiles(broken, isomericSmiles=isomeric)
    except Exception as e:
        print(f"Error processing SMILES {smiles}: {e}")
        scaffold_smi = ""

    return scaffold_smi


def get_scaffold(smiles: str, max_length: int = 1000) -> str:
    if len(smiles) <= max_length:
        return (murcko_scaffold_with_attachments(smiles) or brics_scaffold_with_attachments(smiles) or "")
        # return (murcko_scaffold_with_attachments(smiles) or "")
    else:
        return ""
    

def compute_properties(mol, prop_names: List[str]) -> Dict[str, float]:
    """用 RDKit 计算一些基础性质。根据需要自行增删。"""
    ACCESSIBLE_PROPS = {"logP", "TPSA", "QED", "HBD", "HBA"}
    if mol is None:
        return {name: None for name in ACCESSIBLE_PROPS}

    prop_dict = {}
    if "QED" in prop_names:
        prop_dict["QED"] = QED.qed(mol)
    if "TPSA" in prop_names:
        prop_dict["TPSA"] = Descriptors.TPSA(mol)
    if "HBA" in prop_names:
        prop_dict["HBA"] = Descriptors.NumHAcceptors(mol)
    if "HBD" in prop_names:
        prop_dict["HBD"] = Descriptors.NumHDonors(mol)
    if "logP" in prop_names:
        prop_dict["logP"] = Descriptors.MolLogP(mol)
    return prop_dict


def eval_single_generation(orig_props: Dict[str, float], gen_props: Dict[str, float], objectives: Dict) -> Tuple[bool, Dict[str, Any]]:
    """
    评估单个生成结果的性质改善情况。
    返回一个字典，包含每个目标性质的改善情况。
    """
    flag = True
    results = {}
    for obj_cfg in objectives:
        prop_key = obj_cfg["prop_key"]
        direction = obj_cfg["direction"]
        threshold = obj_cfg["threshold"]

        orig_value = float(orig_props[prop_key])
        gen_value = float(gen_props[prop_key])

        if direction == "increase":
            is_success = gen_value - orig_value - threshold > 0
        elif direction == "decrease":
            is_success = orig_value - gen_value - threshold > 0
        else:
            raise ValueError(f"Unknown direction: {direction}")
        
        flag = flag and is_success
        results[prop_key] = {
            "orig_value": orig_value,
            "gen_value": gen_value,
            "direction": direction,
            "threshold": threshold,
            "success": is_success,
        }
    
    return flag, results


def eval_metrics(generation_dict: Dict, objectives: Dict) -> Tuple[float, float, Dict[str, float]]:
    prop_names = [cfg["prop_key"] for cfg in objectives]

    success_count, scaffold_match_count, total_count = 0, 0, 0

    metrics_info_dict = {}
    for input_smi, gen_smi_list in generation_dict.items():
        input_mol = Chem.MolFromSmiles(input_smi)
        input_scaffold = get_scaffold(input_smi)
        if input_mol is None:
            metrics_info_dict[input_smi] = {
                "details": [],
                "reason": "Input SMILES is invalid."
            }
        total_count += 1
        metrics_list = []
        success_flag, scaffold_flag = False, False
        for gen_smi in gen_smi_list:
            gen_mol = Chem.MolFromSmiles(gen_smi)
            if gen_mol is None or gen_smi == "":
                metrics_list.append({
                    "output_smiles": gen_smi,
                    "properties": {},
                    "reason": "Generated SMILES is invalid."
                })
                continue

            orig_props = compute_properties(input_mol, prop_names)
            gen_props = compute_properties(gen_mol, prop_names)
            is_success, eval_result = eval_single_generation(orig_props, gen_props, objectives)
            if is_success:
                if not success_flag:
                    success_count += 1
                    success_flag = True
                metrics_list.append({
                    "output_smiles": gen_smi,
                    "properties": eval_result,
                    "success": is_success,
                    "reason": "success"
                })
            else:
                metrics_list.append({
                    "output_smiles": gen_smi,
                    "properties": eval_result,
                    "success": is_success,
                    "reason": "Property improvement not met."
                })
                output_scaffold = get_scaffold(gen_smi)
                if input_scaffold == output_scaffold and input_scaffold != "":
                    if not scaffold_flag:
                        scaffold_match_count += 1
                        scaffold_flag = True
        metrics_info_dict[input_smi] = metrics_list
    return float(success_count) / total_count, float(scaffold_match_count) / total_count, metrics_info_dict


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
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )

    # 2. 加载 step2 GRPO 训练得到的 LoRA adapter
    #   例如: --lora_path checkpoint/step2_grpo/step_100/adapter
    if args.lora_path is not None:
        peft_model = PeftModel.from_pretrained(
            base_model,
            args.lora_path,
        )
    else:
        peft_model = base_model
    
    device = torch.device('cuda' if torch.cuda.is_available() else "cpu") 
    peft_model.to(device)
    peft_model.eval()

    collator = EvalPadCollator(pad_id=tok.pad_token_id, padding_side=args.padding_side)

    # Dataset & Sampler
    TASK_DICT = {}
    for soft_task_id_str, soft_objectives in SOFT_THRESHOLD_TASK_DICT.items():
        TASK_DICT[f"{soft_task_id_str}_soft"] = soft_objectives
    for hard_task_id_str, hard_objectives in HARD_THRESHOLD_TASK_DICT.items():
        TASK_DICT[f"{hard_task_id_str}_hard"] = hard_objectives

    general_result_dict = {}
    for task_id_str, objectives in TASK_DICT.items():
        test_jsonl_path = os.path.join(args.test_dir, f"test_{task_id_str}.jsonl")
        test_ds = GRPOEvalDataset(
            jsonl_path=test_jsonl_path,
            objectives=objectives,
            tokenizer=tok,
            max_len=args.max_len,
            chem_prefix=args.chem_prefix,
            chem_suffix=args.chem_suffix,
            smiles_start=args.smiles_start,
            smiles_end=args.smiles_end,
            regex=args.smiles_regex,
        )
        test_loader = DataLoader(dataset=test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator)

        generation_dict = {}
        pattern = re.compile(r"<SMILES>(.*?)</SMILES>", re.DOTALL)
        for batch in tqdm(test_loader, desc=f"Evaluating Task {task_id_str}"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            source = batch["source"]

            batch_size = input_ids.size(0)
            max_source_len = input_ids.size(1)
            
            smiles_end_id = tok.convert_tokens_to_ids([tok.smiles_end])[0]
            outputs = peft_model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=min(args.max_len - max_source_len, args.max_new_tokens),
                do_sample=True,
                temperature = args.temperature,
                top_p = args.top_p,
                num_beams = args.num_beams,
                num_return_sequences = args.num_return_sequences,
                repetition_penalty=args.repeat_penalty,
                pad_token_id=tok.pad_token_id,
                eos_token_id=[tok.eos_token_id, smiles_end_id],
            )
            outputs = outputs.view(batch_size, args.num_return_sequences, -1)
            for i in range(batch_size):
                # 每个样本自己的 prompt_len
                prompt_len = input_ids.size(-1)
                generation_dict[source[i]["smiles"]] = []
                for j in range(args.num_return_sequences):
                    # 该样本生成的全部 new tokens
                    gen_seq = outputs[i, j, prompt_len:]
                    for pre_index in range(len(gen_seq)):
                        if gen_seq[pre_index].item() != tok.pad_token_id:
                            break
                    for post_index in range(len(gen_seq)-1, -1, -1):
                        if gen_seq[post_index].item() != tok.pad_token_id:
                            break
                    gen_seq = gen_seq[pre_index:post_index+1]
                    pred_text = tok.decode(
                        [tok.bos_token_id] + gen_seq.tolist() + [tok.eos_token_id]
                    )
                    try:
                        gen_smi = pattern.search(pred_text).group(1).strip()
                    except:
                        gen_smi = ""
                    generation_dict[source[i]["smiles"]].append(gen_smi)

        success_rate, scaffold_match_rate, details_dict = eval_metrics(generation_dict, objectives)
        general_result_dict[task_id_str] = {
            "success_rate": success_rate,
            "scaffold_match_rate": scaffold_match_rate,
        }
        # Save detailed results
        detail_output_path = os.path.join(args.output_dir, f"eval_details_{task_id_str}.json")
        os.makedirs(args.output_dir, exist_ok=True)
        with open(detail_output_path, "w") as fout:
            json.dump(details_dict, fout, indent=4)
        print(f"Task {task_id_str}: Success Rate = {success_rate:.4f}, Scaffold Match Rate = {scaffold_match_rate:.4f}")
    # Save general results
    general_output_path = os.path.join(args.output_dir, f"eval_general_results.json")
    with open(general_output_path, "w") as fout:
        json.dump(general_result_dict, fout, indent=4)
    print("General evaluation results saved.")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--tokenizer_dir", type=str, default="tokenizer/aggregated_tokenizer")
    parser.add_argument("--model_path", type=str, default="/data2/zengyu/models/Llama-2-7B-hf")
    parser.add_argument("--lora_path", type=str, default="/data2/zengyu/models/Llama-2-7B-hf")
    parser.add_argument("--test_dir", type=str, default="data/step1_sft/test")
    parser.add_argument("--log_dir", type=str, default="log/step1_sft")
    parser.add_argument("--output_dir", type=str, default="checkpoint/step1_sft")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--padding_side", type=str, default="left", choices=["left", "right"])
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--max_len", type=int, default=1024)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--num_beams", type=int, default=10)
    parser.add_argument("--num_return_sequences", type=int, default=5)
    parser.add_argument("--repeat_penalty", type=float, default=1.5)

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
