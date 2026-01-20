# step2_grpo_train_online.py
# -*- coding: utf-8 -*-

import os
import sys
import json
import math
import argparse
import random
import re
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional

import numpy as np
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler

import deepspeed
from transformers import AutoModelForCausalLM, PreTrainedTokenizerBase, get_cosine_schedule_with_warmup
from transformers.trainer_pt_utils import get_parameter_names

from peft import LoraConfig, get_peft_model, PeftModel

from tokenizer.aggregated_tokenizer import SmilesAwareTokenizer
from dataset.step2_grpo_dataset import GroupOnlineDataset, collate_groups
from utils.smiles_utils import (
    DEFAULT_PREFIX, DEFAULT_SUFFIX,
    DEFAULT_SMILES_START, DEFAULT_SMILES_END,
    DEFAULT_SMILES_REGEX,
)

from rdkit import Chem
from rdkit.Chem import QED
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem import BRICS
from rdkit import RDLogger

_lg = RDLogger.logger()
_lg.setLevel(RDLogger.CRITICAL)


def compute_properties(mol):
    """同 cluster_filter_v2.py：logP / TPSA / QED / HBD / HBA"""
    qed = QED.qed(mol)
    tpsa = Descriptors.TPSA(mol)
    hba = Descriptors.NumHAcceptors(mol)
    hbd = Descriptors.NumHDonors(mol)
    logp = Descriptors.MolLogP(mol)
    return {
        "logP": float(logp),
        "TPSA": float(tpsa),
        "QED": float(qed),
        "HBD": int(hbd),
        "HBA": int(hba),
    }


def murcko_scaffold_with_attachments(smiles: str, generic: bool = False, isomeric: bool = True):
    """
    从 cluster_filter_v2.py 拷贝：Murcko scaffold + attachment dummy atoms [*]
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if not mol:
            raise ValueError("Invalid SMILES")

        core = MurckoScaffold.GetScaffoldForMol(mol)
        if core is None or core.GetNumAtoms() == 0:
            return ""

        if generic:
            core = MurckoScaffold.MakeScaffoldGeneric(core)

        matches = mol.GetSubstructMatches(core, useChirality=isomeric)
        if not matches:
            return Chem.MolToSmiles(core, isomericSmiles=isomeric)

        match = matches[0]
        coreAtomInMol = set(match)
        molIdx_to_coreIdx = {mol_idx: core_idx for core_idx, mol_idx in enumerate(match)}

        attach_counts = {}
        for bond in mol.GetBonds():
            a = bond.GetBeginAtomIdx()
            b = bond.GetEndAtomIdx()
            a_in = a in coreAtomInMol
            b_in = b in coreAtomInMol
            if a_in ^ b_in:
                core_mol_idx = a if a_in else b
                core_atom_idx = molIdx_to_coreIdx.get(core_mol_idx, None)
                if core_atom_idx is not None:
                    attach_counts[core_atom_idx] = attach_counts.get(core_atom_idx, 0) + 1

        rw = Chem.RWMol(core)
        for core_atom_idx, nstar in attach_counts.items():
            for _ in range(nstar):
                star = Chem.Atom(0)
                star_idx = rw.AddAtom(star)
                rw.AddBond(core_atom_idx, star_idx, order=Chem.BondType.SINGLE)

        mol_with_star = rw.GetMol()
        Chem.SanitizeMol(mol_with_star, catchErrors=True)
        scaffold_smi_with_star = Chem.MolToSmiles(mol_with_star, isomericSmiles=isomeric)
    except Exception:
        scaffold_smi_with_star = ""

    return scaffold_smi_with_star


def brics_scaffold_with_attachments(smiles: str, isomeric: bool = True):
    """
    从 cluster_filter_v2.py 拷贝：BRICS scaffold + dummy atoms [*]
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError("Invalid SMILES")

        brics_bonds = BRICS.FindBRICSBonds(mol)
        bond_indices = []
        dummy_labels = []
        for (a1, a2), (l1, l2) in brics_bonds:
            bond = mol.GetBondBetweenAtoms(a1, a2)
            if bond is None:
                continue
            bond_indices.append(bond.GetIdx())
            dummy_labels.append((l1, l2))

        if not bond_indices:
            return ""

        broken = Chem.FragmentOnBonds(
            mol,
            bondIndices=bond_indices,
            addDummies=True,
            dummyLabels=dummy_labels
        )
        scaffold_smi = Chem.MolToSmiles(broken, isomericSmiles=isomeric)
    except Exception:
        scaffold_smi = ""

    return scaffold_smi


def get_scaffold(smiles: str, max_length: int = 1000) -> str:
    """同 cluster_filter_v2.py"""
    if len(smiles) <= max_length:
        return (murcko_scaffold_with_attachments(smiles) or brics_scaffold_with_attachments(smiles) or "")
    return ""


def compute_multi_objective_reward(
    src: Dict[str, Any],
    cand: Dict[str, Any],
    scaffold_smi: str,
    objectives: List[Dict[str, Any]],
    prop_scales: Dict[str, Dict[str, float]],
    w_scf: float = 1.0,
    tol_frac: float = 0.05,
    sub_threshold_discount: float = 0.5,
    global_neg_discount: float = 0.2,
) -> Tuple[float, Dict[str, Any]]:
    """
    从 cluster_filter_v2.py 复刻：scaffold + 多属性方向/阈值/局部折扣/全局折扣
    """
    # ---- 1) scaffold reward ----
    scf_src = src.get("scaffold", None)
    scf_cand = cand.get("scaffold", None)
    if scf_src is None or scf_cand is None:
        r_scf = -1.0
    else:
        r_scf = 1.0 if scf_src == scf_cand == scaffold_smi else -1.0

    # ---- 2) per-property base reward ----
    per_prop: Dict[str, Dict[str, Any]] = {}
    has_negative = False

    for obj in objectives:
        prop_key = obj["prop_key"]
        direction = obj.get("direction", "increase")
        weight = float(obj.get("weight", 1.0))
        threshold = float(obj.get("threshold", 0.0))

        src_p = float(src["props"][prop_key])
        cand_p = float(cand["props"][prop_key])

        if direction == "increase":
            delta_eff = cand_p - src_p
        elif direction == "decrease":
            delta_eff = src_p - cand_p
        else:
            delta_eff = 0.0

        if prop_key in prop_scales:
            delta_scale = float(prop_scales[prop_key].get("delta_scale", 1.0))
        else:
            delta_scale = 1.0
        delta_scale = max(delta_scale, 1e-6)

        r_norm = float(np.clip(delta_eff / delta_scale, -1.0, 1.0))
        tol = tol_frac * delta_scale

        if abs(delta_eff) < tol:
            r_base = 0.0
            case = "zero"
        elif delta_eff < 0:
            r_base = r_norm
            case = "neg"
            has_negative = True
        else:
            if delta_eff <= threshold:
                r_base = r_norm * sub_threshold_discount
                case = "pos_sub_threshold"
            else:
                r_base = r_norm
                case = "pos_good"

        per_prop[prop_key] = {
            "direction": direction,
            "weight": weight,
            "threshold": threshold,
            "src": src_p,
            "cand": cand_p,
            "delta_eff": float(delta_eff),
            "delta_scale": float(delta_scale),
            "tol": float(tol),
            "case": case,
            "r_base": float(r_base),
        }

    # ---- 3) global discount if any negative prop ----
    total_prop_reward = 0.0
    raw_weights = 0.0
    for prop_key, info in per_prop.items():
        r_base = float(info["r_base"])
        weight = float(info["weight"])

        if has_negative and r_base > 0.0:
            r_final = r_base * global_neg_discount
        else:
            r_final = r_base

        contrib = weight * r_final
        info["r_final"] = float(r_final)
        info["contrib"] = float(contrib)

        raw_weights += abs(weight)
        total_prop_reward += contrib

    total_prop_reward = float(total_prop_reward) / raw_weights if raw_weights > 0 else 0.0
    total_reward = w_scf * r_scf + total_prop_reward

    reward_detail = {
        "r_scf": float(r_scf),
        "total_prop_reward": float(total_prop_reward),
        "per_prop": per_prop,
        "has_negative_prop": bool(has_negative),
    }
    return float(total_reward), reward_detail


# =========================
#   Online SMILES parsing (supports <smi:X> tokens)
# =========================

_SMI_TOKEN_RE = re.compile(r"<smi:([^>]+)>")

def extract_smiles_from_generated_text(
    gen_text: str,
    smiles_start: str = "<SMILES>",
    smiles_end: str = "</SMILES>",
) -> Optional[str]:
    """
    gen_text：只建议传“生成部分”的 decode（不含prompt）
    支持两类：
      1) <SMILES>CCO</SMILES>
      2) <SMILES><smi:C><smi:C><smi:O></SMILES>  -> CCO
    """
    if gen_text is None:
        return None

    s = gen_text.rfind(smiles_start)
    if s >= 0:
        s2 = s + len(smiles_start)
        e = gen_text.find(smiles_end, s2)
        if e < 0:
            return None
        inner = gen_text[s2:e].strip()
    else:
        # fallback: try to rebuild from <smi:...> tokens
        toks = _SMI_TOKEN_RE.findall(gen_text)
        if not toks:
            return None
        inner = "".join(toks)

    # convert <smi:X> tokens if present
    toks = _SMI_TOKEN_RE.findall(inner)
    if toks:
        smi = "".join(toks)
    else:
        smi = inner

    smi = smi.replace(" ", "").replace("\n", "").replace("\t", "")
    # remove accidental special tokens remnants
    smi = smi.replace("<s>", "").replace("</s>", "")
    return smi if smi else None


# =========================
#   Utils
# =========================

def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def is_main_process():
    return (not dist.is_initialized()) or dist.get_rank() == 0


def save_hf_checkpoint(model_engine, tokenizer, save_dir: str):
    """
    在使用 DeepSpeed 的情况下，额外保存一份 HF 格式的 checkpoint。
    - 对 ZeRO-0/1/2：直接 model_engine.module.save_pretrained 即可
    - 对 ZeRO-3：需要用 deepspeed.zero.GatheredParameters 收集参数再保存
    """
    # 只让主进程真正写文件
    if not is_main_process():
        return

    os.makedirs(save_dir, exist_ok=True)

    # 拿到底层 HF 模型（一般是 model_engine.module）
    model = model_engine.module if hasattr(model_engine, "module") else model_engine

    # 获取 ZeRO stage（没有则默认为 0）
    stage = getattr(model_engine, "zero_optimization_stage", 0)

    if stage == 3:
        # ZeRO-3: 参数是分片的，需要 GatheredParameters
        from deepspeed import zero

        # 注意：这里必须把所有参数都放进 GatheredParameters 中
        params = [p for p in model.parameters()]
        # 只在 rank 0 聚合后保存
        with zero.GatheredParameters(params, modifier_rank=0):
            if is_main_process():
                model.save_pretrained(save_dir, safe_serialization=True)
    else:
        # ZeRO-0/1/2: 参数在每个 rank 都是完整的，直接保存就行
        model.save_pretrained(save_dir, safe_serialization=True)

    # tokenizer 一般不受 ZeRO 影响，直接在主进程保存
    if tokenizer is not None and is_main_process():
        tokenizer.save_pretrained(save_dir)


def save_peft_adapter(model_engine, tokenizer, save_dir: str):
    """
    在 DeepSpeed + PEFT (LoRA) 的训练中，额外保存一份 LoRA adapter：
    - 会在 save_dir 下生成 adapter_config.json + adapter_model.safetensors
    - 之后可以用 PeftModel.from_pretrained(base_model, save_dir) 直接加载
    """
    import deepspeed
    from deepspeed import zero

    if not is_main_process():
        return

    os.makedirs(save_dir, exist_ok=True)

    # model_engine.module 通常就是 PeftModel
    peft_model = model_engine.module if hasattr(model_engine, "module") else model_engine

    # ZeRO stage：0/1/2 可以直接存，3 需要 gather 一下参数
    stage = getattr(model_engine, "zero_optimization_stage", 0)

    if stage == 3:
        # 只需要 LoRA 的可训练参数（节省内存）
        trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
        with zero.GatheredParameters(trainable_params, modifier_rank=0):
            if is_main_process():
                peft_model.save_pretrained(save_dir, safe_serialization=True)
    else:
        peft_model.save_pretrained(save_dir, safe_serialization=True)

    if tokenizer is not None and is_main_process():
        tokenizer.save_pretrained(save_dir)


def build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> AdamW:
    decay_parameters = get_parameter_names(model, [nn.LayerNorm])
    decay_parameters = [n for n in decay_parameters if "bias" not in n]

    decay_params, no_decay_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n in decay_parameters:
            decay_params.append(p)
        else:
            no_decay_params.append(p)

    return AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )


# =========================
#   Online reward scorer (uses cluster_filter_v2 logic)
# =========================

def compute_online_reward_single(
    meta: Dict[str, Any],
    gen_text_only: str,
    prop_scales: Dict[str, Dict[str, float]],
    smiles_start: str,
    smiles_end: str,
    w_scf: float,
    tol_frac: float,
    sub_threshold_discount: float,
    global_neg_discount: float,
) -> Tuple[float, Dict[str, Any]]:
    """
    返回 (reward, detail)
    """
    detail: Dict[str, Any] = {}

    cand_smiles = extract_smiles_from_generated_text(gen_text_only, smiles_start=smiles_start, smiles_end=smiles_end)
    if cand_smiles is None:
        return -3.0, {"error": "no_smiles_found"}

    mol = Chem.MolFromSmiles(cand_smiles)
    if mol is None:
        return -2.0, {"error": "invalid_smiles", "cand_smiles": cand_smiles}

    cand_props = compute_properties(mol)
    cand_scaffold = get_scaffold(cand_smiles)

    # src scaffold：在线组里直接用 group["scaffold"]（这就是 src 的 scaffold）
    scaffold_smi = meta["scaffold"]
    src = {
        "smiles": meta["source"]["smiles"],
        "props": meta["source"]["props"],
        "scaffold": scaffold_smi,
    }
    cand = {
        "smiles": cand_smiles,
        "props": cand_props,
        "scaffold": cand_scaffold,
    }
    objectives = meta["objectives"]

    # 防呆：若目标属性不在 props 里，直接给负分
    for obj in objectives:
        k = obj["prop_key"]
        if k not in src["props"] or k not in cand["props"]:
            return -1.0, {"error": "missing_prop_key", "prop_key": k}

    r, rdetail = compute_multi_objective_reward(
        src=src,
        cand=cand,
        scaffold_smi=scaffold_smi,
        objectives=objectives,
        prop_scales=prop_scales,
        w_scf=w_scf,
        tol_frac=tol_frac,
        sub_threshold_discount=sub_threshold_discount,
        global_neg_discount=global_neg_discount,
    )
    detail.update(rdetail)
    detail["cand_smiles"] = cand_smiles
    detail["cand_scaffold"] = cand_scaffold
    return float(r), detail


def compute_online_rewards_batch(
    metas_expanded: List[Dict[str, Any]],
    gen_text_list: List[str],
    prop_scales: Dict[str, Dict[str, float]],
    smiles_start: str,
    smiles_end: str,
    w_scf: float,
    tol_frac: float,
    sub_threshold_discount: float,
    global_neg_discount: float,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    rs = []
    bad = 0
    scf_ok = 0
    for meta, gt in zip(metas_expanded, gen_text_list):
        r, info = compute_online_reward_single(
            meta=meta,
            gen_text_only=gt,
            prop_scales=prop_scales,
            smiles_start=smiles_start,
            smiles_end=smiles_end,
            w_scf=w_scf,
            tol_frac=tol_frac,
            sub_threshold_discount=sub_threshold_discount,
            global_neg_discount=global_neg_discount,
        )
        rs.append(r)
        if r <= -0.999:
            bad += 1
        if isinstance(info, dict) and ("r_scf" in info) and (info["r_scf"] > 0):
            scf_ok += 1

    rewards = torch.tensor(rs, dtype=torch.float32)
    stats = {
        "reward_bad_frac": float(bad / max(1, len(rs))),
        "scaffold_ok_frac": float(scf_ok / max(1, len(rs))),
        "reward_mean": float(np.mean(rs) if rs else 0.0),
    }
    return rewards, stats


# =========================
#   Loss: Online GRPO/PPO (clip + sampled-action KL)
# =========================

def compute_grpo_loss_online(
    model_engine: nn.Module,
    batch: Dict[str, torch.Tensor],
    clip_eps: float = 0.2,
    kl_beta: float = 1e-3,
    sft_coef: float = 0.0,
    ent_coef: float = 0.0,
    adv_norm: bool = False,
    max_log_ratio: float = 20.0,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Online GRPO/PPO-style loss (faster version):
      - PPO clip on token-level chosen logp vs old_token_logp
      - KL sampled-action estimator: E_{y~pi}[ log pi(y) - log ref(y) ]  (no full-vocab KL)
      - Optional entropy bonus (disabled by default; computing entropy requires full-vocab exp)
      - Optional SFT NLL stabilizer

    Speed improvements:
      1) old_token_logp is OPTIONAL. If not provided, we set old_token_logp = token_logp.detach()
         (for the first PPO epoch) and cache it into batch for later PPO epochs.
      2) KL uses sampled-action estimator (token_logp - ref_token_logp), avoiding full-vocab KL.
    """

    input_ids = batch["input_ids"]                    # (N, L)
    attention_mask = batch["attention_mask"]          # (N, L)
    answer_mask = batch["labels"]                     # (N, L) 0/1
    group_indices = batch["group_indices"]            # (N,)
    rewards = batch["rewards"]                        # (N,)

    # old_token_logp may be absent (we will lazily create it on first PPO epoch)
    old_token_logp = batch.get("old_token_logp", None)  # (N, L-1) or None

    N, L = input_ids.shape

    out = model_engine(input_ids=input_ids, attention_mask=attention_mask)
    logits = out.logits                               # (N, L, V)

    shift_logits = logits[:, :-1, :]                  # (N, L-1, V)
    shift_labels = input_ids[:, 1:]                   # (N, L-1)
    shift_ans = answer_mask[:, 1:]                    # (N, L-1)
    shift_attn = attention_mask[:, 1:]                # (N, L-1)

    effective_mask = (shift_ans > 0) & (shift_attn > 0)
    mask_f = effective_mask.float()
    denom = mask_f.sum().clamp_min(1.0)

    logp_cur_full = F.log_softmax(shift_logits, dim=-1)  # (N, L-1, V)
    token_logp = logp_cur_full.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)  # (N, L-1)

    # lazily fill old_token_logp (first PPO epoch on these rollouts)
    old_from_cur = False
    if old_token_logp is None:
        old_token_logp = token_logp.detach()
        batch["old_token_logp"] = old_token_logp
        old_from_cur = True

    # ref policy (base, no LoRA)
    module = model_engine.module if hasattr(model_engine, "module") else model_engine
    has_disable_adapter = hasattr(module, "disable_adapter")
    with torch.no_grad():
        if has_disable_adapter:
            with module.disable_adapter():
                ref_out = model_engine(input_ids=input_ids, attention_mask=attention_mask)
            ref_logits = ref_out.logits[:, :-1, :]
        else:
            ref_logits = shift_logits.detach()
        logp_ref_full = F.log_softmax(ref_logits, dim=-1)
        ref_token_logp = logp_ref_full.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)  # (N, L-1)

    # group advantage (GRPO)
    with torch.no_grad():
        advantages = torch.zeros_like(rewards)
        for g in torch.unique(group_indices):
            m = (group_indices == g)
            r_g = rewards[m]
            a_g = r_g - r_g.mean()
            if adv_norm:
                a_g = a_g / (r_g.std(unbiased=False).clamp_min(1e-6))
            advantages[m] = a_g
    A = advantages.unsqueeze(1)  # (N,1)

    # PPO clip surrogate (token-level)
    log_ratio = (token_logp - old_token_logp).clamp(-max_log_ratio, max_log_ratio)
    ratio = torch.exp(log_ratio)
    ratio_clip = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)

    surr1 = ratio * A
    surr2 = ratio_clip * A
    # IMPORTANT: handle A<0 with max (standard PPO-clip)
    surr = torch.where(A >= 0, torch.minimum(surr1, surr2), torch.maximum(surr1, surr2))
    loss_pg = -(surr * mask_f).sum() / denom

    # sampled-action KL estimator: log pi(a) - log ref(a)
    # (unbiased estimator of KL(pi||ref) when averaged over actions sampled from pi)
    kl_token = (token_logp - ref_token_logp).clamp(-max_log_ratio, max_log_ratio)
    loss_kl = kl_beta * (kl_token * mask_f).sum() / denom

    # entropy bonus (optional; requires full-vocab exp, so skip by default)
    if ent_coef != 0.0:
        p_cur = logp_cur_full.exp()
        entropy_full = -(p_cur * logp_cur_full).sum(dim=-1)
        ent_mean = (entropy_full * mask_f).sum() / denom
        loss_ent = -ent_coef * ent_mean
    else:
        ent_mean = torch.zeros((), device=logits.device, dtype=logits.dtype)
        loss_ent = torch.zeros((), device=logits.device, dtype=logits.dtype)

    # optional SFT NLL stabilizer
    loss_sft = (-token_logp * mask_f).sum() / denom

    loss = loss_pg + loss_kl + loss_ent + (sft_coef * loss_sft)

    with torch.no_grad():
        def masked_mean(x): 
            return (x * mask_f).sum() / denom

        clip_frac = ((torch.abs(ratio - 1.0) > clip_eps).float() * mask_f).sum() / denom

        metrics = {
            "loss_total": float(loss.detach().cpu()),
            "loss_pg": float(loss_pg.detach().cpu()),
            "loss_kl": float(loss_kl.detach().cpu()),
            "loss_ent": float(loss_ent.detach().cpu()),
            "loss_sft": float(loss_sft.detach().cpu()),
            # NOTE: this is sampled-action KL estimator mean (can be negative on minibatches)
            "kl_mean": float(masked_mean(kl_token).detach().cpu()),
            "entropy_mean": float(ent_mean.detach().cpu()),
            "clip_frac": float(clip_frac.detach().cpu()),
            "ratio_mean": float(masked_mean(ratio).detach().cpu()),
            "token_logp_mean": float(masked_mean(token_logp).detach().cpu()),
            "old_token_logp_mean": float(masked_mean(old_token_logp).detach().cpu()),
            "ref_token_logp_mean": float(masked_mean(ref_token_logp).detach().cpu()),
            "adv_abs": float(advantages.abs().mean().detach().cpu()),
            "reward_mean": float(rewards.mean().detach().cpu()),
            "mask_tokens": int(mask_f.sum().detach().cpu().item()),
            "has_disable_adapter": bool(has_disable_adapter),
            "old_from_cur": bool(old_from_cur),
            "kl_type": "sampled_action",
        }
    return loss, metrics


# =========================
#   Online sampling
# =========================

@torch.no_grad()
def sample_rollouts(
    model_engine: nn.Module,
    tokenizer,
    prompt_input_ids: torch.Tensor,
    prompt_attention_mask: torch.Tensor,
    metas: List[Dict[str, Any]],
    group_size: int,
    max_len: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    do_sample: bool,
    # reward
    prop_scales: Dict[str, Dict[str, float]],
    smiles_start: str,
    smiles_end: str,
    reward_w_scf: float,
    reward_tol_frac: float,
    reward_sub_threshold_discount: float,
    reward_global_neg_discount: float,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:

    device = model_engine.device
    module = model_engine.module if hasattr(model_engine, "module") else model_engine

    B, Lp = prompt_input_ids.shape
    K = group_size

    prompt_input_ids = prompt_input_ids.to(device)
    prompt_attention_mask = prompt_attention_mask.to(device)

    exp_input_ids = prompt_input_ids.repeat_interleave(K, dim=0)
    exp_attn = prompt_attention_mask.repeat_interleave(K, dim=0)
    input_len = int(exp_input_ids.size(1))

    module.eval()
    prev_cache = getattr(module.config, "use_cache", False)
    module.config.use_cache = True

    # Ensure we do not exceed absolute max_len (total sequence length)
    max_new = int(max_new_tokens)
    max_new = max(0, min(max_new, max_len - input_len))

    if max_new <= 0:
        # No room to generate (prompt already hits max_len)
        gen_ids = exp_input_ids
    else:
        gen_ids = module.generate(
            input_ids=exp_input_ids,
            attention_mask=exp_attn,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    module.config.use_cache = prev_cache
    module.train()

    if gen_ids.size(1) > max_len:
        gen_ids = gen_ids[:, :max_len]

    pad_id = tokenizer.pad_token_id
    attn_full = (gen_ids != pad_id).long()
    N, L = gen_ids.shape
    gen_lens = attn_full[:, input_len:].sum(dim=1)  # (N,)

    # answer mask: generated part only (includes </s> if generated)
    answer_mask = torch.zeros((N, L), dtype=torch.long, device=device)
    for i in range(N):
        gl = int(gen_lens[i].item())
        if gl > 0:
            end = min(input_len + gl, L)
            answer_mask[i, input_len:end] = 1

    # decode generated-only segment to compute reward (avoid picking source SMILES in prompt)
    metas_exp = []
    gen_texts = []
    for b in range(B):
        for _ in range(K):
            metas_exp.append(metas[b])

    for i in range(N):
        gen_part = gen_ids[i, input_len:input_len + gen_lens[i]]
        gen_text = tokenizer.decode(gen_part, skip_special_tokens=False)
        gen_texts.append(gen_text)

    rewards_cpu, rstats = compute_online_rewards_batch(
        metas_expanded=metas_exp,
        gen_text_list=gen_texts,
        prop_scales=prop_scales,
        smiles_start=smiles_start,
        smiles_end=smiles_end,
        w_scf=reward_w_scf,
        tol_frac=reward_tol_frac,
        sub_threshold_discount=reward_sub_threshold_discount,
        global_neg_discount=reward_global_neg_discount,
    )
    # if is_main_process():
    #     print(f"[ROLLOUT] Generated {N} sequences for {B} groups (K={K})")
    #     print([meta["source"]["smiles"] for meta in metas_exp])
    #     print(gen_texts)
    #     print(rewards_cpu)
    #     print([meta["objectives"] for meta in metas_exp])
    #     print(input_len, gen_lens.tolist())
    #     print([answer_mask[i, input_len-2:input_len + gen_lens[i]+2].tolist() for i in range(answer_mask.size(0))])

    rewards = rewards_cpu.to(device)

    group_indices = torch.arange(B, device=device).repeat_interleave(K)

    batch = {
        "input_ids": gen_ids,
        "attention_mask": attn_full,
        "labels": answer_mask,
        "group_indices": group_indices,
        "rewards": rewards,
    }
    return batch, rstats


# def print_rollout_batch(
#     tokenizer,
#     batch_p: Dict[str, Any],
#     rollout_batch: Dict[str, torch.Tensor],
#     group_size: int,
#     step_tag: str = "",
#     max_groups: int = 2,
#     max_seqs_per_group: int = 4,
#     print_full_sequence: bool = False,
# ):
#     """
#     Pretty-print one rollout (prompt-batch => B groups, each with K candidates). Rank-0 only.

#     ✅ 与你给出的 sample_rollouts 完全对齐：
#       - prompt 的 padded 宽度 = input_len = exp_input_ids.size(1)（来自 batch_p["prompt_input_ids"].size(1)）
#       - 生成段 = gen_ids[:, input_len : input_len + gen_lens]
#       - gen_lens = attn_full[:, input_len:].sum(dim=1)，因此 labels.sum() == gen_lens（token 级，非 PAD）
#       - 打印时严格去掉 <PAD>：decode 前先过滤 pad_id
#     """
#     try:
#         metas = batch_p.get("metas", [])
#         input_ids = rollout_batch["input_ids"].detach().cpu()          # (N, L)
#         labels = rollout_batch["labels"].detach().cpu()                # (N, L) 0/1 (generated-only)
#         rewards = rollout_batch["rewards"].detach().cpu()              # (N,)
#         gidx = rollout_batch["group_indices"].detach().cpu()           # (N,)

#         # prompt padded width (critical for left-padding correctness)
#         p_ids = batch_p.get("prompt_input_ids", None)
#         if p_ids is not None:
#             input_len = int(p_ids.size(1))
#         else:
#             # fallback: infer from first label==1 position of the first sample (works if there is any generation)
#             ones0 = (labels[0] == 1).nonzero(as_tuple=False)
#             input_len = int(ones0[0].item()) if ones0.numel() > 0 else int(input_ids.size(1))

#         pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
#         eos_id = tokenizer.eos_token_id

#         B = len(metas)
#         N = int(input_ids.size(0))
#         L = int(input_ids.size(1))
#         print(f"\n[ROLL_OUT]{' '+step_tag if step_tag else ''} B={B} K={group_size} N={N} L={L} input_len={input_len}")

#         show_groups = min(B, max_groups if max_groups > 0 else B)
#         for b in range(show_groups):
#             meta = metas[b] if b < len(metas) else {}
#             task_id = meta.get("task_id", "")
#             diff = meta.get("difficulty", "")
#             gid = meta.get("group_id", "")
#             scaffold = meta.get("scaffold", "")
#             objectives = meta.get("objectives", None)
#             prompt_txt = meta.get("prompt", "")

#             if prompt_txt:
#                 print("prompt:")
#                 print(prompt_txt)
#             print("-" * 80)
#             print(f"[GROUP {b}] task={task_id} diff={diff} group_id={gid}")
#             if scaffold:
#                 print(f"scaffold: {scaffold}")
#             if objectives is not None:
#                 try:
#                     print(f"objectives: {json.dumps(objectives, ensure_ascii=False)}")
#                 except Exception:
#                     print(f"objectives: {objectives}")

#             idxs = (gidx == b).nonzero(as_tuple=False).view(-1).tolist()
#             idxs = idxs[: (max_seqs_per_group if max_seqs_per_group > 0 else len(idxs))]

#             for j, si in enumerate(idxs):
#                 # gen_len is exactly how many generated (non-PAD) tokens we trained on
#                 gen_len = int(labels[si].sum().item())
#                 start = min(input_len, L)
#                 end = min(input_len + gen_len, L)

#                 # generated ids (no PAD by construction of gen_len)
#                 gen_tok = input_ids[si, start:end]
#                 if pad_id is not None:
#                     gen_tok = gen_tok[gen_tok != pad_id]

#                 # optional: stop display at first EOS (keeps text clean)
#                 if eos_id is not None and gen_tok.numel() > 0:
#                     eos_pos = (gen_tok == eos_id).nonzero(as_tuple=False)
#                     if eos_pos.numel() > 0:
#                         gen_tok = gen_tok[: int(eos_pos[0].item()) + 1]  # include </s>

#                 gen_text = tokenizer.decode(gen_tok.tolist(), skip_special_tokens=False, clean_up_tokenization_spaces=False)
#                 r = float(rewards[si].item())
#                 print(f"  [cand {j}] reward={r:.4f} gen_len={gen_len}")
#                 print(f"    gen:  {gen_text}")

#                 if print_full_sequence:
#                     # Show "prompt+gen" without PAD on either side
#                     full_tok = input_ids[si, :end]
#                     if pad_id is not None:
#                         full_tok = full_tok[full_tok != pad_id]
#                     if eos_id is not None and full_tok.numel() > 0:
#                         eos_pos = (full_tok == eos_id).nonzero(as_tuple=False)
#                         if eos_pos.numel() > 0:
#                             full_tok = full_tok[: int(eos_pos[0].item()) + 1]
#                     full_text = tokenizer.decode(full_tok.tolist(), skip_special_tokens=False, clean_up_tokenization_spaces=False)
#                     print(f"    full: {full_text}")

#         if show_groups < B:
#             print("-" * 80)
#             print(f"[ROLL_OUT] ... skipped {B-show_groups} groups (max_groups={max_groups})")
#     except Exception as e:
#         print(f"[ROLL_OUT] debug print failed: {repr(e)}")



# =========================
#   Main
# =========================

def main(args: argparse.Namespace):
    if not dist.is_initialized():
        deepspeed.init_distributed()

    rank = dist.get_rank()
    world = dist.get_world_size()
    seed_all(args.seed + rank)

    # ---- tokenizer ----
    tok = SmilesAwareTokenizer.from_pretrained(args.tokenizer_dir, use_fast=True)
    if tok.pad_token_id is None:
        tok.add_special_tokens({"pad_token": "<PAD>"})

    # ---- prop_scales ----
    if args.prop_scales_json and os.path.exists(args.prop_scales_json):
        prop_scales = json.load(open(args.prop_scales_json, "r", encoding="utf-8"))
    else:
        prop_scales = train_ds.build_prop_scales(frac=args.prop_scales_frac)
        if is_main_process() and args.save_prop_scales:
            os.makedirs(args.output_dir, exist_ok=True)
            outp = os.path.join(args.output_dir, "prop_scales.json")
            with open(outp, "w", encoding="utf-8") as f:
                json.dump(prop_scales, f, ensure_ascii=False, indent=2)

    # ---- dataset ----
    train_ds = GroupOnlineDataset(args.train_dir, split="train", max_len=args.max_len, tokenizer=tok)
    if args.val_dir:
        val_ds = GroupOnlineDataset(args.val_dir, split="valid", max_len=args.max_len, tokenizer=tok)
    else:
        val_ds = None

    sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed)
    loader = DataLoader(
        train_ds,
        batch_size=args.prompt_batch_size,
        sampler=sampler,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
        collate_fn=lambda ex: collate_groups(ex, tok, max_length=args.max_len),
    )

    # ---- model ----
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )

    # resize if needed (common if you added tokens in SFT)
    try:
        emb_n = base_model.get_input_embeddings().num_embeddings
        if len(tok) != emb_n:
            base_model.resize_token_embeddings(len(tok))
    except Exception:
        pass

    # freeze embeddings / lm_head (match your offline style)
    input_emb = base_model.get_input_embeddings()
    if input_emb is not None:
        for p in input_emb.parameters():
            p.requires_grad = False

    out_emb = base_model.get_output_embeddings()
    if out_emb is not None:
        for p in out_emb.parameters():
            p.requires_grad = False

    if hasattr(base_model, "lm_head"):
        for p in base_model.lm_head.parameters():
            p.requires_grad = False

    # LoRA
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=args.lora_targets.split(","),
        task_type="CAUSAL_LM",
    )
    if args.lora_path and os.path.exists(args.lora_path):
        # Load pretrained adapter weights (e.g., offline GRPO) and keep it trainable
        base_model = PeftModel.from_pretrained(base_model, args.lora_path, is_trainable=True)
        if is_main_process():
            print(f"[INFO] Loaded LoRA adapter from: {args.lora_path}", flush=True)
    else:
        # Create a fresh LoRA adapter for online GRPO
        base_model = get_peft_model(base_model, lora_config)

    base_model.config.use_cache = False
    if args.grad_ckpt:
        base_model.gradient_checkpointing_enable()
    if hasattr(base_model, "enable_input_require_grads"):
        base_model.enable_input_require_grads()

    optimizer = build_optimizer(base_model, lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = math.ceil(len(train_ds) / (args.prompt_batch_size * world))
    total_steps = steps_per_epoch * args.epochs * max(1, args.ppo_epochs)
    warmup_steps = int(args.warmup_ratio * total_steps)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    ds_config = json.load(open(args.deepspeed_path, "r"))

    # make DS batch settings explicit
    micro_bs = ds_config.get("train_micro_batch_size_per_gpu", args.prompt_batch_size)
    if micro_bs == "auto":
        micro_bs = args.prompt_batch_size
    ds_config["train_micro_batch_size_per_gpu"] = int(micro_bs)

    grad_acc = ds_config.get("gradient_accumulation_steps", args.grad_accum)
    if grad_acc == "auto":
        grad_acc = args.grad_accum
    ds_config["gradient_accumulation_steps"] = int(grad_acc)

    train_bs = ds_config.get("train_batch_size", None)
    if not isinstance(train_bs, int):
        train_bs = int(micro_bs) * int(grad_acc) * int(world)
    ds_config["train_batch_size"] = int(train_bs)

    trainable_params = [p for p in base_model.parameters() if p.requires_grad]

    model_engine, optimizer_engine, _, scheduler_engine = deepspeed.initialize(
        args=args,
        model=base_model,
        model_parameters=trainable_params,
        optimizer=optimizer,
        lr_scheduler=scheduler,
        config=ds_config,
    )

    # workaround for torch zip checkpoint serialization issues (optional)
    if args.disable_zip_ckpt:
        try:
            model_engine.checkpoint_engine.zipfile_serialization = False
        except Exception:
            pass

    global_step = 0
    if args.resume_from:
        load_path, _ = model_engine.load_checkpoint(args.resume_from)
        if is_main_process() and load_path:
            print(f"[INFO] Loaded checkpoint from {load_path}", flush=True)

    for ep in range(args.epochs):
        sampler.set_epoch(ep)
        model_engine.train()

        pbar = tqdm(loader, desc=f"Epoch {ep+1}/{args.epochs}", dynamic_ncols=True) if is_main_process() else loader
        for batch_p in pbar:
            rollout_batch, rstats = sample_rollouts(
                model_engine=model_engine,
                tokenizer=tok,
                prompt_input_ids=batch_p["prompt_input_ids"],
                prompt_attention_mask=batch_p["prompt_attention_mask"],
                metas=batch_p["metas"],
                group_size=args.group_size,
                max_len=args.max_len,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                do_sample=args.do_sample,
                # reward
                prop_scales=prop_scales,
                smiles_start=args.smiles_start,
                smiles_end=args.smiles_end,
                reward_w_scf=args.reward_w_scf,
                reward_tol_frac=args.reward_tol_frac,
                reward_sub_threshold_discount=args.reward_sub_threshold_discount,
                reward_global_neg_discount=args.reward_global_neg_discount,
            )

            # if is_main_process():
            #     print_rollout_batch(
            #         tokenizer=tok,
            #         batch_p=batch_p,
            #         rollout_batch=rollout_batch,
            #         group_size=args.group_size,
            #         step_tag=f"step={global_step}",
            #         print_full_sequence=True,
            #     )

            # PPO updates on same rollouts
            for _ in range(max(1, args.ppo_epochs)):
                loss, m = compute_grpo_loss_online(
                    model_engine=model_engine,
                    batch=rollout_batch,
                    clip_eps=args.clip_eps,
                    kl_beta=args.kl_beta,
                    sft_coef=args.sft_coef,
                    ent_coef=args.ent_coef,
                    adv_norm=args.adv_norm,
                    max_log_ratio=args.max_log_ratio,
                )
                model_engine.backward(loss)
                model_engine.step()
                global_step += 1

                if is_main_process():
                    lr = float(scheduler_engine.get_last_lr()[0])
                    if hasattr(pbar, "set_postfix"):
                        pbar.set_postfix(
                            step=global_step,
                            lr=f"{lr:.3e}",
                            loss=f"{m['loss_total']:.4f}",
                            pg=f"{m['loss_pg']:.4f}",
                            kl=f"{m['loss_kl']:.4f}",
                            clip=f"{m['clip_frac']:.3f}",
                            r=f"{m['reward_mean']:.3f}",
                            scf_ok=f"{rstats.get('scaffold_ok_frac', 0.0):.2f}",
                            bad=f"{rstats.get('reward_bad_frac', 0.0):.2f}",
                        )
                    # 显式 debug 行（便于你对齐 offline 日志）
                    if global_step % args.log_steps == 0:
                        print(
                            f"step={global_step} lr={lr:.3e} "
                            f"loss={m['loss_total']:.4f} pg={m['loss_pg']:.4f} "
                            f"kl={m['loss_kl']:.4f} kl_mean={m['kl_mean']:.4f} "
                            f"clip={m['clip_frac']:.3f} adv_abs={m['adv_abs']:.4f} "
                            f"maskTok={m['mask_tokens']} r_mean={m['reward_mean']:.3f} "
                            f"scf_ok={rstats.get('scaffold_ok_frac', 0.0):.2f} bad={rstats.get('reward_bad_frac', 0.0):.2f}",
                            flush=True
                        )

                if args.save_steps > 0 and (global_step % args.save_steps == 0):
                    save_dir = os.path.join(args.output_dir, f"step_{global_step}")
                    if is_main_process():
                        os.makedirs(save_dir, exist_ok=True)
                        print(f"[rank0] saving checkpoint to {save_dir}", flush=True)

                    if dist.is_initialized():
                        dist.barrier()
                    try:
                        model_engine.save_checkpoint(save_dir)
                        save_hf_checkpoint(model_engine, tok, os.path.join(save_dir, "hf"))
                        save_peft_adapter(model_engine, tok, os.path.join(save_dir, "adapter"))
                    except Exception as e:
                        if is_main_process():
                            print(f"[rank 0] Error saving checkpoint at step {global_step}: {e}", flush=True)
                    if is_main_process():
                        print(f"[rank 0] Finished saving checkpoint at step {global_step}", flush=True)

        # epoch end save
        save_dir = os.path.join(args.output_dir, f"epoch_{ep+1}")
        if is_main_process():
            os.makedirs(save_dir, exist_ok=True)
            print(f"[rank 0] Start saving checkpoint at epoch {ep+1} to {save_dir}", flush=True)

        if dist.is_initialized():
            dist.barrier()
        try:
            model_engine.save_checkpoint(save_dir)
            save_hf_checkpoint(model_engine, tok, os.path.join(save_dir, "hf"))
            save_peft_adapter(model_engine, tok, os.path.join(save_dir, "adapter"))
        except Exception as e:
            if is_main_process():
                print(f"[rank 0] Error saving checkpoint at epoch {ep+1}: {e}", flush=True)
        
        if is_main_process():
            print(f"[rank 0] Saved epoch checkpoint to {save_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--tokenizer_dir", type=str, default="tokenizer/aggregated_tokenizer")
    parser.add_argument("--model_path", type=str, default="/data2/zengyu/models/Llama-2-7B-hf")
    parser.add_argument("--lora_path", type=str, default="/data2/zengyu/models/Llama-2-7B-hf")
    parser.add_argument("--train_dir", type=str, default="data/step2_grpo_online/train")
    parser.add_argument("--val_dir", type=str, default="data/step2_grpo_online/valid")
    parser.add_argument("--test_dir", type=str, default="data/step2_grpo_online/test")
    parser.add_argument("--log_dir", type=str, default="log/step2_grpo_online")
    parser.add_argument("--output_dir", type=str, default="output/step2_grpo_online")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=2)

    # online sampling
    parser.add_argument("--prompt_batch_size", type=int, default=2)
    parser.add_argument("--group_size", type=int, default=4)
    parser.add_argument("--max_len", type=int, default=1024)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=0.95)

    # PPO/GRPO loss
    parser.add_argument("--ppo_epochs", type=int, default=2, help=">=2 clip更有意义")
    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--kl_beta", type=float, default=1e-3)
    parser.add_argument("--ent_coef", type=float, default=0.0)
    parser.add_argument("--sft_coef", type=float, default=0.0)
    parser.add_argument("--adv_norm", action="store_true")
    parser.add_argument("--max_log_ratio", type=float, default=20.0)

    # optimizer/scheduler
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--grad_accum", type=int, default=1)

    # LoRA
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora_targets",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="comma-separated module names"
    )

    # smiles tags
    parser.add_argument("--smiles_start", type=str, default="<SMILES>")
    parser.add_argument("--smiles_end", type=str, default="</SMILES>")

    # reward hyperparams (same meaning as cluster_filter_v2.py)
    parser.add_argument("--reward_w_scf", type=float, default=1.0)
    parser.add_argument("--reward_tol_frac", type=float, default=0.05)
    parser.add_argument("--reward_sub_threshold_discount", type=float, default=0.5)
    parser.add_argument("--reward_global_neg_discount", type=float, default=0.2)

    # prop_scales
    parser.add_argument("--prop_scales_json", type=str, default="")
    parser.add_argument("--prop_scales_frac", type=float, default=0.5)
    parser.add_argument("--save_prop_scales", action="store_true")

    # saving/logging
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--log_steps", type=int, default=10)
    parser.add_argument("--resume_from", type=str, default="")

    # deepspeed
    parser.add_argument("--deepspeed_path", type=str, default="config/deepspeed_step2.json")
    parser.add_argument("--local_rank", type=int, default=-1, help="provided by torchrun/deepspeed")

    # misc
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--grad_ckpt", action="store_true")
    parser.add_argument("--disable_zip_ckpt", action="store_true")

    args = parser.parse_args()

    # 防止 DS/torchrun 重解析你自定义参数
    sys.argv = [sys.argv[0]]
    main(args)
