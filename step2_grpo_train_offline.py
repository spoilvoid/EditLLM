# step2_grpo_train.py
# -*- coding: utf-8 -*-

import os
import sys
import json
import math
import argparse
import random
from typing import Dict, Any, Tuple
import numpy as np
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.optim import AdamW
from torch.utils.data import DataLoader

import deepspeed
from transformers import (
    AutoModelForCausalLM,
    get_cosine_schedule_with_warmup,
)
from transformers.trainer_pt_utils import get_parameter_names
from peft import LoraConfig, get_peft_model

# 项目内模块
from tokenizer.aggregated_tokenizer import SmilesAwareTokenizer
from dataset.step2_grpo_dataset import GRPOGroupDataset, BalancedTaskSampler, GRPOCollator, MaxCandidateBatchSampler
from utils.smiles_utils import (
    DEFAULT_PREFIX, DEFAULT_SUFFIX,
    DEFAULT_SMILES_START, DEFAULT_SMILES_END,
    DEFAULT_SMILES_REGEX,
)


# -----------------------
# Utils
# -----------------------

def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.random.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> AdamW:
    """
    只对 requires_grad=True 的参数建 AdamW，norm/bias 不做 weight decay
    """
    decay_parameters = get_parameter_names(model, [nn.LayerNorm])
    decay_parameters = [n for n in decay_parameters if "bias" not in n]

    decay_params = []
    no_decay_params = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n in decay_parameters:
            decay_params.append(p)
        else:
            no_decay_params.append(p)

    optimizer_grouped_parameters = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    optimizer = AdamW(optimizer_grouped_parameters, lr=lr)
    return optimizer


def compute_grpo_loss(
    model_engine: nn.Module,
    batch: Dict[str, torch.Tensor],
    kl_beta: float = 1e-3,
    sft_coef: float = 0.0,
    adv_norm: bool = False,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    正确/稳定版（离线 GRPO 常用形态）：
      - GRPO/REINFORCE token-level:  L_pg = -E[ A * log pi(y_t | x, y_<t) ]
      - 真正的分布级 KL(pi || ref):  L_kl = beta * E[ KL(pi_t || ref_t) ]   (逐token、全vocab，保证>=0)
      - 可选 SFT NLL:               L_sft = coef * E[ -log pi(y_t | ...) ]

    重要：
      1) 这里不做 </SMILES> 截断，你要训 </s> 就只需要保证 answer_mask 把 </s> 标为 1。
      2) KL 是“分布级”而不是 (logp(label)-logp_ref(label))，因此不会出现你之前那种 kl_mean 大负数的问题。
      3) ref 优先用 PEFT 的 disable_adapter()（LoRA 情况）；若不存在，则 ref=cur(detach) -> KL=0，并在 metrics 里标记。

    返回：
      loss: torch.Tensor
      metrics: dict（可直接print/写tensorboard）
    """
    # ----- unpack -----
    input_ids = batch["input_ids"]            # (B, L)
    attention_mask = batch["attention_mask"]  # (B, L)
    answer_mask = batch["labels"]             # (B, L) 0/1
    group_indices = batch["group_indices"]    # (B,)
    rewards = batch["rewards"]                # (B,)

    B, L = input_ids.shape

    # ----- current policy forward (with grad) -----
    out = model_engine(input_ids=input_ids, attention_mask=attention_mask)
    logits = out.logits                        # (B, L, V)

    shift_logits = logits[:, :-1, :]           # (B, L-1, V)
    shift_labels = input_ids[:, 1:]            # (B, L-1)
    shift_ans = answer_mask[:, 1:]             # (B, L-1)
    shift_attn = attention_mask[:, 1:]         # (B, L-1)

    effective_mask = (shift_ans > 0) & (shift_attn > 0)  # (B, L-1)
    mask_f = effective_mask.float()
    denom = mask_f.sum().clamp_min(1.0)

    # ----- log-probs (current) -----
    # logp_cur_full: (B, L-1, V)
    logp_cur_full = F.log_softmax(shift_logits, dim=-1)

    # chosen token logp (teacher-forced actions): (B, L-1)
    token_logp = logp_cur_full.gather(
        dim=-1, index=shift_labels.unsqueeze(-1)
    ).squeeze(-1)

    # ----- reference forward (no grad) -----
    module = model_engine.module if hasattr(model_engine, "module") else model_engine
    has_disable_adapter = hasattr(module, "disable_adapter")

    with torch.no_grad():
        if has_disable_adapter:
            # ref = base (no LoRA adapters)
            with module.disable_adapter():
                ref_out = model_engine(input_ids=input_ids, attention_mask=attention_mask)
            ref_logits = ref_out.logits[:, :-1, :]  # (B, L-1, V)
        else:
            # no adapter available -> fallback: ref == current(detach) => KL==0
            ref_logits = shift_logits.detach()

        logp_ref_full = F.log_softmax(ref_logits, dim=-1)
        ref_token_logp = logp_ref_full.gather(
            dim=-1, index=shift_labels.unsqueeze(-1)
        ).squeeze(-1)

    # ----- group advantage (GRPO) -----
    with torch.no_grad():
        advantages = torch.zeros_like(rewards)
        unique_g = torch.unique(group_indices)
        for g in unique_g:
            m = (group_indices == g)
            r_g = rewards[m]
            a_g = r_g - r_g.mean()
            if adv_norm:
                a_g = a_g / (r_g.std(unbiased=False).clamp_min(1e-6))
            advantages[m] = a_g
    A = advantages.unsqueeze(1)  # (B, 1)

    # ===== Loss: Policy Gradient (token-level) =====
    # L_pg = - sum_{t in answer} A * logp(y_t)
    loss_pg = -((token_logp * A) * mask_f).sum() / denom

    # ===== Loss: TRUE distributional KL(pi || ref) =====
    # KL_t = sum_v p_cur(v) * (logp_cur(v) - logp_ref(v))  >= 0
    # 注意：这一步需要全 vocab 分布，开销比“label-only”大，但这是严格正确的 KL penalty。
    p_cur_full = logp_cur_full.exp()  # (B, L-1, V)
    kl_full = (p_cur_full * (logp_cur_full - logp_ref_full)).sum(dim=-1)  # (B, L-1)
    loss_kl = kl_beta * (kl_full * mask_f).sum() / denom

    # ===== Optional: SFT-like NLL (helps against degeneration) =====
    loss_sft = (-token_logp * mask_f).sum() / denom
    loss = loss_pg + loss_kl + (sft_coef * loss_sft)

    # ===== Debug metrics =====
    with torch.no_grad():
        # masked means
        def masked_mean(x: torch.Tensor) -> torch.Tensor:
            return (x * mask_f).sum() / denom

        # entropy of current distribution: H = -sum p log p
        entropy_full = -(p_cur_full * logp_cur_full).sum(dim=-1)  # (B, L-1)
        ent_mean = masked_mean(entropy_full)

        kl_mean = masked_mean(kl_full)
        # some robust stats on KL (masked)
        kl_masked_flat = kl_full[effective_mask]  # 1D
        if kl_masked_flat.numel() > 0:
            kl_max = float(kl_masked_flat.max().cpu())
            # p95
            kl_p95 = float(torch.quantile(kl_masked_flat.float(), 0.95).cpu())
        else:
            kl_max, kl_p95 = 0.0, 0.0

        metrics: Dict[str, Any] = {
            "loss_total": float(loss.detach().cpu()),
            "loss_pg": float(loss_pg.detach().cpu()),
            "loss_kl": float(loss_kl.detach().cpu()),
            "loss_sft": float(loss_sft.detach().cpu()),
            "kl_mean": float(kl_mean.detach().cpu()),      # >= 0 (数值误差极小概率出现 -1e-7)
            "kl_p95": kl_p95,
            "kl_max": kl_max,
            "entropy_mean": float(ent_mean.detach().cpu()),
            "token_logp_mean": float(masked_mean(token_logp).detach().cpu()),
            "ref_token_logp_mean": float(masked_mean(ref_token_logp).detach().cpu()),
            "adv_mean": float(advantages.mean().detach().cpu()),
            "adv_mean_abs": float(advantages.abs().mean().detach().cpu()),
            "adv_std": float(advantages.std(unbiased=False).detach().cpu()),
            "reward_mean": float(rewards.mean().detach().cpu()),
            "reward_min": float(rewards.min().detach().cpu()),
            "reward_max": float(rewards.max().detach().cpu()),
            "mask_tokens": int(mask_f.sum().detach().cpu().item()),
            "batch_size": int(B),
            "seq_len": int(L),
            "groups_in_batch": int(torch.unique(group_indices).numel()),
            "has_disable_adapter": bool(has_disable_adapter),
            "kl_beta": float(kl_beta),
            "sft_coef": float(sft_coef),
            "adv_norm": bool(adv_norm),
        }

        # 额外防呆：如果你以为在做 ref-KL，但实际没有 adapter/ref，这里直接提醒
        if not has_disable_adapter and kl_beta > 0:
            metrics["warning"] = "No disable_adapter() found: ref==current(detach) => KL≈0. Provide a real ref model or use PEFT adapters."

    return loss, metrics


def is_main_process() -> bool:
    """判断是否是主进程（rank 0 或未初始化分布式）"""
    if not dist.is_initialized():
        return True
    return dist.get_rank() == 0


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

# -----------------------
# Main train loop (no Trainer)
# -----------------------

def main(args: argparse.Namespace):

    # ---- 分布式初始化 ----
    # torchrun 会设置 WORLD_SIZE/RANK 等环境变量
    if not dist.is_initialized():
        deepspeed.init_distributed()

    local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    # ---- 随机种子 ----
    seed_all(args.seed + rank)

    # ---- Tokenizer ----
    tok = SmilesAwareTokenizer.from_pretrained(args.tokenizer_dir, use_fast=True)
    if tok.pad_token_id is None:
        tok.add_special_tokens({"pad_token": "<PAD>"})

    # ---- Dataset & Sampler ----
    train_jsonl_map = {
        os.path.splitext(fn)[0]: os.path.join(args.train_dir, fn)
        for fn in os.listdir(args.train_dir)
        if fn.endswith(".jsonl")
    }
    train_ds = GRPOGroupDataset(task_jsonl_map=train_jsonl_map)
    train_sampler = BalancedTaskSampler(
        dataset=train_ds,
        generator=torch.Generator().manual_seed(42),
    )
    num_samples_per_epoch = train_sampler.num_samples

    collator = GRPOCollator(
        tokenizer=tok,
        pad_id=tok.pad_token_id,
        max_len=args.max_len,
    )

    # batch_sampler = MaxCandidateBatchSampler(
    #     base_sampler=train_sampler,
    #     dataset=train_ds,
    #     max_candidates_per_batch=args.batch_size,
    # )

    train_loader = DataLoader(
        train_ds,
        sampler=train_sampler,
        batch_size=args.batch_size,
        collate_fn=collator,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
    )

    # train_loader = DataLoader(
    #     train_ds,
    #     batch_size=args.batch_size,
    #     sampler=train_sampler,
    #     collate_fn=collator,
    #     num_workers=2,
    #     pin_memory=True,
    #     drop_last=False,
    # )

    # ---- Model ----
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )

    # 冻结 input/output embeddings + lm_head
    input_emb = base_model.get_input_embeddings()
    if input_emb is not None:
        for p in input_emb.parameters():
            p.requires_grad = False

    output_emb = base_model.get_output_embeddings()
    if output_emb is not None:
        for p in output_emb.parameters():
            p.requires_grad = False

    if hasattr(base_model, "lm_head"):
        for p in base_model.lm_head.parameters():
            p.requires_grad = False

    # 注入 LoRA（与之前一致）
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        task_type="CAUSAL_LM",
    )
    base_model = get_peft_model(base_model, lora_config)

    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable()
    # 对某些 HF 版本，LoRA + checkpointing 还需要：
    if hasattr(base_model, "enable_input_require_grads"):
        base_model.enable_input_require_grads()

    # Debug：确认有可训练参数
    if rank == 0:
        num_trainable = sum(p.requires_grad for p in base_model.parameters())
        print(f"[rank {rank}] num_trainable_params = {num_trainable}", flush=True)
        assert num_trainable > 0, "No trainable parameters!"

    # ---- Optimizer & Scheduler ----
    optimizer = build_optimizer(base_model, lr=args.lr, weight_decay=args.weight_decay)

    # 估算全局 step 数（按样本数 / 全局 batch_size）
    global_batch = args.batch_size * max(1, args.grad_accum) * world_size
    steps_per_epoch = math.ceil(num_samples_per_epoch / global_batch)
    total_train_steps = steps_per_epoch * args.epochs
    warmup_steps = int(0.1 * total_train_steps)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_train_steps,
    )

    # ---- DeepSpeed 初始化 ----
    with open(args.deepspeed_path, "r") as f:
        ds_config = json.load(f)

    # 1) train_micro_batch_size_per_gpu
    micro_in_cfg = ds_config.get("train_micro_batch_size_per_gpu", "auto")
    if isinstance(micro_in_cfg, int):
        micro_bs = micro_in_cfg
    else:
        # ds_config 里是 "auto" 或没配 -> 用 HF 的 batch_size
        micro_bs = args.batch_size
    ds_config["train_micro_batch_size_per_gpu"] = int(micro_bs)

    # 2) gradient_accumulation_steps
    gradacc_in_cfg = ds_config.get("gradient_accumulation_steps", "auto")
    if isinstance(gradacc_in_cfg, int):
        grad_acc = gradacc_in_cfg
    else:
        # ds_config 里是 "auto" 或没配 -> 用 HF 的 grad_acc
        grad_acc = args.grad_accum
    ds_config["gradient_accumulation_steps"] = int(grad_acc)

    # 3) train_batch_size
    train_bs_in_cfg = ds_config.get("train_batch_size", None)
    if isinstance(train_bs_in_cfg, int):
        train_batch_size = train_bs_in_cfg
    else:
        # 如果没配，就按标准公式计算：micro_bs * grad_acc * world_size
        train_batch_size = int(micro_bs) * int(grad_acc) * int(world_size)
    ds_config["train_batch_size"] = int(train_batch_size)

    # 同步回 args，方便后面使用 / 打日志
    args.train_micro_batch_size_per_gpu = int(micro_bs)
    args.gradient_accumulation_steps = int(grad_acc)
    args.train_batch_size = int(train_batch_size)

    if dist.get_rank() == 0:
        print("[DeepSpeed batch config resolved]")
        print("  train_micro_batch_size_per_gpu =", args.train_micro_batch_size_per_gpu)
        print("  gradient_accumulation_steps    =", args.gradient_accumulation_steps)
        print("  train_batch_size              =", args.train_batch_size, flush=True)


    # 只传可训练参数给 DeepSpeed
    trainable_params = [p for p in base_model.parameters() if p.requires_grad]

    model_engine, optimizer_engine, _, scheduler_engine = deepspeed.initialize(
        args=args,
        model=base_model,
        model_parameters=trainable_params,
        optimizer=optimizer,
        lr_scheduler=scheduler,
        config=ds_config,
    )

    # ---- 训练循环 ----
    global_step = 0

    if args.resume_from is not None:
        # resume_from 类似 "checkpoint/step2_grpo/step_4000"
        load_path, _ = model_engine.load_checkpoint(args.resume_from)
        if load_path is None:
            if rank == 0:
                print(f"[WARN] Failed to load checkpoint from {args.resume_from}, start from scratch.")
        else:
            if rank == 0:
                print(f"[INFO] Loaded checkpoint from {load_path}")

            # 简单做法：从目录名里解析出 global_step
            # e.g. step_4000 -> 4000
            basename = os.path.basename(load_path)
            if basename.startswith("step_"):
                try:
                    global_step = int(basename.split("_")[1])
                except ValueError:
                    global_step = 0

    print(f"[rank {rank}] Starting training from global_step = {global_step}", flush=True)

    for epoch in range(args.epochs):
        model_engine.train()

        if rank == 0:
            print(f"\n====== Epoch {epoch + 1}/{args.epochs} ======", flush=True)
            epoch_iterator = tqdm(
                train_loader,
                desc=f"Epoch {epoch + 1}/{args.epochs}",
                dynamic_ncols=True,
            )
        else:
            epoch_iterator = train_loader

        for step, batch in enumerate(epoch_iterator, start=1):
            # 把 batch 放到当前设备
            batch = {k: v.to(model_engine.device) for k, v in batch.items()}

            loss, m = compute_grpo_loss(
                model_engine, batch,
                kl_beta=args.kl_beta,      # 建议先 1e-3 起
                sft_coef=args.sft_coef,    # 先 0
                adv_norm=args.adv_norm,    # 建议先 False
            )
            model_engine.backward(loss)
            model_engine.step()

            if rank == 0 and step % 100 == 0:
                lr = model_engine.optimizer.param_groups[0]["lr"]
                print(
                    f"step={global_step} lr={lr:.3e} "
                    f"loss={m['loss_total']:.4f} pg={m['loss_pg']:.4f} "
                    f"kl={m['loss_kl']:.4f} kl_mean={m['kl_mean']:.4f} "
                    f"adv_abs={m['adv_mean_abs']:.4f} maskTok={m['mask_tokens']}"
                )
                print(f"Loss item: {loss.item()}", flush=True)

            global_step += 1

            if rank == 0:
                epoch_iterator.set_postfix(
                    loss=float(loss.item()),
                    lr=float(scheduler_engine.get_last_lr()[0]),
                )

            if args.save_steps > 0 and (global_step % args.save_steps == 0):
                save_dir = os.path.join(args.output_dir, f"step_{global_step}")

                if rank == 0:
                    os.makedirs(save_dir, exist_ok=True)
                    print(f"[rank 0] Start saving checkpoint at step {global_step} to {save_dir}", flush=True)

                if dist.is_initialized():
                    dist.barrier()
                try:
                    model_engine.save_checkpoint(save_dir)
                    save_hf_checkpoint(model_engine, tok, os.path.join(save_dir, "hf"))
                    save_peft_adapter(model_engine, tok, os.path.join(save_dir, "adapter"))
                except Exception as e:
                    if rank == 0:
                        print(f"[rank 0] Error saving checkpoint at step {global_step}: {e}", flush=True)

                if rank == 0:
                    print(f"[rank 0] Finished saving checkpoint at step {global_step}", flush=True)

        # 每个 epoch 结束保存一次（只在 rank 0 保存）
        save_dir = os.path.join(args.output_dir, f"epoch_{epoch+1}")
        if rank == 0:
            os.makedirs(save_dir, exist_ok=True)
            print(f"[rank 0] Start saving checkpoint at epoch {epoch+1} to {save_dir}", flush=True)

        if dist.is_initialized():
            dist.barrier()
        try:
            model_engine.save_checkpoint(save_dir)
            save_hf_checkpoint(model_engine, tok, os.path.join(save_dir, "hf"))
            save_peft_adapter(model_engine, tok, os.path.join(save_dir, "adapter"))
        except Exception as e:
            if rank == 0:
                print(f"[rank 0] Error saving checkpoint at epoch {epoch+1}: {e}", flush=True)
        
        if rank == 0:
            print(f"[rank 0] Saved epoch checkpoint to {save_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--tokenizer_dir", type=str, default="tokenizer/aggregated_tokenizer")
    parser.add_argument("--model_path", type=str, default="/data2/zengyu/models/Llama-2-7B-hf")
    parser.add_argument("--train_dir", type=str, default="data/step2_grpo/train")
    parser.add_argument("--test_dir", type=str, default="data/step2_grpo/test")
    # parser.add_argument("--zeroshot_dir", type=str, default="data/step1_sft/zeroshot")
    parser.add_argument("--log_dir", type=str, default="log/step2_grpo")
    parser.add_argument("--output_dir", type=str, default="checkpoint/step2_grpo")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--train_micro_batch_size_per_gpu", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--train_batch_size", type=int, default=None)
    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--kl_beta", type=float, default=1e-3)
    parser.add_argument("--sft_coef", type=float, default=0.0)     # 可选：少量NLL稳住分布
    parser.add_argument("--adv_norm", action="store_true")         # 可选：adv按组标准化
    parser.add_argument("--max_log_ratio", type=float, default=10.0)
    parser.add_argument("--max_len", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--save_steps", type=int, default=1000, help="每多少个 global step 保存一次 checkpoint（按 step）")
    parser.add_argument("--resume_from", type=str, default=None, help="DeepSpeed checkpoint directory, e.g. checkpoint/step2_grpo/step_4000")
    parser.add_argument("--deepspeed_path", type=str, default="config/deepspeed_step2.json")
    parser.add_argument("--local_rank", type=int, default=-1, help="provided by torchrun/deepspeed")

    # 可配置 SMILES 前后缀
    parser.add_argument("--chem_prefix", type=str, default=DEFAULT_PREFIX)
    parser.add_argument("--chem_suffix", type=str, default=DEFAULT_SUFFIX)
    parser.add_argument("--smiles_start", type=str, default=DEFAULT_SMILES_START)
    parser.add_argument("--smiles_end", type=str, default=DEFAULT_SMILES_END)
    parser.add_argument("--smiles_regex", type=str, default=DEFAULT_SMILES_REGEX)

    args = parser.parse_args()

    # 让 deepspeed.initialize 能拿到这些字段
    sys.argv = [sys.argv[0]]  # 防止 DS 重新解析报错
    main(args)
