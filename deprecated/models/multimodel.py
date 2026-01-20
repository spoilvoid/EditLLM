# train_full_sft_masked.py
import os, json, random
from dataclasses import dataclass
from typing import List, Dict
import torch
from torch.utils.data import Dataset
from transformers import (AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments)

# ========= 配置 =========
TOKENIZER_DIR = "./tok_llama7b_smi_union"   # 你已扩表后的 tokenizer 路径（含 <smi:...> + <SMILES> 边界）
BASE_MODEL    = "meta-llama/Llama-2-7b-hf"  # 或你已完成上一阶段的权重路径
MAX_LEN       = 2048
USE_BF16      = torch.cuda.get_device_capability()[0] >= 8  # A100/H100用bf16

# ========= 加载 tokenizer =========
tok = AutoTokenizer.from_pretrained(TOKENIZER_DIR, use_fast=True)
if tok.pad_token is None:
    tok.add_special_tokens({"pad_token": "<PAD>"})

ID_SMILES_B  = tok.convert_tokens_to_ids("<SMILES>")
ID_SMILES_E  = tok.convert_tokens_to_ids("</SMILES>")
assert ID_SMILES_B != tok.unk_token_id and ID_SMILES_E != tok.unk_token_id

# 新增化学命名空间行：<smi:...> + 边界
CHEM_PREFIX = "<smi:"
chem_new_ids = [i for s, i in tok.get_vocab().items()
                if s.startswith(CHEM_PREFIX) or s in ("<SMILES>", "</SMILES>")]
chem_new_ids = torch.tensor(sorted(set(chem_new_ids)))

# ========= 加载模型（全参可训）并对齐词表 =========
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=(torch.bfloat16 if USE_BF16 else torch.float16),
    low_cpu_mem_usage=True,
    device_map="auto"
)
model.resize_token_embeddings(len(tok))  # 重要：扩表后要对齐

# ========= 只训练“新增词表行”的嵌入：梯度掩码 =========
in_emb = model.get_input_embeddings()
out_emb = model.get_output_embeddings() or in_emb  # tied 时等同

# 构造布尔掩码：只有 chem_new_ids 位置为 True
def row_mask_like(emb, ids):
    mask = torch.zeros_like(emb.weight, dtype=torch.bool, device=emb.weight.device)
    mask.index_fill_(0, ids.to(emb.weight.device), True)
    return mask

mask_in  = row_mask_like(in_emb,  chem_new_ids)
mask_out = row_mask_like(out_emb, chem_new_ids)

# 注册梯度 hook：清零非化学新增行的梯度
in_emb.weight.requires_grad  = True
out_emb.weight.requires_grad = True
in_emb.weight.register_hook (lambda g: g * mask_in.float())
out_emb.weight.register_hook(lambda g: g * mask_out.float())

# 其它层参数：全参 SFT -> 不做 requires_grad=False，直接训练
# （如需更稳妥，可对 backbone 设更小 LR，这里先给统一LR，简单直接）

# ========= 指令模板 & 预处理 =========
SYS_PROMPT = "You are ChemLLM. Follow the instruction precisely.\n"

def build_prompt_caption(smiles: str) -> str:
    return (
        f"{SYS_PROMPT}"
        f"### Instruction:\nDescribe the following molecule.\n"
        f"### Molecule:\n<SMILES>{smiles}</SMILES>\n"
        f"### Answer:\n"
    )

def build_prompt_gen(text: str) -> str:
    return (
        f"{SYS_PROMPT}"
        f"### Instruction:\n{text.strip()}\n"
        f"### Answer (return SMILES inside tags):\n"
    )

def tokenize(s: str):
    return tok(s, add_special_tokens=False)["input_ids"]

def build_example(item: Dict) -> Dict:
    """
    item:
      - {'task':'caption','smiles':..., 'text': GT_caption }
      - {'task':'gen',    'text':..., 'smiles': GT_smiles }
    输出：
      input_ids / attention_mask / labels（已做 -100 掩码）
    """
    if item["task"] == "caption":
        prompt = build_prompt_caption(item["smiles"])
        target = item["text"].strip()
        full = prompt + target
        enc = tok(full, truncation=True, max_length=MAX_LEN)

        # 只训练答案段（即 prompt 之后）的全部 token
        n_prompt = len(tokenize(prompt))
        labels = enc["input_ids"][:]
        labels[:n_prompt] = [-100] * n_prompt

    elif item["task"] == "gen":
        prompt = build_prompt_gen(item["text"])
        target = f"<SMILES>{item['smiles']}</SMILES>"
        full = prompt + target
        enc = tok(full, truncation=True, max_length=MAX_LEN)

        # 只训练答案段里 <SMILES>…</SMILES> 内部的 <smi:...>（边界不计）
        ids = enc["input_ids"][:]
        labels = [-100] * len(ids)

        # 找到答案段的 token 范围
        n_prompt = len(tokenize(prompt))
        # 在答案段内扫描 <SMILES> .. </SMILES>
        # 注意：答案里可能只有一对
        span_ids = ids[n_prompt:]
        try:
            # 相对索引
            st_rel = span_ids.index(ID_SMILES_B)
            ed_rel = span_ids.index(ID_SMILES_E, st_rel + 1)
            st = n_prompt + st_rel + 1  # 跳过 <SMILES>
            ed = n_prompt + ed_rel      # 截止到 </SMILES> 之前
            # 仅在 (st, ed) 之间计 loss
            for i in range(st, ed):
                labels[i] = ids[i]
        except ValueError:
            # 若未找到边界（脏数据），则不计任何损失
            pass

        enc["labels"] = labels
        return enc

    else:
        raise ValueError(f"Unknown task: {item['task']}")

    enc["labels"] = labels
    return enc

# ========= Dataset & Collator =========
class UniDataset(Dataset):
    def __init__(self, rows: List[Dict]):
        self.rows = rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, i): return build_example(self.rows[i])

@dataclass
class PadCollator:
    pad_id: int
    def __call__(self, batch: List[Dict]):
        L = max(len(x["input_ids"]) for x in batch)
        input_ids, attn, labels = [], [], []
        for x in batch:
            n = len(x["input_ids"])
            pad_n = L - n
            input_ids.append(x["input_ids"] + [self.pad_id]*pad_n)
            attn.append([1]*n + [0]*pad_n)
            lbl = x["labels"] + [-100]*pad_n
            labels.append(lbl)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

# ========= 示例数据（请替换为你的真实数据加载） =========
train_rows = [
    {"task":"caption", "smiles":"CC(=O)O", "text":"Acetic acid; a small carboxylic acid."},
    {"task":"gen",     "text":"Generate a small carboxylic acid with two carbons.", "smiles":"CC(=O)O"},
]
eval_rows = [
    {"task":"caption", "smiles":"c1ccccc1F", "text":"Fluorobenzene."},
    {"task":"gen",     "text":"an aromatic ring with one fluorine", "smiles":"c1ccccc1F"},
]

train_ds = UniDataset(train_rows)
eval_ds  = UniDataset(eval_rows)
collator = PadCollator(pad_id=tok.pad_token_id)

# ========= 训练配置（全参 SFT，无 LoRA） =========
deepspeed_cfg = {
  "zero_optimization": {"stage": 2, "overlap_comm": True, "reduce_scatter": True, "contiguous_gradients": True},
  "bf16": {"enabled": bool(USE_BF16)},
  "fp16": {"enabled": not USE_BF16},
}
with open("ds_z2.json","w") as f: json.dump(deepspeed_cfg, f, indent=2)

args = TrainingArguments(
    output_dir="./ckpts_uni_full_sft",
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=1e-5,           # 全参SFT；如担心语言漂移，可更小，如 5e-6
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    num_train_epochs=3,
    logging_steps=10,
    evaluation_strategy="steps",
    eval_steps=200,
    save_steps=200,
    save_total_limit=2,
    gradient_checkpointing=True,
    deepspeed="ds_z2.json",
    bf16=USE_BF16,
    report_to=[],
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    data_collator=collator,
    tokenizer=tok,
)

trainer.train()
trainer.save_model("./ckpts_uni_full_sft/final")
tok.save_pretrained("./ckpts_uni_full_sft/final_tok")
