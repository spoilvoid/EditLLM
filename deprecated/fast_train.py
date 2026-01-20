# run_taskaware_sft_ampoff.py
# 关键改动：1) Trainer(fp16=False, bf16=False)   2) model以float16加载但不启用AMP
#         3) 保留“任务分支loss + 行级清零 + 单卡省显存 + 打印输入输出”

import os, json, re
from dataclasses import dataclass
from typing import List, Dict
import torch
from torch import nn
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments

# ---------------- 基本路径 ----------------
TOKENIZER_DIR = "/data4/zengyu/AI4C/edit_llm/model/aggregated_tokens"    # 你的扩表分词器目录（含 <smi:...>）
BASE_MODEL    = "/data2/zengyu/models/Llama-2-7B-hf"   # 或者你的已合并权重路径
TRAIN_FILE    = "/data4/zengyu/AI4C/edit_llm/data/sample_train.jsonl"
TEST_FILE     = "/data4/zengyu/AI4C/edit_llm/data/sample_eval.jsonl"

# ---------------- 资源/显存（单卡不OOM） ----------------
MAX_LEN     = 1024          # 先用 1024 更稳；确认OK后再升回 2048
BATCH_SIZE  = 1
GRAD_ACC    = 1
NUM_EPOCHS  = 1

# 关闭 AMP，避免 GradScaler 参与（修复 Attempting to unscale FP16 gradients）
USE_FP16_AMP = False
USE_BF16_AMP = False

GRAD_CHECKPOINT = True
FREEZE_BACKBONE = True
UNFREEZE_LAST_K = 0

LR_EMB      = 2e-4
LR_BACKBONE = 5e-6
LAMBDA_CAPTION = 1.0
LAMBDA_GEN     = 1.0

MAX_GRAD_NORM = 0.0   # 继续禁用裁剪，减少潜在交互

# ---------------- SMILES 正则（与你一致） ----------------
SMI_REGEX = r"\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9]"
REGEX = re.compile(r"(" + SMI_REGEX + r"|.)")

SMI_BEG = "<SMILES>"
SMI_END = "</SMILES>"
NS_PFX  = "<smi:"
NS_SFX  = ">"

def ns(t: str) -> str: return f"{NS_PFX}{t}{NS_SFX}"

SPAN_PAT = re.compile(re.escape(SMI_BEG) + r"(.*?)" + re.escape(SMI_END), re.DOTALL)
def rewrite_for_tokenizer(text: str) -> str:
    def _rep(m):
        inner = m.group(1)
        toks = [t for t in REGEX.findall(inner) if t != ""]
        return SMI_BEG + "".join(ns(t) for t in toks) + SMI_END
    return SPAN_PAT.sub(_rep, text)

NS_PAT = re.compile(re.escape(NS_PFX) + r"(.*?)" + re.escape(NS_SFX))
def humanize_text(decoded: str) -> str:
    def _rep(m):
        inner = m.group(1)
        parts = NS_PAT.findall(inner)
        return SMI_BEG + "".join(parts) + SMI_END
    return SPAN_PAT.sub(_rep, decoded)

# ---------------- tokenizer ----------------
tok = AutoTokenizer.from_pretrained(TOKENIZER_DIR, use_fast=True)
if tok.pad_token is None:
    tok.add_special_tokens({"pad_token": "<PAD>"})
ID_SMI_B = tok.convert_tokens_to_ids(SMI_BEG)
ID_SMI_E = tok.convert_tokens_to_ids(SMI_END)
assert ID_SMI_B != tok.unk_token_id and ID_SMI_E != tok.unk_token_id

CHEM_PREFIX = "<smi:"
chem_ids = [i for s,i in tok.get_vocab().items() if s.startswith(CHEM_PREFIX) or s in (SMI_BEG, SMI_END)]
chem_ids = torch.tensor(sorted(set(chem_ids)))

# ---------------- model（以FP16权重加载，但不启用AMP） ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = True  # 速度更稳

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,   # 权重半精度，省显存
    low_cpu_mem_usage=True,
)
model.resize_token_embeddings(len(tok))
if GRAD_CHECKPOINT:
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
model.to(device)

# 冻结策略
if FREEZE_BACKBONE:
    for n,p in model.named_parameters():
        p.requires_grad = False
else:
    if UNFREEZE_LAST_K > 0:
        L = len(model.model.layers)
        for i in range(L-UNFREEZE_LAST_K, L):
            for p in model.model.layers[i].parameters():
                p.requires_grad = True

# 允许 embedding 更新（行级清零会放在 optimizer_step 里做）
in_emb  = model.get_input_embeddings()
out_emb = model.get_output_embeddings() or in_emb
in_emb.weight.requires_grad  = True
out_emb.weight.requires_grad = True

# ---------------- 指令模板 ----------------
SYS = "You are ChemLLM. Follow the instruction precisely.\n"
def prompt_caption(smiles: str) -> str:
    return f"{SYS}### Instruction:\nDescribe the following molecule.\n### Molecule:\n{SMI_BEG}{smiles}{SMI_END}\n### Answer:\n"
def prompt_gen(text: str) -> str:
    return f"{SYS}### Instruction:\n{text.strip()}\n### Answer (return SMILES inside tags):\n"

def tokenize_noadd(s: str):
    return tok(rewrite_for_tokenizer(s), add_special_tokens=False)["input_ids"]

TASK_CAPTION = 0
TASK_GEN     = 1

def build_item(ex: Dict) -> Dict:
    if ex["task"] == "caption":
        pr = prompt_caption(ex["smiles"])
        tg = ex["text"].strip()
        full = pr + tg
        enc = tok(rewrite_for_tokenizer(full), truncation=True, max_length=MAX_LEN)
        n_pr = len(tokenize_noadd(pr))
        labels = enc["input_ids"][:]
        labels[:n_pr] = [-100]*n_pr
        enc["labels"]   = labels
        enc["task_ids"] = TASK_CAPTION
        enc["meta"]     = {"pretty_in": pr, "pretty_tgt": tg}
        enc["smiles_span"] = (-1, -1)

    elif ex["task"] == "gen":
        pr = prompt_gen(ex["text"])
        tg = f"{SMI_BEG}{ex['smiles']}{SMI_END}"
        full = pr + tg
        enc = tok(rewrite_for_tokenizer(full), truncation=True, max_length=MAX_LEN)
        ids = enc["input_ids"][:]
        labels = [-100]*len(ids)

        n_pr = len(tokenize_noadd(pr))
        span = ids[n_pr:]
        st, ed = -1, -1
        try:
            st_rel = span.index(ID_SMI_B)
            ed_rel = span.index(ID_SMI_E, st_rel+1)
            st = n_pr + st_rel + 1
            ed = n_pr + ed_rel
            for i in range(st, ed):
                labels[i] = ids[i]
        except ValueError:
            pass

        enc["labels"]   = labels
        enc["task_ids"] = TASK_GEN
        enc["meta"]     = {"pretty_in": pr, "pretty_tgt": tg}
        enc["smiles_span"] = (st, ed)
    else:
        raise ValueError(f"Unknown task: {ex.get('task')}")
    return enc

# ---------------- 数据集/Collator ----------------
def read_jsonl(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

class JsonlDataset(Dataset):
    def __init__(self, rows: List[Dict]): self.rows = rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, i): return build_item(self.rows[i])

@dataclass
class PadCollator:
    pad_id: int
    def __call__(self, batch: List[Dict]):
        L = max(len(x["input_ids"]) for x in batch)
        in_ids, attn, labels, task_ids, metas, spans = [], [], [], [], [], []
        for x in batch:
            n = len(x["input_ids"]); padn = L - n
            in_ids.append(x["input_ids"] + [self.pad_id]*padn)
            attn.append([1]*n + [0]*padn)
            labels.append(x["labels"] + [-100]*padn)
            task_ids.append(x["task_ids"])
            metas.append(x["meta"])
            spans.append(x["smiles_span"])
        return {
            "input_ids": torch.tensor(in_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "task_ids": torch.tensor(task_ids, dtype=torch.long),
            "meta": metas,
            "spans": spans
        }

train_ds = JsonlDataset(read_jsonl(TRAIN_FILE))
test_ds  = JsonlDataset(read_jsonl(TEST_FILE))
collator = PadCollator(pad_id=tok.pad_token_id)

# ---------------- 任务感知 Trainer（loss分支 + 行级清零 + 打印） ----------------
class TaskAwareTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        task_ids = inputs.pop("task_ids")
        _spans   = inputs.pop("spans")
        labels   = inputs["labels"]
        outputs  = model(**{k:v for k,v in inputs.items() if k in ("input_ids","attention_mask","labels")})
        logits   = outputs.logits

        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1: ].contiguous()
        valid_mask   = (shift_labels != -100)

        task_w = torch.where(
            task_ids.view(-1,1).to(valid_mask.device)==0,
            torch.full_like(valid_mask, LAMBDA_CAPTION, dtype=shift_logits.dtype),
            torch.full_like(valid_mask, LAMBDA_GEN,     dtype=shift_logits.dtype)
        )

        loss_fct = nn.CrossEntropyLoss(reduction="none")
        loss_tok = loss_fct(shift_logits.view(-1, shift_logits.size(-1)),
                            shift_labels.view(-1))
        loss_tok = loss_tok.view(shift_labels.size())
        loss_tok = loss_tok * valid_mask.to(loss_tok.dtype) * task_w[:, :loss_tok.size(1)]

        denom = valid_mask.sum(dim=1).clamp(min=1).to(loss_tok.dtype)
        loss = (loss_tok.sum(dim=1) / denom).mean()
        return (loss, outputs) if return_outputs else loss

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None, **kwargs):
        # 在优化器step之前，行级清零非化学行的 embed 梯度（避免hooks与AMP交互）
        with torch.no_grad():
            in_emb = self.model.get_input_embeddings()
            if in_emb is not None and in_emb.weight.grad is not None:
                row_mask = torch.zeros(in_emb.num_embeddings, dtype=torch.bool, device=in_emb.weight.device)
                row_mask[chem_ids.to(in_emb.weight.device)] = True
                in_emb.weight.grad[~row_mask, :] = 0
            out_emb = self.model.get_output_embeddings()
            if out_emb is not None and (out_emb is not in_emb) and out_emb.weight.grad is not None:
                row_mask = torch.zeros(out_emb.num_embeddings, dtype=torch.bool, device=out_emb.weight.device)
                row_mask[chem_ids.to(out_emb.weight.device)] = True
                out_emb.weight.grad[~row_mask, :] = 0
        return super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure, **kwargs)

    def training_step(self, model, inputs):
        metas = inputs.get("meta", None)
        if metas:
            for m in metas:
                print("\n[TRAIN] INPUT =====")
                print(m["pretty_in"])
                print("[TRAIN] TARGET =====")
                print(m["pretty_tgt"])
        return super().training_step(model, inputs)

    def evaluation_loop(self, dataloader, description, prediction_loss_only=None, ignore_keys=None, metric_key_prefix="eval"):
        model = self._wrap_model(self.model, training=False, dataloader=dataloader)
        model.eval()
        for batch in dataloader:
            metas = batch.pop("meta")
            _ = batch.pop("spans")
            _ = batch.pop("task_ids")
            batch = {k:(v.to(model.device) if isinstance(v, torch.Tensor) else v) for k,v in batch.items()}
            with torch.no_grad():
                # print(tok.convert_ids_to_tokens(batch["input_ids"][0]))
                out = model.generate(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    max_new_tokens=128,
                    do_sample=False, num_beams=1,
                    eos_token_id=getattr(tok, "eos_token_id", None),
                    pad_token_id=tok.pad_token_id
                )
            for i in range(out.size(0)):
                src_text = tok.decode(batch["input_ids"][i].tolist(), skip_special_tokens=False)
                gen_text = tok.decode(out[i].tolist(),               skip_special_tokens=False)
                print("\n[EVAL] INPUT =====")
                print(humanize_text(src_text))
                print("[EVAL] GENERATED =====")
                print(humanize_text(gen_text))
                print("[EVAL] GOLD =====")
                print(metas[i]["pretty_tgt"])
        return super().evaluation_loop(dataloader, description, prediction_loss_only=True, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix)

# ---------------- 优化器分组 ----------------
emb_params = [in_emb.weight]
if out_emb is not in_emb:
    emb_params.append(out_emb.weight)

backbone_params = []
if not FREEZE_BACKBONE:
    for name,p in model.named_parameters():
        if p.requires_grad and (p is not in_emb.weight) and (out_emb is in_emb or p is not out_emb.weight):
            backbone_params.append(p)

param_groups = [{"params": emb_params, "lr": LR_EMB, "weight_decay": 0.0}]
if backbone_params:
    param_groups.append({"params": backbone_params, "lr": LR_BACKBONE, "weight_decay": 0.01})
optimizer = torch.optim.AdamW(param_groups)

# ---------------- 训练参数（禁用AMP/裁剪） ----------------
args = TrainingArguments(
    output_dir="./ckpt_taskaware_ampoff",
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=GRAD_ACC,
    num_train_epochs=NUM_EPOCHS,
    learning_rate=(LR_BACKBONE if backbone_params else LR_EMB),
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    logging_steps=1,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=1,
    report_to=[],
    fp16=False,             # 关键：不启用AMP
    bf16=False,             # 关键：不启用AMP
    gradient_checkpointing=GRAD_CHECKPOINT,
    max_grad_norm=MAX_GRAD_NORM,
)

# ---------------- Trainer ----------------
train_rows = read_jsonl(TRAIN_FILE)
test_rows  = read_jsonl(TEST_FILE)
trainer = TaskAwareTrainer(
    model=model,
    args=args,
    train_dataset=JsonlDataset(train_rows),
    eval_dataset=JsonlDataset(test_rows),
    data_collator=collator,
    tokenizer=tok,
    optimizers=(optimizer, None)
)

if __name__ == "__main__":
    trainer.train()
    trainer.evaluate()
    trainer.save_model("./ckpt_taskaware_ampoff/final")
    tok.save_pretrained("./ckpt_taskaware_ampoff/final_tok")
    print("\n[Done] Saved to ./ckpt_taskaware_ampoff/")
