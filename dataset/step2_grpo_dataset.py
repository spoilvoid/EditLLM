import math
import os
import sys
import json
import random
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import torch
from torch.utils.data import Dataset, Sampler, BatchSampler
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


class GRPOGroupDataset(Dataset):
    """
    每个元素是一条 GRPO group（来自某个 task 的 jsonl）。
    我们在内部记录：
        - groups: 所有 group 的列表
        - task_id: group 属于哪个 task（0,1,...）
        - per_task_indices: 每个 task 对应的样本索引列表
        - task_jsonl_map: {task_name: jsonl_path}
    """
    def __init__(
        self,
        task_jsonl_map: Dict[str, str],
    ):
        super().__init__()
        # preprocessing
        # groups, task_ids are the same length of total data
        self.groups: List[dict] = []
        self.task_ids: List[int] = []

        # self.task_names: List[str] = []
        self.per_task_indices: Dict[int, List[int]] = {}
        self.task_name_to_id = {
            name: i for i, name in enumerate(task_jsonl_map.keys())
        }

        idx = 0
        for task_name, path in task_jsonl_map.items():
            t_id = self.task_name_to_id[task_name]
            # self.task_names.append(task_name)

            assert os.path.exists(path), f"{path} not found"

            per_task_idx_list = []
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    g = json.loads(line)
                    g["task_name"] = task_name
                    g["task_id"] = t_id

                    self.groups.append(g)
                    self.task_ids.append(t_id)
                    per_task_idx_list.append(idx)
                    idx += 1

            self.per_task_indices[t_id] = per_task_idx_list

        print("Loaded dataset:")
        for t_name, t_id in self.task_name_to_id.items():
            print(
                f"  task {t_name}: {len(self.per_task_indices[t_id])} groups"
            )

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, idx):
        return self.groups[idx]
    

class BalancedTaskSampler(Sampler[int]):
    def __init__(
        self,
        dataset: GRPOGroupDataset,  # 数据集
        generator: torch.Generator = None,
    ):
        """
        dataset: GRPOGroupDataset
        generator: 用于控制随机性
        """
        self.dataset = dataset
        self.generator = generator

        self.task_ids = sorted(dataset.per_task_indices.keys())  # task_id 列表
        self.num_tasks = len(self.task_ids)  # task 数量

        # 为每个 task 维护一个索引序列和游标
        self.task_state = {}
        for t in self.task_ids:
            indices = dataset.per_task_indices[t][:]  # 获取每个任务的样本索引
            self._shuffle_indices(indices)
            self.task_state[t] = {
                "indices": indices,  # 随机化的索引列表
                "cursor": 0,         # 游标指示当前位置
            }

        # 计算 groups_per_task，取最小的 task 可用数据量
        self.groups_per_task = min(len(indices) for indices in dataset.per_task_indices.values())
        self.num_samples = self.groups_per_task * self.num_tasks  # 每个 epoch 的总 group 数


    def _shuffle_indices(self, indices: List[int]):
        if self.generator is None:
            random.shuffle(indices)
        else:
            # 用 torch.Generator 保持可重复性
            perm = torch.randperm(len(indices), generator=self.generator).tolist()
            indices[:] = [indices[i] for i in perm]

    def __len__(self):
        # 返回每个 epoch 的 batch 数量
        return self.num_samples

    def __iter__(self):
        # 每个 epoch 调用一次 __iter__
        epoch_indices = []  # 记录每个 task 在 epoch 内的样本

        # 1. 为每个任务均匀采样样本
        for t in self.task_ids:
            state = self.task_state[t]
            indices = state["indices"]
            cursor = state["cursor"]

            for _ in range(self.groups_per_task):
                if cursor >= len(indices):
                    # 如果当前任务的数据用完，重新 shuffle 并从头开始
                    self._shuffle_indices(indices)
                    cursor = 0
                epoch_indices.append(indices[cursor])
                cursor += 1

            state["cursor"] = cursor

        # 2. 一个epoch的所有样本打乱样本顺序
        self._shuffle_indices(epoch_indices)

        for index in epoch_indices:
            yield index


@dataclass
class GRPOCollator:
    """
    collator 做几件事：
        - 展平 group: (G 个 group, 每个 K_i 个 candidate) → one big list
        - 对每个 candidate 构造完整 text = prompt + answer
        - 记录:
            group_indices: 每个样本属于哪一个 group
            rewards: 每个样本的标量 reward
            answer_mask: 标记哪些 token 是 answer（用于算 logprob）
    """

    tokenizer: PreTrainedTokenizerBase
    pad_id: int
    max_len: int = 1024 
    start_token: str = DEFAULT_START
    end_token: str = DEFAULT_END

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        batch: List[Dict] = []

        # 展平 group
        group_id = 0
        for g in features:
            # print("processing collator: ", g)
            prompt = g["prompt"]
            candidates = g["candidates"]
            for c in candidates:
                ans_smi = c["smiles"]
                r = float(c["reward"])

                prompt = build_prompt(prompt)
                full_text = self.start_token + prompt + self.tokenizer.smiles_start + ans_smi + self.tokenizer.smiles_end + self.end_token

                enc = self.tokenizer(
                    full_text,
                    truncation=True,
                    max_length=self.max_len,
                    add_special_tokens=False,
                )

                labels = mask_instruction_labels(
                    self.tokenizer,
                    prefix_prompt=self.start_token+prompt,
                    full_ids=enc["input_ids"],
                )        
                enc["labels"] = labels
                enc["reward"] = r
                enc["group_id"] = group_id

                batch.append(enc)

            group_id += 1

        # padding
        batch = self._pad_batch(batch)
        return batch

    def _pad_batch(self, batch: List[Dict]):
        # 先确定本 batch 内的最大长度，再和 max_len 取个 min 防止爆长
        L_batch = max(len(x["input_ids"]) for x in batch)
        L = min(self.max_len, L_batch)

        input_ids, attns, labels, rewards, group_ids = [], [], [], [], []

        for x in batch:
            ids = x["input_ids"][:L]
            lbl = x["labels"]

            # 先对齐 labels 和 input_ids 的长度
            if len(lbl) < len(ids):
                lbl = lbl + [-100] * (len(ids) - len(lbl))
            elif len(lbl) > len(ids):
                lbl = lbl[:len(ids)]

            n = len(ids)
            pad_n = L - n

            input_ids.append(ids + [self.pad_id] * pad_n)
            attns.append([1] * n + [0] * pad_n)
            labels.append(lbl + [-100] * pad_n)
            rewards.append(x["reward"])
            group_ids.append(x["group_id"])

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attns, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "rewards": torch.tensor(rewards, dtype=torch.float32),
            "group_indices": torch.tensor(group_ids, dtype=torch.long),
        }


class MaxCandidateBatchSampler(Sampler[List[int]]):
    """
    按“group 展开后的 candidate 条数”来控制 batch 大小：
        - 以 BalancedTaskSampler 为基础顺序
        - 按顺序累加 group，直到 candidate 总数即将超过上限，就 yield 当前 batch
        - 确保每个 group 内的所有 candidate 都在同一个 batch 中，不做截断
    """
    def __init__(
        self,
        base_sampler: Sampler[int],
        dataset: GRPOGroupDataset,
        max_candidates_per_batch: int,
    ):
        self.base_sampler = base_sampler
        self.dataset = dataset
        self.max_candidates_per_batch = max_candidates_per_batch

        # 预先缓存每个 group 的 candidate 数，避免在 __iter__ 里频繁读 json
        self.group_sizes = []
        for idx in range(len(dataset)):
            g = dataset[idx]
            self.group_sizes.append(len(g["candidates"]))

    def __iter__(self):
        batch: List[int] = []
        cur_size = 0

        for idx in self.base_sampler:
            g_size = self.group_sizes[idx]

            # 如果单个 group 本身就比上限大，就单独成一个 batch（否则无解）
            if g_size >= self.max_candidates_per_batch:
                if batch:
                    yield batch
                    batch = []
                    cur_size = 0
                yield [idx]
                continue

            # 如果再塞一个 group 就会超过上限，则先把当前 batch 交出去
            if batch and (cur_size + g_size > self.max_candidates_per_batch):
                yield batch
                batch = [idx]
                cur_size = g_size
            else:
                batch.append(idx)
                cur_size += g_size

        if batch:
            yield batch

    def __len__(self):
        # 粗略估算一下 batch 数量，用于 tqdm；不严格没关系
        total_cand = sum(self.group_sizes)
        return max(1, math.ceil(total_cand / self.max_candidates_per_batch))


class GroupOnlineDataset(Dataset):
    """
    每行一个 group（cluster_filter_v2.py 输出）：
      {
        "task": "edit_grpo_multi",
        "group_id": "...",
        "scaffold": "...",
        "objectives": [...],
        "prompt": "...",
        "source": {"smiles": "...", "props": {...}},
        ...
      }
    """
    def __init__(self,
        data_dir: str,
        tokenizer: PreTrainedTokenizerBase,
        max_len: int,
        split: Optional[str] = None,
        file_suffix: str = ".jsonl",
        chem_prefix: str = DEFAULT_PREFIX,
        chem_suffix: str = DEFAULT_SUFFIX,
        smiles_start: str = DEFAULT_SMILES_START,
        smiles_end: str = DEFAULT_SMILES_END,
        regex: str = DEFAULT_SMILES_REGEX,
    ):
        """
        data_dir can be:
          1) a directory containing *.jsonl
          2) a root directory containing subfolders like train/ and val/
          3) a single .jsonl file path

        If split is provided and data_dir/split exists, we will read from that subfolder.
        This makes it compatible with datasets organized as:
          data_dir/train/task_101_hard.jsonl
          data_dir/val/task_101_hard.jsonl
        """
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
        self.rows: List[Dict[str, Any]] = []
        self.data_dir = data_dir
        self.split = split

        base_dir = data_dir
        if split is not None:
            cand = os.path.join(data_dir, split)
            if os.path.isdir(cand):
                base_dir = cand

        # allow passing a single jsonl file
        if os.path.isfile(base_dir) and base_dir.endswith(file_suffix):
            files = [base_dir]
            self.base_dir = os.path.dirname(base_dir)
        else:
            assert os.path.isdir(base_dir), f"Not a directory or jsonl file: {base_dir}"
            files = sorted([os.path.join(base_dir, fn) for fn in os.listdir(base_dir) if fn.endswith(file_suffix)])

            # auto-detect train/val under root if needed
            if len(files) == 0 and split is None:
                for sub in ("train", "val"):
                    cand = os.path.join(base_dir, sub)
                    if os.path.isdir(cand):
                        subfiles = sorted([os.path.join(cand, fn) for fn in os.listdir(cand) if fn.endswith(file_suffix)])
                        if len(subfiles) > 0:
                            base_dir = cand
                            files = subfiles
                            break

            self.base_dir = base_dir
            assert len(files) > 0, (
                f"No {file_suffix} found in {base_dir}. "
                f"If your dataset is organized as <root>/train and <root>/val, "
                f"pass --train_dir <root> (and optional --val_dir <root>) or use split='train'."
            )

        for fp in files:
            with open(fp, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    prompt = obj.get("prompt", None) or obj.get("input", None)
                    if not prompt:
                        continue
                    else:
                        prompt = self.start_token + build_prompt(prompt)
                        obj["prompt"] = prompt
                    # 必需字段
                    if "scaffold" not in obj or "objectives" not in obj or "source" not in obj:
                        continue
                    if "props" not in obj["source"]:
                        continue
                    # attach provenance for debugging
                    obj.setdefault("_src_file", os.path.basename(fp))
                    obj.setdefault("_src_dir", os.path.basename(self.base_dir))
                    self.rows.append(obj)

        assert len(self.rows) > 0, "Empty GroupPromptDataset"

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.rows[idx]

    def build_prop_scales(self, frac: float = 0.5) -> Dict[str, Dict[str, float]]:
        prop_keys = set()
        for r in self.rows:
            for obj in r.get("objectives", []):
                if "prop_key" in obj:
                    prop_keys.add(obj["prop_key"])
        prop_keys = sorted(list(prop_keys))

        molecules = []
        for r in self.rows:
            molecules.append({"props": r["source"]["props"]})
        return compute_property_scales(molecules, prop_keys=prop_keys, frac=frac)


def compute_property_scales(molecules, prop_keys, frac=0.5):
    """
    同 cluster_filter_v2.py：delta_scale = frac * (p95 - p5)
    molecules: list of {"props": {...}}
    """
    scales = {}
    for key in prop_keys:
        vals = []
        for m in molecules:
            v = m["props"].get(key, None)
            if v is None:
                continue
            vals.append(float(v))
        if not vals:
            continue

        arr = np.array(vals, dtype=np.float32)
        p5 = float(np.quantile(arr, 0.05))
        p95 = float(np.quantile(arr, 0.95))
        rng = max(p95 - p5, 1e-6)
        delta_scale = frac * rng

        scales[key] = {
            "p5": p5,
            "p95": p95,
            "range": rng,
            "delta_scale": float(delta_scale),
        }
    return scales


def collate_groups(examples: List[Dict[str, Any]], tokenizer, max_length: int):
    prompts = [ex.get("prompt") or ex.get("input") for ex in examples]
    enc = tokenizer(
        prompts,
        padding=True,
        padding_side="left",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
        add_special_tokens=False,
    )
    return {
        "prompt_input_ids": enc["input_ids"],
        "prompt_attention_mask": enc["attention_mask"],
        "metas": examples,
    }


PROP_SCALES = {
    "logP": {
        "p5": -1.1433000000000002,
        "p95": 5.70647,
        "range": 6.84977,
        "delta_scale": 3.424885
    },
    "TPSA": {
        "p5": 23.550000000000004,
        "p95": 161.98,
        "range": 138.42999999999998,
        "delta_scale": 69.21499999999999
    },
    "QED": {
        "p5": 0.21734089486791294,
        "p95": 0.8891842946247762,
        "range": 0.6718433997568632,
        "delta_scale": 0.3359216998784316
    },
    "HBD": {
        "p5": 0.0,
        "p95": 5.0,
        "range": 5.0,
        "delta_scale": 2.5
    },
    "HBA": {
        "p5": 1.0,
        "p95": 9.0,
        "range": 8.0,
        "delta_scale": 4.0
    }
}


SOFT_THRESHOLD_TASK_DICT = {
    "101": [{
        "prop_key": "logP",
        "direction": "decrease",
        "weight": 1.0,            # 这个属性在总 reward 中的权重
        "threshold": 0,
    }],
    "102": [{
        "prop_key": "logP",
        "direction": "increase",
        "weight": 1.0,            # 这个属性在总 reward 中的权重
        "threshold": 0,
    }],
    "103": [{
        "prop_key": "QED",
        "direction": "increase",
        "weight": 1.0,            # 这个属性在总 reward 中的权重
        "threshold": 0,
    }],
    "104": [{
        "prop_key": "QED",
        "direction": "decrease",
        "weight": 1.0,            # 这个属性在总 reward 中的权重
        "threshold": 0,
    }],
    "105": [{
        "prop_key": "TPSA",
        "direction": "decrease",
        "weight": 1.0,            # 这个属性在总 reward 中的权重
        "threshold": 0,
    }],
    "106": [{
        "prop_key": "TPSA",
        "direction": "increase",
        "weight": 1.0,            # 这个属性在总 reward 中的权重
        "threshold": 0,
    }],
    "107": [{
        "prop_key": "HBA",
        "direction": "increase",
        "weight": 1.0,            # 这个属性在总 reward 中的权重
        "threshold": 0,
    }],
    "108": [{
        "prop_key": "HBD",
        "direction": "increase",
        "weight": 1.0,            # 这个属性在总 reward 中的权重
        "threshold": 0,
    }],
    "201": [
        {
            "prop_key": "logP",
            "direction": "decrease",
            "weight": 1.0,            # 这个属性在总 reward 中的权重
            "threshold": 0,
        },
        {
            "prop_key": "HBA",
            "direction": "increase",
            "weight": 1.0,            # 这个属性在总 reward 中的权重
            "threshold": 0,
        }
    ],
    "202": [
        {
            "prop_key": "logP",
            "direction": "increase",
            "weight": 1.0,            # 这个属性在总 reward 中的权重
            "threshold": 0,
        },
        {
            "prop_key": "HBA",
            "direction": "increase",
            "weight": 1.0,            # 这个属性在总 reward 中的权重
            "threshold": 0,
        }
    ],
    "203": [
        {
            "prop_key": "logP",
            "direction": "decrease",
            "weight": 1.0,            # 这个属性在总 reward 中的权重
            "threshold": 0,
        },
        {
            "prop_key": "HBD",
            "direction": "increase",
            "weight": 1.0,            # 这个属性在总 reward 中的权重
            "threshold": 0,
        }
    ],
    "204": [
        {
            "prop_key": "logP",
            "direction": "increase",
            "weight": 1.0,            # 这个属性在总 reward 中的权重
            "threshold": 0,
        },
        {
            "prop_key": "HBD",
            "direction": "increase",
            "weight": 1.0,            # 这个属性在总 reward 中的权重
            "threshold": 0,
        }
    ],
    "205": [
        {
            "prop_key": "logP",
            "direction": "decrease",
            "weight": 1.0,            # 这个属性在总 reward 中的权重
            "threshold": 0,
        },
        {
            "prop_key": "TPSA",
            "direction": "decrease",
            "weight": 1.0,            # 这个属性在总 reward 中的权重
            "threshold": 0,
        }
    ],
    "206": [
        {
            "prop_key": "logP",
            "direction": "decrease",
            "weight": 1.0,            # 这个属性在总 reward 中的权重
            "threshold": 0,
        },
        {
            "prop_key": "TPSA",
            "direction": "increase",
            "weight": 1.0,            # 这个属性在总 reward 中的权重
            "threshold": 0,
        }
    ],
}


HARD_THRESHOLD_TASK_DICT = {
    "101": [{
        "prop_key": "logP",
        "direction": "decrease",
        "weight": 1.0,            # 这个属性在总 reward 中的权重
        "threshold": 0.5,
    }],
    "102": [{
        "prop_key": "logP",
        "direction": "increase",
        "weight": 1.0,            # 这个属性在总 reward 中的权重
        "threshold": 0.5,
    }],
    "103": [{
        "prop_key": "QED",
        "direction": "increase",
        "weight": 1.0,            # 这个属性在总 reward 中的权重
        "threshold": 0.1,
    }],
    "104": [{
        "prop_key": "QED",
        "direction": "decrease",
        "weight": 1.0,            # 这个属性在总 reward 中的权重
        "threshold": 0.1,
    }],
    "105": [{
        "prop_key": "TPSA",
        "direction": "decrease",
        "weight": 1.0,            # 这个属性在总 reward 中的权重
        "threshold": 10,
    }],
    "106": [{
        "prop_key": "TPSA",
        "direction": "increase",
        "weight": 1.0,            # 这个属性在总 reward 中的权重
        "threshold": 10,
    }],
    "107": [{
        "prop_key": "HBA",
        "direction": "increase",
        "weight": 1.0,            # 这个属性在总 reward 中的权重
        "threshold": 1,
    }],
    "108": [{
        "prop_key": "HBD",
        "direction": "increase",
        "weight": 1.0,            # 这个属性在总 reward 中的权重
        "threshold": 1,
    }],
    "201": [
        {
            "prop_key": "logP",
            "direction": "decrease",
            "weight": 1.0,            # 这个属性在总 reward 中的权重
            "threshold": 0.5,
        },
        {
            "prop_key": "HBA",
            "direction": "increase",
            "weight": 1.0,            # 这个属性在总 reward 中的权重
            "threshold": 1,
        }
    ],
    "202": [
        {
            "prop_key": "logP",
            "direction": "increase",
            "weight": 1.0,            # 这个属性在总 reward 中的权重
            "threshold": 0.5,
        },
        {
            "prop_key": "HBA",
            "direction": "increase",
            "weight": 1.0,            # 这个属性在总 reward 中的权重
            "threshold": 1,
        }
    ],
    "203": [
        {
            "prop_key": "logP",
            "direction": "decrease",
            "weight": 1.0,            # 这个属性在总 reward 中的权重
            "threshold": 0.5,
        },
        {
            "prop_key": "HBD",
            "direction": "increase",
            "weight": 1.0,            # 这个属性在总 reward 中的权重
            "threshold": 1,
        }
    ],
    "204": [
        {
            "prop_key": "logP",
            "direction": "increase",
            "weight": 1.0,            # 这个属性在总 reward 中的权重
            "threshold": 0.5,
        },
        {
            "prop_key": "HBD",
            "direction": "increase",
            "weight": 1.0,            # 这个属性在总 reward 中的权重
            "threshold": 1,
        }
    ],
    "205": [
        {
            "prop_key": "logP",
            "direction": "decrease",
            "weight": 1.0,            # 这个属性在总 reward 中的权重
            "threshold": 0.5,
        },
        {
            "prop_key": "TPSA",
            "direction": "decrease",
            "weight": 1.0,            # 这个属性在总 reward 中的权重
            "threshold": 10,
        }
    ],
    "206": [
        {
            "prop_key": "logP",
            "direction": "decrease",
            "weight": 1.0,            # 这个属性在总 reward 中的权重
            "threshold": 0.5,
        },
        {
            "prop_key": "TPSA",
            "direction": "increase",
            "weight": 1.0,            # 这个属性在总 reward 中的权重
            "threshold": 10,
        }
    ],
}


class GRPOEvalDataset(Dataset):
    """
    每个元素是一条 GRPO group（来自某个 task 的 jsonl）。
    我们在内部记录：
        - groups: 所有 group 的列表
        - task_id: group 属于哪个 task（0,1,...）
        - per_task_indices: 每个 task 对应的样本索引列表
        - task_jsonl_map: {task_name: jsonl_path}
    """
    def __init__(
        self,
        jsonl_path: str,
        objectives: List[Dict[str, Any]],
        tokenizer: PreTrainedTokenizerBase,
        max_len: int,
        chem_prefix: str = DEFAULT_PREFIX,
        chem_suffix: str = DEFAULT_SUFFIX,
        smiles_start: str = DEFAULT_SMILES_START,
        smiles_end: str = DEFAULT_SMILES_END,
        regex: str = DEFAULT_SMILES_REGEX,
    ):
        super().__init__()
        # preprocessing
        # groups, task_ids are the same length of total data
        self.rows = [json.loads(l) for l in open(jsonl_path, "r", encoding="utf-8") if l.strip()]
        self.objectives = objectives
        self.tok = tokenizer
        self.max_len = max_len
        self.chem_prefix = chem_prefix
        self.chem_suffix = chem_suffix
        self.smiles_start = smiles_start
        self.smiles_end = smiles_end
        self.regex = regex
        self.start_token = self.tok.convert_ids_to_tokens(tokenizer.bos_token_id)
        self.end_token = self.tok.convert_ids_to_tokens(tokenizer.eos_token_id)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        item = self.rows[idx]
        
        prompt = self.start_token + build_prompt(item["prompt"])

        enc = self.tok(
            prompt,
            truncation=True,
            max_length=self.max_len,
            add_special_tokens=False,
        )
        
        enc["source"] = item["source"]
        return enc