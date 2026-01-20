import math
import os
import sys
import json
import random
from dataclasses import dataclass
from typing import List, Dict, Any
from tqdm import tqdm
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


class LoRADataset(Dataset):
    """
    """
    def __init__(
        self,
        task_jsonl_map: Dict[str, str],
        tokenizer: PreTrainedTokenizerBase,
        max_len: int,
        chem_prefix: str = DEFAULT_PREFIX,
        chem_suffix: str = DEFAULT_SUFFIX,
        smiles_start: str = DEFAULT_SMILES_START,
        smiles_end: str = DEFAULT_SMILES_END,
        regex: str = DEFAULT_SMILES_REGEX,
    ):
        super().__init__()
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
                for line in tqdm(f, desc=f"Loading {task_name}"):
                    line = line.strip()
                    if not line:
                        continue
                    item = json.loads(line)

                    prompt = build_prompt(item["input"])
                    full_text = self.start_token + prompt + item["output"] + self.end_token

                    # 这里不用截断，直接看真实长度
                    enc = self.tok(
                        full_text,
                        truncation=False,
                        add_special_tokens=False,
                    )
                    if len(enc["input_ids"]) > self.max_len:
                        continue

                    item["task_name"] = task_name
                    item["task_id"] = t_id

                    self.groups.append(item)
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
        item = self.groups[idx]
        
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
    

class BalancedTaskSampler(Sampler[int]):
    def __init__(
        self,
        dataset: LoRADataset,  # 数据集
        generator: torch.Generator = None,
    ):
        """
        dataset: SFTMultiTaskDataset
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