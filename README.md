# EditLLM: Molecular Editing with Large Language Models

[English](#english) | [中文](#中文)

---

<a name="english"></a>
# English

## Overview

EditLLM is a molecular editing framework based on Large Language Models (LLMs). The project implements a multi-stage training pipeline that transforms a pre-trained LLM into a molecular editing model capable of understanding and generating chemical structures (SMILES notation).

**Base Model:** Llama-2-7B-hf

**Training Pipeline:**
1. **Stage 0 (Pretrain)**: Chemistry vocabulary expansion and pretraining
2. **Stage 1 (SFT)**: Modality translation supervised fine-tuning
3. **Stage 2 (LoRA + GRPO)**: Format warmup (LoRA SFT) → LoRA merge → Online GRPO reinforcement learning

---

## Project Structure

```
EditLLM/
├── checkpoint/                    # Model checkpoints (generated during training)
├── config/                        # DeepSpeed configuration files
│   ├── deepspeed_step0.json       # DeepSpeed config for pretraining
│   ├── deepspeed_step1.json       # DeepSpeed config for SFT
│   ├── deepspeed_step2.json       # DeepSpeed config for GRPO
│   └── smiles_added_tokens.json   # SMILES vocabulary tokens
├── data/                          # Training/evaluation data
├── dataset/                       # Dataset implementations
│   ├── step0_pretrain_dataset.py      # Basic pretrain dataset
│   ├── step0_pretrain_dataset_v3.py   # ★ Packed pretrain dataset (recommended)
│   ├── step1_sft_dataset.py
│   ├── step2_grpo_dataset.py
│   └── step2_lora_dataset.py
├── model/                         # [DEPRECATED] Not used in current pipeline
├── tokenizer/                     # Tokenizer implementations
│   ├── aggregated_tokenizer/      # ★ MolBART-based tokenizer (recommended)
│   ├── aggregated_tokenizer.py    # SmilesAwareTokenizer class
│   ├── chunked_tokenizer/         # Chunked tokenizer with aggregated tokens
│   └── chunked_tokenizer.py       # Shorter sequence length variant
├── utils/                         # Utility functions
│   ├── model_utils.py             # SplitEmbedding, model helpers
│   └── smiles_utils.py            # SMILES processing utilities
├── vina_module/                   # [DEPRECATED] Not used in current pipeline
│
├── step0_pretrain_train.py        # Stage 0: SMILES-only pretraining
├── step0_pretrain_train_v3.py     # ★ Stage 0: SMILES + chemistry text pretraining (recommended)
├── step0_eval.py                  # [NOT USED] Stage 0 evaluation (not meaningful)
├── step0_eval.sh                  # [NOT USED] Stage 0 evaluation script
│
├── merge_model.py                 # Merge SplitEmbedding into standard model
│
├── step1_sft_train.py             # Stage 1: Supervised fine-tuning
├── step1_eval.py                  # Stage 1: Evaluation
├── step1_eval_token.sh            # Stage 1: Evaluation script example
│
├── step2_lora_train.py            # Stage 2: LoRA fine-tuning (recommended)
├── step2_grpo_train_offline.py    # Stage 2: Offline GRPO training
├── step2_grpo_train_online.py     # Stage 2: Online GRPO (reinforcement learning)
├── step2_eval.py                  # Stage 2: Molecular editing evaluation
├── step2_eval.sh                  # Stage 2: Evaluation script example
│
├── merge_lora.py                  # Merge LoRA weights into base model
│
├── requirements.txt               # Python dependencies
└── conda_env.md                   # Conda environment setup
```

### Important Notes

**Deprecated Modules:**

- `model/` - Not used in current pipeline, kept for historical reference
- `vina_module/` - Molecular docking module, not used in current pipeline

**Dataset Packing:**

- `step0_pretrain_dataset_v3.py` uses **sequence packing** to concatenate multiple samples into a single sequence, maximizing utilization of `max_len` and improving training efficiency

**Tokenizer Options:**

| Tokenizer              | Description                                              | Use Case                      |
|------------------------|----------------------------------------------------------|-------------------------------|
| `aggregated_tokenizer` | Based on MolBART tokenizer, standard SMILES tokenization | **Recommended** for most cases |
| `chunked_tokenizer`    | Adds aggregated tokens to reduce average sequence length | For longer SMILES sequences   |

**Shell Script Examples:**

- All `.sh` files serve as **reference examples** for training/evaluation commands
- Default configuration: **Single node with 4 GPUs** (`deepspeed --num_gpus=4`)

---

## Environment Setup

Please refer to `conda_env.md` for the actual environment installation instructions.

```bash
# Create conda environment
conda create -n editllm python=3.10
conda activate editllm

# Install dependencies
pip install numpy==1.26.4
pip install pandas
pip install sentencepiece
pip install rdkit
pip install nltk python_Levenshtein rouge_score
pip install lmdb

# Install PyTorch (CUDA 12.1)
pip install torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cu121

# Install training dependencies
pip install deepspeed==0.18.2 transformers==4.57.1 datasets==4.4.1 peft==0.17.1
```

---

## Training Pipeline

### Stage 0: Chemistry Pretraining

**Purpose**: Expand the vocabulary with SMILES tokens and pretrain the model to understand chemical structures.

**Training Script Options**:

| Script | Description |
|--------|-------------|
| `step0_pretrain_train.py` | SMILES-only pretraining |
| `step0_pretrain_train_v3.py` | **Recommended**: SMILES + chemistry text joint pretraining |

**Loss Function**:

- **Causal Language Modeling (CLM) Loss**: Standard next-token prediction loss
- The model learns to predict the next token in SMILES sequences and chemistry text
- Only the **newly added SMILES token embeddings** and **last N transformer layers** are trained (controlled by `--freeze_strategy` and `--train_last_n_layers`)

**Training Command** (using recommended v3):

```bash
deepspeed --num_gpus=4 step0_pretrain_train_v3.py \
    --tokenizer_dir tokenizer/aggregated_tokenizer \
    --model_path /path/to/Llama-2-7B-hf \
    --train_dir data/step0_pretrain/train \
    --test_dir data/step0_pretrain/test \
    --output_dir checkpoint/step0_pretrain \
    --log_dir logs/step0_pretrain \
    --batch_size 8 \
    --grad_accum 4 \
    --epochs 1 \
    --lr 2e-5 \
    --max_len 512 \
    --save_steps 1000 \
    --freeze_strategy partial \
    --train_last_n_layers 4 \
    --deepspeed_path config/deepspeed_step0.json
```

**Key Parameters**:

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--tokenizer_dir` | Path to SMILES-aware tokenizer | `tokenizer/aggregated_tokenizer` |
| `--model_path` | Base LLM path (Llama-2-7B-hf) | - |
| `--freeze_strategy` | `partial` (freeze except last N layers) or `none` | `partial` |
| `--train_last_n_layers` | Number of layers to train | `4` |
| `--smiles_token_ratio` | SMILES vs text token ratio | `0.6` |

> **Note**: `step0_eval.py` is not meaningful for evaluation and can be ignored.

---

### Model Merging (Post Stage 0)

**Purpose**: Convert the SplitEmbedding model into a standard HuggingFace model that can be loaded with `AutoModel`.

**Script**: `merge_model.py`

```bash
python merge_model.py \
    --tokenizer_dir tokenizer/aggregated_tokenizer \
    --base_dir /path/to/Llama-2-7B-hf \
    --finetuned_dir checkpoint/step0_pretrain/checkpoint-XXXX \
    --output_dir checkpoint/step0_pretrain_merged
```

**Key Parameters**:
| Parameter | Description |
|-----------|-------------|
| `--base_dir` | Original Llama model path |
| `--finetuned_dir` | Stage 0 checkpoint path |
| `--output_dir` | Output path for merged model |

**Output**: A standard HuggingFace model that can be loaded with:
```python
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("checkpoint/step0_pretrain_merged")
```

---

### Stage 1: Supervised Fine-Tuning (SFT)

**Purpose**: Train the modality translation model to convert between text descriptions and molecular structures.

**Training Script**: `step1_sft_train.py`

```bash
deepspeed --num_gpus=4 step1_sft_train.py \
    --tokenizer_dir tokenizer/aggregated_tokenizer \
    --model_path checkpoint/step0_pretrain_merged \
    --train_dir data/step1_sft/train \
    --valid_dir data/step1_sft/valid \
    --test_dir data/step1_sft/test \
    --output_dir checkpoint/step1_sft \
    --log_dir logs/step1_sft \
    --batch_size 8 \
    --grad_accum 4 \
    --epochs 3 \
    --lr 2e-5 \
    --emb_lr_factor 0.3 \
    --max_len 1024 \
    --save_steps 1000 \
    --deepspeed_path config/deepspeed_step1.json
```

**Key Parameters**:
| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model_path` | Merged model from Stage 0 | - |
| `--emb_lr_factor` | Learning rate multiplier for embeddings | `0.3` |
| `--max_len` | Maximum sequence length | `1024` |

**Evaluation**:
```bash
python step1_eval.py \
    --tokenizer_dir tokenizer/aggregated_tokenizer \
    --model_path checkpoint/step1_sft/final_model \
    --test_dir data/step1_sft/test \
    --output_dir checkpoint/step1_sft/eval_results \
    --batch_size 16
```

**Evaluation Metrics**:
- **Text tasks**: ROUGE-1/2/L, BLEU-2/4, METEOR
- **Molecule tasks**: Validity, Exact Match, BLEU-4, Levenshtein, MACCS/RDK/Morgan fingerprint similarity, FCD

---

### Stage 2 Overview: Molecular Editing Training

Stage 2 trains the molecular editing capability through a **three-step process**:

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  Step 2.1       │     │  Step 2.2       │     │  Step 2.3       │
│  LoRA SFT       │────▶│  Merge LoRA     │────▶│  Online GRPO    │
│  (Format Warmup)│     │  (Fix Policy)   │     │  (RL Training)  │
└─────────────────┘     └─────────────────┘     └─────────────────┘
```

| Step | Script | Purpose |
|------|--------|---------|
| 2.1 | `step2_lora_train.py` | Format warmup with LoRA SFT (**recommended**) |
| 2.1 (alt) | `step2_grpo_train_offline.py` | Alternative: offline GRPO for format warmup |
| 2.2 | `merge_lora.py` | Merge LoRA weights to fix the base/reference policy |
| 2.3 | `step2_grpo_train_online.py` | Online GRPO reinforcement learning |

> **Why this workflow?** The LoRA SFT warmup (Step 2.1) helps the model learn the output format before RL training. After merging (Step 2.2), the merged model serves as a **fixed reference policy** for computing KL divergence during online GRPO (Step 2.3).

---

### Stage 2.1: LoRA Fine-Tuning (Recommended)

**Purpose**: Efficient fine-tuning using LoRA for format warmup before GRPO training. This step has better performance than offline GRPO.

**Training Script**: `step2_lora_train.py`

```bash
deepspeed --num_gpus=4 step2_lora_train.py \
    --tokenizer_dir tokenizer/aggregated_tokenizer \
    --model_path checkpoint/step1_sft/final_model \
    --train_dir data/step2_grpo/train \
    --output_dir checkpoint/step2_lora \
    --log_dir logs/step2_lora \
    --batch_size 8 \
    --grad_accum 4 \
    --epochs 3 \
    --lr 1e-4 \
    --max_len 1024 \
    --save_steps 1000 \
    --deepspeed_path config/deepspeed_step2.json
```

**LoRA Configuration** (hardcoded in script):
```python
LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)
```

---

### Stage 2.1 (Alternative): Offline GRPO

**Purpose**: Group Relative Policy Optimization with pre-computed rewards for format warmup.

**Training Script**: `step2_grpo_train_offline.py`

```bash
deepspeed --num_gpus=4 step2_grpo_train_offline.py \
    --tokenizer_dir tokenizer/aggregated_tokenizer \
    --model_path checkpoint/step1_sft/final_model \
    --train_dir data/step2_grpo/train \
    --output_dir checkpoint/step2_grpo_offline \
    --log_dir logs/step2_grpo_offline \
    --batch_size 4 \
    --grad_accum 8 \
    --epochs 2 \
    --lr 5e-6 \
    --kl_beta 1e-3 \
    --sft_coef 0.0 \
    --deepspeed_path config/deepspeed_step2.json
```

**Key Parameters**:
| Parameter | Description | Default |
|-----------|-------------|---------|
| `--kl_beta` | KL divergence penalty coefficient | `1e-3` |
| `--sft_coef` | SFT loss coefficient | `0.0` |
| `--adv_norm` | Normalize advantages | `False` |

---

### Stage 2.2: LoRA Merging

**Purpose**: Merge LoRA weights into the base model to create a fixed reference policy for online GRPO.

**Script**: `merge_lora.py`

```bash
python merge_lora.py \
    --tokenizer_dir tokenizer/aggregated_tokenizer \
    --base_dir checkpoint/step1_sft/final_model \
    --lora_dir checkpoint/step2_lora/final_model \
    --output_dir checkpoint/step2_lora_merged
```

**Key Parameters**:
| Parameter | Description |
|-----------|-------------|
| `--base_dir` | Stage 1 SFT model path |
| `--lora_dir` | LoRA checkpoint path |
| `--output_dir` | Output path for merged model |

---

### Stage 2.3: Online GRPO (Reinforcement Learning)

**Purpose**: Online reinforcement learning with real-time reward computation for molecular editing.

**Training Script**: `step2_grpo_train_online.py`

```bash
deepspeed --num_gpus=4 step2_grpo_train_online.py \
    --tokenizer_dir tokenizer/aggregated_tokenizer \
    --model_path checkpoint/step2_lora_merged \
    --lora_path "" \
    --train_dir data/step2_grpo/train \
    --output_dir checkpoint/step2_grpo_online \
    --log_dir logs/step2_grpo_online \
    --batch_size 4 \
    --grad_accum 8 \
    --epochs 5 \
    --lr 1e-6 \
    --kl_beta 1e-3 \
    --clip_eps 0.2 \
    --ppo_epochs 1 \
    --num_samples 4 \
    --max_new_tokens 256 \
    --temperature 0.7 \
    --save_steps 500 \
    --deepspeed_path config/deepspeed_step2.json
```

**Key Parameters**:
| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model_path` | Merged model (LoRA + base) | - |
| `--lora_path` | Additional LoRA path (optional) | `""` |
| `--clip_eps` | PPO clipping epsilon | `0.2` |
| `--kl_beta` | KL penalty coefficient | `1e-3` |
| `--ppo_epochs` | PPO update epochs per batch | `1` |
| `--num_samples` | Samples per prompt for rollout | `4` |
| `--temperature` | Sampling temperature | `0.7` |
| `--reward_w_scf` | Scaffold match reward weight | - |
| `--recovery_kl_beta` | KL coefficient for recovery updates | - |
| `--recovery_sft_coef` | SFT coefficient for recovery updates | - |

**Evaluation**:
```bash
python step2_eval.py \
    --tokenizer_dir tokenizer/aggregated_tokenizer \
    --model_path checkpoint/step2_lora_merged \
    --lora_path checkpoint/step2_grpo_online/step_XXXX/adapter \
    --test_dir data/step2_grpo/test \
    --output_dir checkpoint/step2_grpo_online/eval_results \
    --batch_size 8 \
    --num_beams 10 \
    --num_return_sequences 5
```

---

## Complete Training Workflow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              Training Pipeline                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐                                                           │
│  │   Llama-2    │                                                           │
│  │   (Base)     │                                                           │
│  └──────┬───────┘                                                           │
│         │                                                                   │
│         ▼                                                                   │
│  ┌──────────────────────────────────────────┐                               │
│  │     Step 0: Pretrain                      │                               │
│  │     (Chemistry vocabulary expansion)      │                               │
│  │     step0_pretrain_train_v3.py           │                               │
│  └──────┬───────────────────────────────────┘                               │
│         │                                                                   │
│         ▼                                                                   │
│  ┌──────────────────────────────────────────┐                               │
│  │     merge_model.py                        │                               │
│  │     (Convert to standard HF model)        │                               │
│  └──────┬───────────────────────────────────┘                               │
│         │                                                                   │
│         ▼                                                                   │
│  ┌──────────────────────────────────────────┐                               │
│  │     Step 1: SFT                           │                               │
│  │     (Modality translation)                │                               │
│  │     step1_sft_train.py                   │                               │
│  └──────┬───────────────────────────────────┘                               │
│         │                                                                   │
│         ▼                                                                   │
│  ┌──────────────────────────────────────────┐                               │
│  │     step1_eval.py                         │ ◄── Evaluate translation      │
│  └──────┬───────────────────────────────────┘                               │
│         │                                                                   │
│         ├───────────────────────┬───────────────────────┐                   │
│         ▼                       ▼                       │                   │
│  ┌──────────────┐       ┌──────────────┐               │                   │
│  │  Step 2:     │       │  Step 2:     │               │                   │
│  │  LoRA SFT    │  OR   │  GRPO        │               │                   │
│  │  (Recommended)│       │  Offline     │               │                   │
│  └──────┬───────┘       └──────┬───────┘               │                   │
│         │                       │                       │                   │
│         └───────────┬───────────┘                       │                   │
│                     │                                   │                   │
│                     ▼                                   │                   │
│  ┌──────────────────────────────────────────┐          │                   │
│  │     merge_lora.py                         │          │                   │
│  │     (Fix base policy for GRPO)            │          │                   │
│  └──────┬───────────────────────────────────┘          │                   │
│         │                                               │                   │
│         ▼                                               │                   │
│  ┌──────────────────────────────────────────┐          │                   │
│  │     Step 2: GRPO Online                   │          │                   │
│  │     (Reinforcement Learning)              │          │                   │
│  │     step2_grpo_train_online.py           │          │                   │
│  └──────┬───────────────────────────────────┘          │                   │
│         │                                               │                   │
│         ▼                                               │                   │
│  ┌──────────────────────────────────────────┐          │                   │
│  │     step2_eval.py                         │ ◄────────┘                   │
│  │     (Molecular editing evaluation)        │                              │
│  └──────────────────────────────────────────┘                               │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Data Format

### Stage 0 (Pretrain)

**SMILES data** (JSONL format):
```json
{"smiles": "CCO"}
{"smiles": "CC(=O)O"}
{"smiles": "c1ccccc1"}
```

**Chemistry text data** (for v3 joint training, JSONL format):
```json
{"text": "Aspirin, also known as acetylsalicylic acid, is a medication used to reduce pain, fever, or inflammation."}
{"text": "The molecule contains a benzene ring with a carboxylic acid group and an acetyl ester group."}
{"text": "Ethanol (C2H5OH) is a simple alcohol with a hydroxyl group attached to a carbon atom."}
```

### Stage 1 (SFT)

JSONL format with caption/generation pairs:
```json
{"caption": "Ethanol is an alcohol...", "generation": "<SMILES>CCO</SMILES>"}
{"caption": "<SMILES>CCO</SMILES>", "generation": "Ethanol is a simple alcohol..."}
```

### Stage 2 (GRPO)

JSONL format with source molecules and editing instructions:
```json
{"source": "<SMILES>CCO</SMILES>", "instruction": "Increase solubility", "target": "<SMILES>CCCO</SMILES>"}
```

---

## License

This project is licensed under the [MIT License](LICENSE).

---

---

<a name="中文"></a>
# 中文

## 概述

EditLLM 是一个基于大语言模型（LLM）的分子编辑框架。该项目实现了一个多阶段训练流程，将预训练的 LLM 转化为能够理解和生成化学结构（SMILES 表示法）的分子编辑模型。

**基础模型：** Llama-2-7B-hf

**训练流程：**
1. **Stage 0（预训练）**：化学词表扩展与预训练
2. **Stage 1（SFT）**：模态翻译监督微调
3. **Stage 2（LoRA + GRPO）**：形式预热（LoRA SFT）→ LoRA 合并 → 在线 GRPO 强化学习

---

## 项目结构

```
EditLLM/
├── checkpoint/                    # 模型检查点（训练时生成）
├── config/                        # DeepSpeed 配置文件
│   ├── deepspeed_step0.json       # 预训练 DeepSpeed 配置
│   ├── deepspeed_step1.json       # SFT DeepSpeed 配置
│   ├── deepspeed_step2.json       # GRPO DeepSpeed 配置
│   └── smiles_added_tokens.json   # SMILES 词表 tokens
├── data/                          # 训练/评估数据
├── dataset/                       # 数据集实现
│   ├── step0_pretrain_dataset.py      # 基础预训练数据集
│   ├── step0_pretrain_dataset_v3.py   # ★ 拼接式预训练数据集（推荐）
│   ├── step1_sft_dataset.py
│   ├── step2_grpo_dataset.py
│   └── step2_lora_dataset.py
├── model/                         # 【已弃用】当前流程未使用
├── tokenizer/                     # 分词器实现
│   ├── aggregated_tokenizer/      # ★ 基于 MolBART 的分词器（推荐）
│   ├── aggregated_tokenizer.py    # SmilesAwareTokenizer 类
│   ├── chunked_tokenizer/         # 带聚合 token 的分块分词器
│   └── chunked_tokenizer.py       # 可缩短序列长度的变体
├── utils/                         # 工具函数
│   ├── model_utils.py             # SplitEmbedding，模型辅助函数
│   └── smiles_utils.py            # SMILES 处理工具
├── vina_module/                   # 【已弃用】当前流程未使用
│
├── step0_pretrain_train.py        # Stage 0：仅 SMILES 预训练
├── step0_pretrain_train_v3.py     # ★ Stage 0：SMILES + 化学文本联合预训练（推荐）
├── step0_eval.py                  # 【未使用】Stage 0 评估（无实际意义）
├── step0_eval.sh                  # 【未使用】Stage 0 评估脚本
│
├── merge_model.py                 # 将 SplitEmbedding 合并为标准模型
│
├── step1_sft_train.py             # Stage 1：监督微调
├── step1_eval.py                  # Stage 1：评估
├── step1_eval_token.sh            # Stage 1：评估脚本示例
│
├── step2_lora_train.py            # Stage 2：LoRA 微调（推荐）
├── step2_grpo_train_offline.py    # Stage 2：离线 GRPO 训练
├── step2_grpo_train_online.py     # Stage 2：在线 GRPO（强化学习）
├── step2_eval.py                  # Stage 2：分子编辑评估
├── step2_eval.sh                  # Stage 2：评估脚本示例
│
├── merge_lora.py                  # 将 LoRA 权重合并到基础模型
│
├── requirements.txt               # Python 依赖
└── conda_env.md                   # Conda 环境配置
```

### 重要说明

**已弃用的模块：**

- `model/` - 当前流程未使用，保留作为历史参考
- `vina_module/` - 分子对接模块，当前流程未使用

**数据集拼接（Packing）：**

- `step0_pretrain_dataset_v3.py` 使用**序列拼接**策略，将多个样本拼接成一个序列，最大化利用 `max_len`，提升训练效率

**分词器选项：**

| 分词器                   | 描述                                   | 使用场景                   |
|--------------------------|----------------------------------------|----------------------------|
| `aggregated_tokenizer`   | 基于 MolBART 分词器，标准 SMILES 分词  | **推荐**用于大多数场景     |
| `chunked_tokenizer`      | 添加聚合 token 以缩短平均序列长度      | 适用于较长的 SMILES 序列   |

**Shell 脚本示例：**

- 所有 `.sh` 文件均为训练/评估命令的**参考示例**
- 默认配置：**单机 4 卡**（`deepspeed --num_gpus=4`）

---

## 环境配置

请参考 `conda_env.md` 获取实际的环境安装说明。

```bash
# 创建 conda 环境
conda create -n editllm python=3.10
conda activate editllm

# 安装依赖
pip install numpy==1.26.4
pip install pandas
pip install sentencepiece
pip install rdkit
pip install nltk python_Levenshtein rouge_score
pip install lmdb

# 安装 PyTorch（CUDA 12.1）
pip install torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cu121

# 安装训练依赖
pip install deepspeed==0.18.2 transformers==4.57.1 datasets==4.4.1 peft==0.17.1
```

---

## 训练流程

### Stage 0：化学预训练

**目的**：扩展词表以包含 SMILES tokens，并预训练模型以理解化学结构。

**训练脚本选项**：

| 脚本 | 描述 |
|------|------|
| `step0_pretrain_train.py` | 仅 SMILES 预训练 |
| `step0_pretrain_train_v3.py` | **推荐**：SMILES + 化学文本联合预训练 |

**训练命令**（使用推荐的 v3）：

```bash
deepspeed --num_gpus=4 step0_pretrain_train_v3.py \
    --tokenizer_dir tokenizer/aggregated_tokenizer \
    --model_path /path/to/Llama-2-7B-hf \
    --train_dir data/step0_pretrain/train \
    --test_dir data/step0_pretrain/test \
    --output_dir checkpoint/step0_pretrain \
    --log_dir logs/step0_pretrain \
    --batch_size 8 \
    --grad_accum 4 \
    --epochs 1 \
    --lr 2e-5 \
    --max_len 512 \
    --save_steps 1000 \
    --freeze_strategy partial \
    --train_last_n_layers 4 \
    --deepspeed_path config/deepspeed_step0.json
```

**关键参数**：

| 参数 | 描述 | 默认值 |
|------|------|--------|
| `--tokenizer_dir` | SMILES 感知分词器路径 | `tokenizer/aggregated_tokenizer` |
| `--model_path` | 基础 LLM 路径（Llama-2-7B-hf） | - |
| `--freeze_strategy` | `partial`（冻结除最后 N 层外）或 `none` | `partial` |
| `--train_last_n_layers` | 训练的层数 | `4` |
| `--smiles_token_ratio` | SMILES vs 文本 token 比例 | `0.6` |

> **注意**：`step0_eval.py` 无实际评估意义，可以忽略。

---

### 模型合并（Stage 0 之后）

**目的**：将 SplitEmbedding 模型转换为标准 HuggingFace 模型，使其可以通过 `AutoModel` 加载。

**脚本**：`merge_model.py`

```bash
python merge_model.py \
    --tokenizer_dir tokenizer/aggregated_tokenizer \
    --base_dir /path/to/Llama-2-7B-hf \
    --finetuned_dir checkpoint/step0_pretrain/checkpoint-XXXX \
    --output_dir checkpoint/step0_pretrain_merged
```

**关键参数**：
| 参数 | 描述 |
|------|------|
| `--base_dir` | 原始 Llama 模型路径 |
| `--finetuned_dir` | Stage 0 检查点路径 |
| `--output_dir` | 合并模型的输出路径 |

**输出**：标准 HuggingFace 模型，可通过以下方式加载：
```python
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("checkpoint/step0_pretrain_merged")
```

---

### Stage 1：监督微调（SFT）

**目的**：训练模态翻译模型，实现文本描述与分子结构之间的转换。

**训练脚本**：`step1_sft_train.py`

```bash
deepspeed --num_gpus=4 step1_sft_train.py \
    --tokenizer_dir tokenizer/aggregated_tokenizer \
    --model_path checkpoint/step0_pretrain_merged \
    --train_dir data/step1_sft/train \
    --valid_dir data/step1_sft/valid \
    --test_dir data/step1_sft/test \
    --output_dir checkpoint/step1_sft \
    --log_dir logs/step1_sft \
    --batch_size 8 \
    --grad_accum 4 \
    --epochs 3 \
    --lr 2e-5 \
    --emb_lr_factor 0.3 \
    --max_len 1024 \
    --save_steps 1000 \
    --deepspeed_path config/deepspeed_step1.json
```

**关键参数**：
| 参数 | 描述 | 默认值 |
|------|------|--------|
| `--model_path` | Stage 0 合并后的模型 | - |
| `--emb_lr_factor` | embedding 学习率缩放系数 | `0.3` |
| `--max_len` | 最大序列长度 | `1024` |

**评估**：
```bash
python step1_eval.py \
    --tokenizer_dir tokenizer/aggregated_tokenizer \
    --model_path checkpoint/step1_sft/final_model \
    --test_dir data/step1_sft/test \
    --output_dir checkpoint/step1_sft/eval_results \
    --batch_size 16
```

**评估指标**：
- **文本任务**：ROUGE-1/2/L、BLEU-2/4、METEOR
- **分子任务**：有效性、精确匹配、BLEU-4、Levenshtein 距离、MACCS/RDK/Morgan 指纹相似度、FCD

---

### Stage 2 概述：分子编辑训练

Stage 2 通过**三步流程**训练分子编辑能力：

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  Step 2.1       │     │  Step 2.2       │     │  Step 2.3       │
│  LoRA SFT       │────▶│  合并 LoRA      │────▶│  在线 GRPO      │
│  (形式预热)     │     │  (固定策略)     │     │  (强化学习)     │
└─────────────────┘     └─────────────────┘     └─────────────────┘
```

| 步骤 | 脚本 | 目的 |
|------|------|------|
| 2.1 | `step2_lora_train.py` | LoRA SFT 形式预热（**推荐**） |
| 2.1 (备选) | `step2_grpo_train_offline.py` | 备选：离线 GRPO 形式预热 |
| 2.2 | `merge_lora.py` | 合并 LoRA 权重以固定基础/参考策略 |
| 2.3 | `step2_grpo_train_online.py` | 在线 GRPO 强化学习 |

> **为什么采用这个流程？** LoRA SFT 预热（Step 2.1）帮助模型在强化学习前学习输出格式。合并后（Step 2.2），合并的模型作为**固定的参考策略**，用于在线 GRPO（Step 2.3）中计算 KL 散度。

---

### Stage 2.1：LoRA 微调（推荐）

**目的**：使用 LoRA 进行高效微调，用于 GRPO 训练前的形式预热。此步骤效果优于离线 GRPO。

**训练脚本**：`step2_lora_train.py`

```bash
deepspeed --num_gpus=4 step2_lora_train.py \
    --tokenizer_dir tokenizer/aggregated_tokenizer \
    --model_path checkpoint/step1_sft/final_model \
    --train_dir data/step2_grpo/train \
    --output_dir checkpoint/step2_lora \
    --log_dir logs/step2_lora \
    --batch_size 8 \
    --grad_accum 4 \
    --epochs 3 \
    --lr 1e-4 \
    --max_len 1024 \
    --save_steps 1000 \
    --deepspeed_path config/deepspeed_step2.json
```

**LoRA 配置**（脚本中硬编码）：
```python
LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)
```

---

### Stage 2.1（备选）：离线 GRPO

**目的**：使用预计算奖励的组相对策略优化，用于形式预热。

**训练脚本**：`step2_grpo_train_offline.py`

```bash
deepspeed --num_gpus=4 step2_grpo_train_offline.py \
    --tokenizer_dir tokenizer/aggregated_tokenizer \
    --model_path checkpoint/step1_sft/final_model \
    --train_dir data/step2_grpo/train \
    --output_dir checkpoint/step2_grpo_offline \
    --log_dir logs/step2_grpo_offline \
    --batch_size 4 \
    --grad_accum 8 \
    --epochs 2 \
    --lr 5e-6 \
    --kl_beta 1e-3 \
    --sft_coef 0.0 \
    --deepspeed_path config/deepspeed_step2.json
```

**关键参数**：
| 参数 | 描述 | 默认值 |
|------|------|--------|
| `--kl_beta` | KL 散度惩罚系数 | `1e-3` |
| `--sft_coef` | SFT 损失系数 | `0.0` |
| `--adv_norm` | 是否归一化优势 | `False` |

---

### Stage 2.2：LoRA 合并

**目的**：将 LoRA 权重合并到基础模型中，为在线 GRPO 创建固定的参考策略。

**脚本**：`merge_lora.py`

```bash
python merge_lora.py \
    --tokenizer_dir tokenizer/aggregated_tokenizer \
    --base_dir checkpoint/step1_sft/final_model \
    --lora_dir checkpoint/step2_lora/final_model \
    --output_dir checkpoint/step2_lora_merged
```

**关键参数**：
| 参数 | 描述 |
|------|------|
| `--base_dir` | Stage 1 SFT 模型路径 |
| `--lora_dir` | LoRA 检查点路径 |
| `--output_dir` | 合并模型的输出路径 |

---

### Stage 2.3：在线 GRPO（强化学习）

**目的**：使用实时奖励计算的在线强化学习进行分子编辑训练。

**训练脚本**：`step2_grpo_train_online.py`

```bash
deepspeed --num_gpus=4 step2_grpo_train_online.py \
    --tokenizer_dir tokenizer/aggregated_tokenizer \
    --model_path checkpoint/step2_lora_merged \
    --lora_path "" \
    --train_dir data/step2_grpo/train \
    --output_dir checkpoint/step2_grpo_online \
    --log_dir logs/step2_grpo_online \
    --batch_size 4 \
    --grad_accum 8 \
    --epochs 5 \
    --lr 1e-6 \
    --kl_beta 1e-3 \
    --clip_eps 0.2 \
    --ppo_epochs 1 \
    --num_samples 4 \
    --max_new_tokens 256 \
    --temperature 0.7 \
    --save_steps 500 \
    --deepspeed_path config/deepspeed_step2.json
```

**关键参数**：
| 参数 | 描述 | 默认值 |
|------|------|--------|
| `--model_path` | 合并后的模型（LoRA + base） | - |
| `--lora_path` | 额外的 LoRA 路径（可选） | `""` |
| `--clip_eps` | PPO 裁剪 epsilon | `0.2` |
| `--kl_beta` | KL 惩罚系数 | `1e-3` |
| `--ppo_epochs` | 每个 batch 的 PPO 更新轮数 | `1` |
| `--num_samples` | 每个 prompt 的 rollout 采样数 | `4` |
| `--temperature` | 采样温度 | `0.7` |
| `--reward_w_scf` | 骨架匹配奖励权重 | - |
| `--recovery_kl_beta` | 恢复更新的 KL 系数 | - |
| `--recovery_sft_coef` | 恢复更新的 SFT 系数 | - |

**评估**：
```bash
python step2_eval.py \
    --tokenizer_dir tokenizer/aggregated_tokenizer \
    --model_path checkpoint/step2_lora_merged \
    --lora_path checkpoint/step2_grpo_online/step_XXXX/adapter \
    --test_dir data/step2_grpo/test \
    --output_dir checkpoint/step2_grpo_online/eval_results \
    --batch_size 8 \
    --num_beams 10 \
    --num_return_sequences 5
```

---

## 完整训练流程

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              训练流程                                        │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐                                                           │
│  │   Llama-2    │                                                           │
│  │   （基础）    │                                                           │
│  └──────┬───────┘                                                           │
│         │                                                                   │
│         ▼                                                                   │
│  ┌──────────────────────────────────────────┐                               │
│  │     Step 0: 预训练                         │                               │
│  │     （化学词表扩展）                        │                               │
│  │     step0_pretrain_train_v3.py           │                               │
│  └──────┬───────────────────────────────────┘                               │
│         │                                                                   │
│         ▼                                                                   │
│  ┌──────────────────────────────────────────┐                               │
│  │     merge_model.py                        │                               │
│  │     （转换为标准 HF 模型）                  │                               │
│  └──────┬───────────────────────────────────┘                               │
│         │                                                                   │
│         ▼                                                                   │
│  ┌──────────────────────────────────────────┐                               │
│  │     Step 1: SFT                           │                               │
│  │     （模态翻译）                           │                               │
│  │     step1_sft_train.py                   │                               │
│  └──────┬───────────────────────────────────┘                               │
│         │                                                                   │
│         ▼                                                                   │
│  ┌──────────────────────────────────────────┐                               │
│  │     step1_eval.py                         │ ◄── 评估翻译效果               │
│  └──────┬───────────────────────────────────┘                               │
│         │                                                                   │
│         ├───────────────────────┬───────────────────────┐                   │
│         ▼                       ▼                       │                   │
│  ┌──────────────┐       ┌──────────────┐               │                   │
│  │  Step 2:     │       │  Step 2:     │               │                   │
│  │  LoRA SFT    │  或   │  GRPO        │               │                   │
│  │  （推荐）    │       │  离线        │               │                   │
│  └──────┬───────┘       └──────┬───────┘               │                   │
│         │                       │                       │                   │
│         └───────────┬───────────┘                       │                   │
│                     │                                   │                   │
│                     ▼                                   │                   │
│  ┌──────────────────────────────────────────┐          │                   │
│  │     merge_lora.py                         │          │                   │
│  │     （固定 GRPO 的基础策略）               │          │                   │
│  └──────┬───────────────────────────────────┘          │                   │
│         │                                               │                   │
│         ▼                                               │                   │
│  ┌──────────────────────────────────────────┐          │                   │
│  │     Step 2: GRPO 在线                     │          │                   │
│  │     （强化学习）                          │          │                   │
│  │     step2_grpo_train_online.py           │          │                   │
│  └──────┬───────────────────────────────────┘          │                   │
│         │                                               │                   │
│         ▼                                               │                   │
│  ┌──────────────────────────────────────────┐          │                   │
│  │     step2_eval.py                         │ ◄────────┘                   │
│  │     （分子编辑评估）                       │                              │
│  └──────────────────────────────────────────┘                               │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 许可证

本项目采用 [MIT 许可证](LICENSE)。
