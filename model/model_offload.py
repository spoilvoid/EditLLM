# model.py
# -*- coding: utf-8 -*-
"""
ChemUniModel
------------
- Wrap a HF Causal LM.
- Full-parameter SFT by default; for low-memory smoke tests you can freeze
  the backbone and only train embeddings/LM head.
- Embedding-row gradient masking: only chemistry namespace tokens
  (e.g., <smi:O>) and boundary tokens (<SMILES>, </SMILES>) receive
  gradients in the embedding matrices.
- Configurable namespace/prefix/suffix/boundaries via args.
- Trainer compatibility: exposes .config and gradient_checkpointing_*.
"""

from typing import Optional, Tuple, List, Dict, Any
import logging
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

DEFAULT_CHEM_PREFIX = "<smi:"         # e.g., "<smi:O>"
DEFAULT_CHEM_SUFFIX = ">"             # trailing '>'
DEFAULT_BOUNDARIES  = ("<SMILES>", "</SMILES>")  # span markers


class ChemUniModel(nn.Module):
    def __init__(
        self,
        base_model_name_or_path: str,
        tokenizer: PreTrainedTokenizerBase,
        *,
        chem_prefix: str = DEFAULT_CHEM_PREFIX,
        chem_suffix: str = DEFAULT_CHEM_SUFFIX,
        boundary_tokens: Tuple[str, str] = DEFAULT_BOUNDARIES,
        torch_dtype: Optional[torch.dtype] = None,
        device_map: Optional[str] = None,     # keep None with DeepSpeed/FSDP
        freeze_backbone: bool = False,        # freeze backbone to save memory
        load_in_8bit: bool = False,           # optional (requires bitsandbytes)
        load_in_4bit: bool = False            # optional (requires bitsandbytes)
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.chem_prefix = chem_prefix
        self.chem_suffix = chem_suffix
        self.boundary_tokens = boundary_tokens

        # Prepare kwargs for from_pretrained
        load_kwargs: Dict[str, Any] = dict(
            torch_dtype=torch_dtype or torch.float16,
            low_cpu_mem_usage=True,
            device_map=device_map,
        )
        if load_in_8bit:
            load_kwargs["load_in_8bit"] = True
        if load_in_4bit:
            load_kwargs["load_in_4bit"] = True

        # Underlying HF model
        self._core = AutoModelForCausalLM.from_pretrained(
            base_model_name_or_path, **load_kwargs
        )
        # Gradient checkpointing compatibility
        self._core.config.use_cache = False

        # Resize embeddings to tokenizer size (after you merged vocab)
        self._core.resize_token_embeddings(len(tokenizer))

        # Collect chemistry/boundary token ids and install grad masks
        chem_ids = self._collect_chem_token_ids()
        if len(chem_ids) == 0:
            logger.warning(
                "[ChemUniModel] No chemistry/boundary tokens detected in tokenizer vocab. "
                "Embedding rows will not receive gradients with current mask."
            )
        self.register_buffer(
            "chem_ids", torch.tensor(sorted(set(chem_ids)), dtype=torch.long),
            persistent=False
        )
        self._install_embedding_row_mask()

        if freeze_backbone:
            self._freeze_backbone()

    # ------------------------
    # Vocab scanning & masks
    # ------------------------
    def _collect_chem_token_ids(self) -> List[int]:
        ids: List[int] = []
        vocab = self.tokenizer.get_vocab()
        bset = set(self.boundary_tokens)
        for tok, idx in vocab.items():
            if (tok.startswith(self.chem_prefix) and tok.endswith(self.chem_suffix)) or tok in bset:
                ids.append(idx)
        return ids

    def _install_embedding_row_mask(self) -> None:
        in_emb = self._core.get_input_embeddings()
        out_emb = self._core.get_output_embeddings() or in_emb  # tied ok

        def make_mask(emb: nn.Embedding) -> torch.Tensor:
            mask = torch.zeros_like(emb.weight, dtype=torch.bool, device=emb.weight.device)
            if self.chem_ids.numel() > 0:
                idx = self.chem_ids.to(emb.weight.device)
                mask.index_fill_(0, idx, True)
            return mask

        # Boolean masks on correct device
        self._mask_in  = make_mask(in_emb)
        self._mask_out = make_mask(out_emb)

        # Ensure grads are enabled on embeddings
        in_emb.weight.requires_grad  = True
        out_emb.weight.requires_grad = True

        # Hook: zero-out gradients for non-chem rows
        in_emb.weight.register_hook(lambda g: g * self._mask_in.float())
        out_emb.weight.register_hook(lambda g: g * self._mask_out.float())

    # ------------------------
    # Optional: freeze backbone (only train embeddings & lm_head)
    # ------------------------
    def _freeze_backbone(self) -> None:
        """Freeze everything except input embeddings and lm_head."""
        keep_names = ("embed_tokens", "lm_head")
        for n, p in self._core.named_parameters():
            p.requires_grad = any(k in n for k in keep_names)
        # Ensure embeddings are trainable so row-mask can act
        self._core.get_input_embeddings().weight.requires_grad = True
        out = self._core.get_output_embeddings() or self._core.get_input_embeddings()
        out.weight.requires_grad = True

    # ------------------------
    # Optional optimizer helper (for NON-DeepSpeed runs)
    # ------------------------
    def build_optimizer(
        self,
        lr_backbone: float = 1e-5,
        lr_embeddings: float = 2e-4,
        weight_decay: float = 0.01,
    ) -> torch.optim.Optimizer:
        in_emb = self._core.get_input_embeddings()
        out_emb = self._core.get_output_embeddings() or in_emb

        emb_params = [in_emb.weight]
        if out_emb is not in_emb:
            emb_params.append(out_emb.weight)

        emb_param_ids = {id(p) for p in emb_params}
        backbone_params = [p for p in self._core.parameters() if p.requires_grad and id(p) not in emb_param_ids]

        groups = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": lr_backbone, "weight_decay": weight_decay})
        if emb_params:
            groups.append({"params": emb_params, "lr": lr_embeddings, "weight_decay": 0.0})

        return torch.optim.AdamW(groups)

    # ------------------------
    # HF Trainer compatibility
    # ------------------------
    @property
    def config(self):
        return self._core.config

    def gradient_checkpointing_enable(self, *args, **kwargs):
        if hasattr(self._core, "gradient_checkpointing_enable"):
            return self._core.gradient_checkpointing_enable(*args, **kwargs)

    def gradient_checkpointing_disable(self):
        if hasattr(self._core, "gradient_checkpointing_disable"):
            return self._core.gradient_checkpointing_disable()

    # ------------------------
    # Forward / Generate
    # ------------------------
    def forward(self, **batch):
        # Expect HF-style batch: input_ids, attention_mask, labels (optional)
        return self._core(**batch)

    def generate(self, *args, **kwargs):
        return self._core.generate(*args, **kwargs)
