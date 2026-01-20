# model.py
# -*- coding: utf-8 -*-
"""
ChemUniModel: wrap a HF Causal LM to support:
    1) Full-parameter SFT while masking gradients on embedding rows so that
        ONLY chemistry-namespace tokens (e.g., <smi:...>) and boundary tokens
        (<SMILES>, </SMILES>) update in the embedding matrices.
    2) Configurable namespace/prefix/suffix/boundaries via constructor args.
    3) Trainer compatibility: exposes .config and gradient_checkpointing_*,
        and forwards unknown attrs to the underlying HF model.

Usage notes
-----------
- Keep `device_map=None` when training with DeepSpeed/FSDP so the launcher
  controls device placement.
- We set `self.model.config.use_cache=False` for gradient checkpointing.
- After tokenizer merge/resize, call this wrapper so `resize_token_embeddings`
  is applied and masks are built against the final vocab.
"""

from typing import Optional, Tuple, List
import logging
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, PreTrainedTokenizerBase

from utils import DEFAULT_PREFIX, DEFAULT_SUFFIX, DEFAULT_SMILES_START, DEFAULT_SMILES_END
logger = logging.getLogger(__name__)

DEFAULT_CHEM_PREFIX = DEFAULT_PREFIX
DEFAULT_CHEM_SUFFIX = DEFAULT_SUFFIX
DEFAULT_BOUNDARIES = (DEFAULT_SMILES_START, DEFAULT_SMILES_END)  # span markers


class ChemUniModel(nn.Module):
    def __init__(
        self,
        base_model_name_or_path: str,
        tokenizer: PreTrainedTokenizerBase,
        *,
        chem_prefix: str = DEFAULT_CHEM_PREFIX,
        chem_suffix: str = DEFAULT_CHEM_SUFFIX,
        smiles_start: str = DEFAULT_SMILES_START,
        smiles_end: str = DEFAULT_SMILES_END,
        boundary_tokens: Tuple[str, str] = DEFAULT_BOUNDARIES,
        torch_dtype: Optional[torch.dtype] = None,
        device_map: Optional[str] = None,  # keep None with DeepSpeed/FSDP
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.chem_prefix = chem_prefix
        self.chem_suffix = chem_suffix
        self.smiles_start = smiles_start
        self.smiles_end = smiles_end
        self.boundary_tokens = boundary_tokens

        # Load base model to _core (avoid name 'model' to prevent lookup traps)
        self._core = AutoModelForCausalLM.from_pretrained(
            base_model_name_or_path,
            torch_dtype=torch_dtype or torch.float16,
            low_cpu_mem_usage=True,
            device_map=device_map,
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
            "chem_ids",
            torch.tensor(sorted(set(chem_ids)), dtype=torch.long),
            persistent=False,
        )
        self._install_embedding_row_mask()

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

        # Create boolean masks on correct device
        self._mask_in  = make_mask(in_emb)
        self._mask_out = make_mask(out_emb)

        # Ensure grads are enabled on embeddings
        in_emb.weight.requires_grad  = True
        out_emb.weight.requires_grad = True

        # Hook: zero-out gradients for non-chem rows
        in_emb.weight.register_hook(lambda g: g * self._mask_in.float())
        out_emb.weight.register_hook(lambda g: g * self._mask_out.float())

    # ------------------------
    # Optional optimizer helper (when NOT using DeepSpeed/FSDP)
    # ------------------------
    def build_optimizer(
        self,
        lr_backbone: float = 1e-5,
        lr_embeddings: float = 2e-4,
        weight_decay: float = 0.01,
    ) -> torch.optim.Optimizer:
        """
        If you are using DeepSpeed with HF Trainer, prefer subclassing
        Trainer.create_optimizer (see train.py) so DS can wrap it.
        """
        in_emb = self._core.get_input_embeddings()
        out_emb = self._core.get_output_embeddings() or in_emb

        emb_params = [in_emb.weight]
        if out_emb is not in_emb:
            emb_params.append(out_emb.weight)

        emb_param_ids = {id(p) for p in emb_params}
        backbone_params = [p for p in self._core.parameters() if id(p) not in emb_param_ids]

        return torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": lr_backbone, "weight_decay": weight_decay},
                {"params": emb_params,     "lr": lr_embeddings, "weight_decay": 0.0},
            ]
        )

    # ------------------------
    # HF Trainer compatibility
    # ------------------------
    @property
    def config(self):
        # Expose underlying config so Trainer can read/write it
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