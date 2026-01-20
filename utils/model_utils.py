
import torch
import torch.nn as nn
import torch.optim as optim

class SplitEmbedding(nn.Module):
    """
    双表分拆输入嵌入：
        - old_emb: 冻结（从原模型权重拷贝）
        - new_emb: 可训练（从扩表后的那段初值拷贝）
    """
    def __init__(self, old_weight: torch.Tensor, new_init: torch.Tensor):
        super().__init__()
        num_old, dim = old_weight.shape
        num_new, dim2 = new_init.shape
        assert dim == dim2, "embedding dim mismatch"
        self.num_old = num_old
        self.old_emb = nn.Embedding.from_pretrained(old_weight, freeze=True)  # 冻结旧表
        self.new_emb = nn.Embedding(num_new, dim)                             # 训练新表
        with torch.no_grad():
            self.new_emb.weight.copy_(new_init)

    @property
    def embedding_dim(self):
        return self.old_emb.embedding_dim

    @property
    def num_embeddings(self):
        return self.num_old + self.new_emb.num_embeddings

    def forward(self, input_ids: torch.LongTensor):
        old_mask = (input_ids < self.num_old)
        new_mask = ~old_mask

        out = torch.zeros(*input_ids.shape, self.embedding_dim, device=input_ids.device, dtype=self.old_emb.weight.dtype)
        if old_mask.any():
            out[old_mask] = self.old_emb(input_ids[old_mask])
        if new_mask.any():
            out[new_mask] = self.new_emb(input_ids[new_mask] - self.num_old)
        return out


class SplitLMHead(nn.Module):
    """
    双表分拆输出头：
        logits = [H @ old_W^T,  H @ new_W^T] 拼接得到 [V_old + V_new]
        old_W = split_emb.old_emb.weight (frozen)
        new_W = split_emb.new_emb.weight(share weight with new table)
    """
    def __init__(self, split_emb: SplitEmbedding, bias: bool = False):
        super().__init__()
        self.split_emb = split_emb
        self.in_features = split_emb.embedding_dim
        self.out_features = split_emb.num_embeddings
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, hidden_states: torch.Tensor):
        # hidden_states: [B, T, C]
        B, T, C = hidden_states.shape
        H = hidden_states.reshape(B * T, C)

        old_W = self.split_emb.old_emb.weight   # [V_old, C]
        new_W = self.split_emb.new_emb.weight   # [V_new, C]

        logits_old = H @ old_W.t()
        logits_new = H @ new_W.t()
        logits = torch.cat([logits_old, logits_new], dim=-1)  # [B*T, V_old+V_new]

        if self.bias is not None:
            logits = logits + self.bias
        return logits.view(B, T, -1)


@torch.no_grad()
def install_split_embeddings(model, tokenizer_len: int, original_vocab_size: int):
    """
    将 model 的输入 embedding 替换为 SplitEmbedding，
    将 lm_head 替换为 SplitLMHead（双表拼接输出）。
    要求：tokenizer_len >= original_vocab_size（扩表后更大）
    步骤：
        1) 取原输入embedding权重 full_W（扩表前大小）
        2) 调用 resize_token_embeddings(tokenizer_len)，让模型权重矩阵扩到新大小
        3) 再从扩表后的权重切 old/new 两段，构造 SplitEmbedding，替换回去
        4) 用 SplitLMHead 替换 lm_head，并覆盖 get_output_embeddings
    """
    assert tokenizer_len >= original_vocab_size, "tokenizer 长度不应小于原词表大小"

    # 先拿到旧的 embedding 权重（扩表前）
    in_emb = model.get_input_embeddings()
    old_W = in_emb.weight.data.clone()  # [V_old, C]
    V_old, C = old_W.shape

    # 扩表到 tokenizer 大小（此步会给新行一个初始化）
    model.resize_token_embeddings(tokenizer_len)

    # 再拿到扩表后的权重，切出新表初值
    in_emb = model.get_input_embeddings()
    full_W = in_emb.weight.data.clone()  # [V_new, C]
    V_new = full_W.size(0)
    assert V_new == tokenizer_len
    new_W_init = full_W[V_old:, :]  # 仅新增部分作为新表初值

    # 替换输入 embedding
    split_emb = SplitEmbedding(old_W, new_W_init)
    split_emb = split_emb.to(in_emb.weight.device, dtype=in_emb.weight.dtype)
    model.set_input_embeddings(split_emb)

    # 替换输出头（不再强制 tie，而是显式用 old/new 权重投影）
    split_head = SplitLMHead(split_emb, bias=False)
    split_head = split_head.to(next(model.parameters()).device, dtype=next(model.parameters()).dtype)
    model.lm_head = split_head

    # 覆盖 get_output_embeddings（部分 HF 逻辑会调用它）
    def _get_output_embeddings():
        return model.lm_head
    model.get_output_embeddings = _get_output_embeddings

    # 校正 config.vocab_size
    if hasattr(model, "config"):
        model.config.vocab_size = split_emb.num_embeddings

    return model


def build_optimizer_for_split(model, lr=2e-5, weight_decay=0.01):
    """
    - 旧表已冻结（old_emb.freeze=True），不会进可训练参数集合
    - 新表可训练，但建议 weight_decay=0.0
    - 其余层正常 weight_decay
    """
    split_emb = model.get_input_embeddings()
    assert isinstance(split_emb, SplitEmbedding)

    new_table_param = split_emb.new_emb.weight
    base_params = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p is new_table_param:
            continue
        base_params.append(p)

    optimizer = optim.AdamW([
        {"params": base_params,          "lr": lr, "weight_decay": weight_decay},
        {"params": [new_table_param],    "lr": lr, "weight_decay": 0.0},  # 新增表禁用衰减
    ])
    return optimizer