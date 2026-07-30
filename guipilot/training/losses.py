from __future__ import annotations

import torch
from torch.nn import functional as F


DEFAULT_IGNORE_INDEX = -100


def qwen_causal_lm_loss(
        logits: torch.Tensor,
        labels: torch.Tensor,
        *,
        vocab_size: int | None = None,
        ignore_index: int = DEFAULT_IGNORE_INDEX,
) -> torch.Tensor:
    """Compute Qwen-style causal LM loss without depending on model.loss_function."""

    # logits 必须是 [B, T_keep, vocab]；T_keep 可以是完整序列，也可以是尾部 logits_to_keep。
    if logits.ndim != 3:
        raise ValueError("logits must have shape [batch, seq, vocab]")
    # labels 必须是完整 token 序列 [B, T]，方便尾部 logits 对齐原始上下文位置。
    if labels.ndim != 2:
        raise ValueError("labels must have shape [batch, seq]")
    # batch 维必须一致，sequence 维允许 logits 只保留尾部一段。
    if logits.shape[0] != labels.shape[0]:
        raise ValueError("logits and labels must share batch dimension")
    # T_keep 不能超过 labels 的完整上下文长度。
    if logits.shape[1] > labels.shape[1]:
        raise ValueError("logits sequence length cannot exceed labels sequence length")

    # vocab_size 默认取 logits 最后一维；外部显式传入时用于发现 lm_head/config 不一致。
    resolved_vocab_size = int(logits.shape[-1] if vocab_size is None else vocab_size)
    # logits 最后一维必须等于词表大小。
    if logits.shape[-1] != resolved_vocab_size:
        raise ValueError("logits vocab dimension does not match vocab_size")

    # HF/Qwen 的 ForCausalLMLoss 语义是 labels 右侧 pad 一个 ignore，然后左移一位作为预测目标。
    shifted_labels = F.pad(labels.to(device=logits.device), (0, 1), value=ignore_index)[..., 1:]
    # 当 logits 只保留尾部时，shifted_labels 也只取对应尾部，避免 target token 错位。
    shifted_labels = shifted_labels[..., -logits.shape[1]:].contiguous()
    # 没有监督 token 时直接报错，避免训练 step 静默产生无意义 loss。
    if not torch.any(shifted_labels != ignore_index):
        raise ValueError("labels contain no supervised token after causal shift")

    # cross_entropy 需要二维 logits 和一维 label；float() 与 HF causal loss 保持一致。
    return F.cross_entropy(
        logits.float().reshape(-1, resolved_vocab_size),
        shifted_labels.reshape(-1),
        ignore_index=ignore_index,
    )
