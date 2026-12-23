"""Exact full-native-vocabulary loss with bounded logits and frozen word weights."""
from __future__ import annotations

import math
import os

import torch

from guipilot.training.partitioned_head_loss import _PartitionedCrossEntropy


class _FrozenTop1Loss(torch.autograd.Function):
    """CE plus -log(1-p_top) only for a wrong global argmax, without dense logits."""

    @staticmethod
    def forward(ctx, weight, hidden, labels, chunk, row_weights, mass):
        dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
        h = hidden.to(dtype)
        top = h.new_full(labels.shape, -torch.inf)
        top_id = torch.zeros_like(labels)
        rest = torch.full_like(top, -torch.inf)
        target = torch.zeros_like(top)
        for start in range(0, weight.shape[0], chunk):
            w = weight[start:start + chunk].to(dtype)
            logits = h @ w.T
            local_top, local_id = logits.max(dim=1)
            local_y = labels - start
            at_y = logits.gather(1, local_y.clamp(0, len(w)-1)[:, None]).squeeze(1)
            target = torch.where((local_y >= 0) & (local_y < len(w)), at_y, target)
            # 每块移除一个最高分，合并时把两个最高分中的落选者放回其余候选。
            # 严格 > 保证分数相同时采用全词表 argmax 的最小 ID。
            logits.scatter_(1, local_id[:, None], -torch.inf)
            wins = local_top > top
            rest = torch.logaddexp(rest, torch.logsumexp(logits, dim=1))
            rest = torch.logaddexp(rest, torch.minimum(top, local_top))
            top_id = torch.where(wins, local_id + start, top_id)
            top = torch.maximum(top, local_top)

        # rest = logsumexp(除 Top-1 外的候选)。不从 1 减去舍入到 1 的概率。
        wrong = top_id != labels
        delta = top - rest
        ce = (top - target) + torch.logaddexp(torch.zeros_like(top), -delta)
        penalty = torch.where(wrong, torch.logaddexp(torch.zeros_like(top), delta), 0.)
        weights = torch.ones_like(top) if row_weights is None else row_weights.to(dtype)
        loss = ((ce + penalty) * weights).sum() / mass
        raw = ce.mean().detach()
        ctx.mark_non_differentiable(raw)
        ctx.save_for_backward(weight, hidden, labels, top_id, rest, delta, weights)
        ctx.chunk, ctx.mass = chunk, mass
        return loss, raw

    @staticmethod
    def backward(ctx, upstream, _raw_gradient):
        weight, hidden, labels, top_id, rest, delta, weights = ctx.saved_tensors
        h = hidden.to(rest.dtype)
        grad_hidden = torch.zeros_like(h)
        scale = weights * upstream.to(rest.dtype) / ctx.mass
        wrong = top_id != labels
        p = torch.sigmoid(delta)
        q = torch.sigmoid(-delta)
        # 错误时：最高分梯度为 2p，其余为 (1-2p) * 条件概率 - 真实标签。
        # 正确时：只保留普通 CE。对排除最高分的分布归一化，避免除以 1-p。
        other_scale = torch.where(wrong, q - p, q) * scale
        top_grad = torch.where(wrong, 2 * p, -q) * scale
        safe_rest = torch.where(torch.isneginf(rest), 0., rest)
        for start in range(0, weight.shape[0], ctx.chunk):
            w = weight[start:start + ctx.chunk].to(rest.dtype)
            logits = h @ w.T
            cols = torch.arange(start, start + len(w), device=h.device)
            winner = top_id[:, None] == cols
            logits.masked_fill_(winner, -torch.inf)
            logits.sub_(safe_rest[:, None]).exp_().mul_(other_scale[:, None])
            logits.sub_((labels[:, None] == cols) * scale[:, None])
            grad_logits = torch.where(winner, top_grad[:, None], logits)
            grad_hidden.add_(grad_logits @ w)
        return None, grad_hidden.to(hidden.dtype), None, None, None, None


def chunked_frozen_linear_cross_entropy(weight, hidden, labels, *, token_weights=None,
        chunk_size=None, return_unweighted_loss=False, penalize_wrong_top1=False):
    if weight.requires_grad or weight.ndim!=2 or hidden.ndim!=2 or hidden.shape[1]!=weight.shape[1]:
        raise ValueError('Native output requires a frozen [V,H] matrix and matching [N,H] inputs')
    if labels.ndim!=1 or labels.shape[0]!=hidden.shape[0] or labels.numel()==0 or labels.dtype!=torch.long:
        raise ValueError('Native output requires one nonempty long target per hidden row')
    if len({weight.device,hidden.device,labels.device})!=1:
        raise ValueError('Native output weight, hidden and targets must share a device')
    if int(labels.amin())<0 or int(labels.amax())>=weight.shape[0]:
        raise ValueError('Native output target lies outside the original vocabulary')
    chunk=int(chunk_size if chunk_size is not None else os.environ.get('GUIPILOT_HEAD_VOCAB_CHUNK','4096'))
    if chunk<=0:
        raise ValueError('Native output vocabulary chunk must be positive')
    mass=float(labels.numel())
    weights=None
    if token_weights is not None:
        if token_weights.shape!=labels.shape or not token_weights.is_floating_point() or token_weights.requires_grad:
            raise ValueError('Native loss weights must be fixed positive scalars per target')
        weights=token_weights.to(device=hidden.device)
        if not bool(torch.isfinite(weights).all()) or bool((weights<=0).any()):
            raise ValueError('Native loss weights must be finite and positive')
        mass=float(weights.sum(dtype=torch.float64))
        if not math.isfinite(mass) or mass<=0:
            raise ValueError('Native loss weight mass must be finite and positive')
    if penalize_wrong_top1:
        loss, raw = _FrozenTop1Loss.apply(weight, hidden, labels, chunk, weights, mass)
        return (loss, raw) if return_unweighted_loss else loss
    # Boundary V makes the second partition empty: ALL original candidates
    # participate, the custom backward produces only dHidden, never dWeight.
    empty_rows=weight.new_empty((0,weight.shape[1]))
    loss,raw=_PartitionedCrossEntropy.apply(weight,empty_rows,hidden,labels,int(weight.shape[0]),chunk,weights,mass)
    return (loss,raw) if return_unweighted_loss else loss
