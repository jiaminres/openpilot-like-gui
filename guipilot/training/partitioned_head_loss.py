"""Exact bounded-logits CE for frozen old vocabulary + trainable new rows.

No full vocabulary-by-hidden weight concatenation or frozen-weight gradient is
created. Backward recomputes each vocabulary chunk from the saved row LSE.
"""
from __future__ import annotations

import math
import os

import torch


def _chunks(boundary: int, vocab: int, chunk: int):
    for lower, upper in ((0, boundary), (boundary, vocab)):
        for start in range(lower, upper, chunk):
            yield start, min(start + chunk, upper)


def _weight_rows(weight, new_rows, boundary, start, end, dtype):
    rows = weight[start:end] if start < boundary else new_rows[start-boundary:end-boundary]
    return rows.to(dtype=dtype)


def _tiles(weight, new_rows, boundary, chunk, dtype, workspace):
    if workspace is not None:
        yield from workspace.head_tiles(weight, chunk, dtype)
        return
    for start, end in _chunks(boundary, weight.shape[0], chunk):
        yield start, end, _weight_rows(weight, new_rows, boundary, start, end, dtype)


class _PartitionedCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, new_rows, hidden, labels, boundary, chunk, row_weights, mass,
                negative_rows=None, negative_token=None, workspace=None):
        ctx.workspace = workspace
        dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
        h = hidden.to(dtype=dtype)
        row_max = torch.full((h.shape[0],), -torch.inf, device=h.device, dtype=dtype)
        row_sum = torch.zeros_like(row_max)
        targets = torch.empty_like(row_max)
        # BCE(y=0) = logsumexp(all) - logsumexp(all except <think>).
        # Only direct combat starts need this second partition. Computing
        # -log(1-softmax) directly would overflow for confident mistakes.
        if negative_rows is not None:
            rest = h.new_full((negative_rows.numel(),), -torch.inf)
            opening = h.new_empty(rest.shape)
        for start, end, tile in _tiles(weight, new_rows, boundary, chunk, dtype, workspace):
            logits = h @ tile.T
            next_max = torch.maximum(row_max, logits.amax(dim=-1))
            row_sum = (row_sum * torch.exp(row_max-next_max)
                       + torch.exp(logits-next_max[:, None]).sum(dim=-1))
            row_max = next_max
            selected = ((labels >= start) & (labels < end)).nonzero(as_tuple=False).flatten()
            targets[selected] = logits[selected, labels.index_select(0, selected)-start]
            if negative_rows is not None:
                sub = logits.index_select(0, negative_rows)
                if start <= negative_token < end:
                    opening.copy_(sub[:, negative_token-start])
                    sub[:, negative_token-start] = -torch.inf
                rest = torch.logaddexp(rest, torch.logsumexp(sub, dim=-1))
        lse = row_max + torch.log(row_sum)
        losses = lse-targets
        weights = (torch.ones_like(losses) if row_weights is None else row_weights.to(dtype=dtype))
        objective = (weights*losses).sum()
        if negative_rows is not None:
            objective = objective + torch.nn.functional.softplus(opening-rest).sum()
            ctx.save_for_backward(weight, new_rows, hidden, labels, lse, weights, negative_rows,
                                  rest, torch.sigmoid(opening-rest))
        else:
            ctx.save_for_backward(weight, new_rows, hidden, labels, lse, weights)
        loss = objective/mass
        diagnostic = losses.mean().detach()
        ctx.mark_non_differentiable(diagnostic)
        ctx.negative_token = negative_token
        ctx.boundary, ctx.chunk, ctx.mass, ctx.dtype = boundary, chunk, mass, dtype
        return loss, diagnostic

    @staticmethod
    def backward(ctx, upstream, _diagnostic_upstream):
        weight, new_rows, hidden, labels, lse, weights, *negative = ctx.saved_tensors
        h = hidden.to(dtype=ctx.dtype)
        scale = upstream.to(dtype=ctx.dtype)*weights/ctx.mass
        grad_hidden = torch.zeros_like(h)
        grad_rows = torch.empty_like(new_rows, dtype=ctx.dtype)
        for start, end, w in _tiles(weight, new_rows, ctx.boundary, ctx.chunk, ctx.dtype, ctx.workspace):
            logits = h @ w.T
            grad_logits = torch.exp(logits-lse[:, None])*scale[:, None]
            selected = ((labels >= start) & (labels < end)).nonzero(as_tuple=False).flatten()
            grad_logits[selected, labels.index_select(0, selected)-start] -= scale.index_select(0, selected)
            if negative:
                rows, rest, prob = negative
                sub = logits.index_select(0, rows)
                inside = start <= ctx.negative_token < end
                if inside:
                    sub[:, ctx.negative_token-start] = -torch.inf
                # dL/dz = p(think) * (one_hot(think) - softmax(non-think)).
                extra = -torch.exp(sub-rest[:, None])
                if inside:
                    extra[:, ctx.negative_token-start] = 1
                grad_logits.index_add_(0, rows, extra * (prob * upstream / ctx.mass)[:, None])
            grad_hidden.add_(grad_logits @ w)
            if start >= ctx.boundary:
                grad_rows[start-ctx.boundary:end-ctx.boundary].copy_(grad_logits.T @ h)
        return (None, grad_rows.to(dtype=new_rows.dtype), grad_hidden.to(dtype=hidden.dtype),
                *([None] * (len(ctx.needs_input_grad)-3)))


def chunked_partitioned_linear_cross_entropy(
        weight: torch.Tensor,
        trainable_rows: torch.Tensor,
        hidden_states: torch.Tensor,
        labels: torch.Tensor,
        *,
        base_vocab_size: int,
        chunk_size: int | None = None,
        token_weights: torch.Tensor | None = None,
        return_unweighted_loss: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Softmax includes ALL old/new candidates; only new weight rows get grad."""
    if weight.requires_grad:
        raise ValueError("Partitioned output base weight must be frozen")
    if type(base_vocab_size) is not int or weight.ndim != 2 or not 0 < base_vocab_size < weight.shape[0]:
        raise ValueError("Invalid partitioned output vocabulary boundary")
    if hidden_states.ndim != 2 or hidden_states.shape[1] != weight.shape[1]:
        raise ValueError("Partitioned output hidden width differs from weight")
    if tuple(trainable_rows.shape) != (weight.shape[0]-base_vocab_size, weight.shape[1]):
        raise ValueError("Partitioned output trainable row shape differs")
    if (labels.ndim != 1 or labels.shape[0] != hidden_states.shape[0] or labels.numel() == 0
            or labels.dtype != torch.long):
        raise ValueError("Expected one nonempty long target per hidden row")
    if int(labels.amin().item()) < 0 or int(labels.amax().item()) >= weight.shape[0]:
        raise ValueError("Partitioned output target is outside vocabulary")
    if len({weight.device, trainable_rows.device, hidden_states.device, labels.device}) != 1:
        raise ValueError("Partitioned output tensors must share one device")
    chunk = int(chunk_size if chunk_size is not None else os.environ.get("GUIPILOT_HEAD_VOCAB_CHUNK", "4096"))
    if chunk <= 0:
        raise ValueError("Partitioned output vocabulary chunk size must be positive")
    weights, mass = None, float(labels.numel())
    if token_weights is not None:
        if (token_weights.shape != labels.shape or not token_weights.is_floating_point()
                or token_weights.requires_grad):
            raise ValueError("Loss weights must be fixed floating values with one entry per target")
        weights = token_weights.detach().to(device=hidden_states.device)
        if not bool(torch.isfinite(weights).all().item()) or bool((weights <= 0).any().item()):
            raise ValueError("Loss weights must be finite and positive")
        mass = float(weights.sum(dtype=torch.float64).item())
        if not math.isfinite(mass) or mass <= 0:
            raise ValueError("Loss weight mass must be finite and positive")
    loss, raw = _PartitionedCrossEntropy.apply(
        weight, trainable_rows, hidden_states, labels, base_vocab_size, chunk, weights, mass)
    return (loss, raw) if return_unweighted_loss else loss
