"""Exact full-native-vocabulary loss with bounded logits and frozen word weights."""
from __future__ import annotations

import math
import os

import torch

from guipilot.training.partitioned_head_loss import _PartitionedCrossEntropy


def chunked_frozen_linear_cross_entropy(weight, hidden, labels, *, token_weights=None,
        chunk_size=None, return_unweighted_loss=False, negative_rows=None, negative_token=None,
        workspace=None):
    if weight.requires_grad or weight.ndim!=2 or hidden.ndim!=2 or hidden.shape[1]!=weight.shape[1]:
        raise ValueError('Native output requires a frozen [V,H] matrix and matching [N,H] inputs')
    if labels.ndim!=1 or labels.shape[0]!=hidden.shape[0] or labels.numel()==0 or labels.dtype!=torch.long:
        raise ValueError('Native output requires one nonempty long target per hidden row')
    if hidden.device != labels.device or (weight.device != hidden.device and workspace is None):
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
    # Boundary V makes the second partition empty: ALL original candidates
    # participate, the custom backward produces only dHidden, never dWeight.
    empty_rows=weight.new_empty((0,weight.shape[1]))
    if negative_rows is not None:
        if (negative_rows.dtype != torch.long or negative_rows.ndim != 1 or not negative_rows.numel()
                or negative_rows.device != hidden.device or type(negative_token) is not int
                or not 0 <= negative_token < weight.shape[0] or weight.shape[0] < 2
                or bool((negative_rows < 0).any()) or bool((negative_rows >= len(labels)).any())
                or bool((negative_rows[1:] <= negative_rows[:-1]).any())
                or bool((labels[negative_rows] == negative_token).any())):
            raise ValueError("invalid direct-action negative supervision")
        mass += negative_rows.numel()
    loss,raw=_PartitionedCrossEntropy.apply(weight,empty_rows,hidden,labels,int(weight.shape[0]),chunk,weights,mass,
                                            negative_rows,negative_token,workspace)
    return (loss,raw) if return_unweighted_loss else loss
