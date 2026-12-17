"""Non-mining Pearl admission analysis + explicit resident operator seam.

Source baseline: pearl-research-labs/pearl@1406165cb, miner/vllm-miner/src/vllm_miner.
No CUDA init, plugin imports, opaque process starts or reward logic on import.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

COMMIT = "1406165cbf74f7d90d9fbfb11ee77ebdb4968942"
DEFAULT_M_BUCKETS = (2048, 8192)
DEFAULT_MIN_TOKENS = 1024


def dense_tile(n, k, sm):
    """Necessary host-side geometry only. Actual kernel availability is a second gate."""
    if sm not in (90, 100, 120) or not 0 < n < 2**24 or k < 1024 or k % 512:
        return None
    # Follow select_tile order, *then* supports_lottery_family, not a product-name test.
    if n % 64 == 0 and k <= 42496:
        return 4, 64
    if sm == 100 and n % 32 == 0 and k <= 58368:
        return 16, 32
    return None


def prefill_bucket(m):
    if m < DEFAULT_MIN_TOKENS:
        return None
    return next((size for size in DEFAULT_M_BUCKETS if m <= size), None)


class ShapeProbe:
    """Observe actual model calls (never history length or private frame contents)."""
    def __init__(self, model, *, sm):
        self.sm = sm
        self.layers = Counter()
        self.prefill = self.decode = self.eligible = self.last_prefill = 0
        self.last_bucket = None
        language = getattr(getattr(getattr(model, "model", None), "qwen", None), "model", None)
        for name, module in getattr(language, "language_model", language).named_modules() if language else ():
            if (name.startswith("layers.") and hasattr(module, "in_features")
                    and hasattr(module, "out_features") and (hasattr(module, "weight") or hasattr(module, "packed"))
                    and dense_tile(module.out_features, module.in_features, sm)):
                self.layers[(module.out_features, module.in_features)] += 1

    def observe(self, m):
        if m == 1:
            self.decode += 1
            return
        if m < 1:
            return
        self.prefill += 1
        self.last_prefill = m
        self.last_bucket = prefill_bucket(m)
        self.eligible += int(bool(self.last_bucket and self.layers))

    def report(self):
        return dict(backend="PyTorch", pearl="profile_only", sm=self.sm, eligible=self.eligible,
                    prefill=self.prefill, decode=self.decode, last_m=self.last_prefill,
                    bucket=self.last_bucket, layers=sum(self.layers.values()))


@dataclass(frozen=True)
class ResidentProjection:
    """Use the official registered op for one *stable* resident projection only.

    The caller owns the registered FP10 planes and their lifetime. Never register
    a rolling BF16/INT4 slot; never replace the enclosing LoRA module. Official
    apply_linear handles job readiness, capture, OOM cooldown and FP8 fallback.
    """
    state: object
    sm: int
    apply_linear: object
    lookup_state: object

    def __call__(self, x, bias, *, fallback):
        from torch import bfloat16
        s = self.state
        if (not x.is_cuda or x.dtype != bfloat16 or x.shape[-1] != s.k
                or not dense_tile(s.n, s.k, self.sm) or x.device != s.weight.device
                or bias is not None and (bias.dtype != bfloat16 or bias.device != x.device)):
            return fallback(x, bias)
        try:
            active = self.lookup_state(s.weight)
        except RuntimeError:
            return fallback(x, bias)
        if active is not s:
            return fallback(x, bias)
        return self.apply_linear(x, s.weight, bias)

    @classmethod
    def from_registered(cls, state, *, sm):
        import torch
        from vllm_miner.state import lookup_state
        if lookup_state(state.weight) is not state:
            raise ValueError("Pearl weight is not registered")
        return cls(state, sm, torch.ops.pearl.apply_linear, lookup_state)
