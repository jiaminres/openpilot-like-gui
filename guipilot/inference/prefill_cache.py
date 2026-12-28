"""Fixed storage for one resident Qwen; only the live worker owns this object.

A closed turn appends to [0, committed). The observation and its autoregressive
tokens occupy the replaceable tail. No screenshot branch can become history by
moving a pointer: the next observation first appends the real action interval.
"""
from __future__ import annotations

from types import SimpleNamespace

import torch


def storage_bytes(cfg, capacity, dtype):
    """KV + two sets of the linear attention states, excluding graph workspaces."""
    item = dtype.itemsize
    heads = cfg.num_key_value_heads
    kv = capacity * 2 * heads * cfg.head_dim
    channels = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim
    channels += cfg.linear_num_value_heads * cfg.linear_value_head_dim
    conv = channels * cfg.linear_conv_kernel_dim
    state = cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim
    return item * sum(kv if kind == "full_attention" else 2 * (conv + state)
                      for kind in cfg.layer_types)


class LiveCache:
    """Device cursor and tensor addresses are stable across graph replays."""

    def __init__(self, cfg, capacity, device, dtype, *, attend=None):
        if attend is None:
            from flash_attn import flash_attn_with_kvcache
            attend = flash_attn_with_kvcache
        self.attend = attend
        self.capacity = capacity
        self.length = torch.zeros(1, dtype=torch.int32, device=device)
        self.layers = []
        self.kv = {}
        self.saved = []
        self.cursor = self.committed = 0
        self.generation = 0
        self.valid = self.conv_indices = None
        self.conv_width = cfg.linear_conv_kernel_dim
        self.conv_offsets = torch.arange(self.conv_width, device=device)
        for i, kind in enumerate(cfg.layer_types):
            if kind == "full_attention":
                shape = (1, capacity, cfg.num_key_value_heads, cfg.head_dim)
                self.kv[i] = tuple(torch.empty(shape, device=device, dtype=dtype) for _ in range(2))
                self.layers.append(None)
            elif kind == "linear_attention":
                v = cfg.linear_num_value_heads * cfg.linear_value_head_dim
                c = cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 + v
                conv = torch.empty((1, c, cfg.linear_conv_kernel_dim), device=device, dtype=dtype)
                # The old DynamicCache stores both states in conv.dtype (not
                # the FLA FP32 return dtype). Retain that rounding boundary.
                state = conv.new_empty((1, cfg.linear_num_value_heads, cfg.linear_key_head_dim,
                                        cfg.linear_value_head_dim))
                self.layers.append(SimpleNamespace(conv_states=conv, recurrent_states=state))
                self.saved.extend((t, torch.empty_like(t)) for t in (conv, state))
            else:
                raise ValueError(f"Unsupported execution layer: {kind}")

    def restore(self, committed):
        if committed not in (0, self.committed):
            raise RuntimeError("Stale committed execution prefix")
        self.generation += 1
        self.committed = self.cursor = committed
        self.length.fill_(committed)
        if committed:
            for state, saved in self.saved:
                state.copy_(saved)

    def commit(self):
        if not self.committed <= self.cursor <= self.capacity:
            raise RuntimeError("Invalid execution prefix cursor")
        self.committed = self.cursor
        for state, saved in self.saved:
            saved.copy_(state)

    def require(self, count):
        if count <= 0 or self.cursor + count > self.capacity:
            raise ValueError("执行上下文超出缓存容量")

    def set_real_rows(self, rows, count):
        """Only graph buckets have padding. count is a *device* scalar."""
        self.valid = rows < count
        self.conv_indices = self.conv_offsets + count

    def clear_real_rows(self):
        self.valid = self.conv_indices = None

    def prefill_conv_window(self, mixed):
        # [old convolution window | real tokens | unused suffix].
        # F.pad(..., negative) would incorrectly take the last padded rows.
        return mixed.index_select(-1, self.conv_indices)

    def prefill_gates(self, g, beta):
        # g is log decay; exp(0)=1. beta=0 forbids a write. Both are
        # required for the padded suffix to be an identity on the FLA state.
        unused = ~self.valid.view(1, -1, 1)
        return g.masked_fill(unused, 0.), beta.masked_fill(unused, 0.)

    def get_seq_length(self):
        return self.cursor

    def get_mask_sizes(self, query_length, layer_idx):
        return self.cursor + query_length, 0

    def has_previous_state(self, *args):
        return self.cursor > 0

    def update_conv_state(self, state, index):
        return self.layers[index].conv_states.copy_(state)

    def update_recurrent_state(self, state, index):
        return self.layers[index].recurrent_states.copy_(state)

    def try_shared_prefix_attention(self, q, k, v, *, layer_idx, attention_mask, dropout, scaling):
        if attention_mask is not None or dropout or q.shape[0] != 1 or q.shape[2] != k.shape[2]:
            raise ValueError("Expected one unpadded causal Qwen observation")
        return self.attend(q.transpose(1, 2), *self.kv[layer_idx], k=k.transpose(1, 2),
                           v=v.transpose(1, 2), cache_seqlens=self.length,
                           causal=True, softmax_scale=scaling)
