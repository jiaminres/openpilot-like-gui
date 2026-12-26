"""Request-local single-stream decode for training's no-grad intent summaries."""
from contextlib import contextmanager

import torch


class SummaryCache:
    """Keep the prefilled linear states and allocate each full layer's KV once."""

    def __init__(self, cache, length, capacity, device):
        from flash_attn import flash_attn_with_kvcache

        self.attend = flash_attn_with_kvcache
        self.layers = cache.layers
        self.length = torch.tensor([length], device=device, dtype=torch.int32)
        self.capacity = capacity
        self.kv = {}
        for i, layer in enumerate(self.layers):
            if getattr(layer, "keys", None) is None:
                continue
            rows = []
            for t in (layer.keys, layer.values):
                b, h, s, d = t.shape
                if b != 1 or s != length or capacity < s:
                    raise ValueError("Invalid text-only summary prefix")
                buf = t.new_empty((1, capacity, h, d))
                buf[:, :length].copy_(t.transpose(1, 2))
                rows.append(buf)
            self.kv[i] = tuple(rows)

    def get_seq_length(self):
        return self.length

    def get_mask_sizes(self, query_length, layer_idx):
        # No padding mask. The fused attention reads the device cursor below.
        return self.capacity, 0

    def has_previous_state(self, *args):
        return True

    def update_recurrent_state(self, state, index):
        return self.layers[index].recurrent_states.copy_(state)

    def try_shared_prefix_attention(self, q, k, v, *, layer_idx, attention_mask, dropout, scaling):
        if attention_mask is not None or dropout or q.shape[2] != 1:
            raise ValueError("Expected one unpadded, no-dropout summary token")
        return self.attend(q.transpose(1, 2), *self.kv[layer_idx],
                           k=k.transpose(1, 2), v=v.transpose(1, 2),
                           cache_seqlens=self.length, causal=True, softmax_scale=scaling)


@contextmanager
def summary_decode_scope(text, compute, device):
    """On exit restore the trainer even if the model stopped early or capture failed."""
    old_freq = text.rotary_emb.inv_freq
    old_mode = compute.summary_decode
    if old_mode or torch.is_grad_enabled() or text.training:
        raise RuntimeError("Summary decoding requires a dedicated no-grad evaluation slot")
    try:
        text.rotary_emb.inv_freq = old_freq.to(device)
        compute.summary_decode = True
        yield
    finally:
        compute.summary_decode = old_mode
        text.rotary_emb.inv_freq = old_freq


class SummaryReplay:
    def __init__(self, qwen, cache, length, limit, device):
        self.model = qwen
        self.cache = SummaryCache(cache, length, length + limit, device)
        self.pos = torch.full((1, 1), length, device=device, dtype=torch.long)
        self.ids = torch.zeros_like(self.pos)
        self.graph = None
        self.steps = 0
        self.limit = limit

    def _step(self):
        out = self.model.model.language_model(input_ids=self.ids, position_ids=self.pos,
                                             past_key_values=self.cache, use_cache=True)
        self.cache.length.add_(1)
        self.pos.add_(1)
        return self.model.lm_head(out.last_hidden_state[:, -1:, :])[0, 0]

    def __call__(self, token):
        if self.steps >= self.limit:
            raise RuntimeError("Summary decode exceeded its allocated KV")
        self.ids.fill_(token)
        self.steps += 1
        if self.steps <= 3:
            return self._step()
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.logits = self._step()
        self.graph.replay()
        return self.logits
