"""Numerical references for grouped attention dimensions and a tiled online softmax."""


def shapes(prefix, queries, *, group=6, d=256, tile=1024):
    """Report exact logical GEMMs, before optional reduction-axis slicing."""
    if not queries or min(queries) <= 0 or prefix < 0 or min(group, d, tile) <= 0:
        raise ValueError("Invalid attention geometry")
    q = sum(queries)
    return {
        "qk_dp_common": d,
        "shared_pv_dq": [q * group, prefix, d],
        "shared_dk_dv": [prefix, q * group, d],
        "private_pv_dq": [[s * group, s, d] for s in queries],
        "private_dk_dv": [[s, s * group, d] for s in queries],
        "complete_shared_kv_chunks": divmod(prefix, tile),
        "complete_shared_query_chunks": divmod(q*group, tile),
    }


def _online_pv(q, k, v, multiply, width=1024):
    """One live score block; apply a single softmax across the whole prefix."""
    import torch
    if width <= 0 or k.shape != v.shape or not len(k):
        raise ValueError("Expected a positive block and matching K/V")
    m = q.new_full((len(q),), -torch.inf, dtype=torch.float32)
    denom = torch.zeros_like(m)
    acc = q.new_zeros(q.shape, dtype=torch.float32)
    full = 0
    for start in range(0, len(k), width):
        keys, values = k[start:start+width], v[start:start+width]
        s = (q @ keys.T).float() * q.shape[-1]**-.5
        new_m = torch.maximum(m, s.amax(dim=-1))
        alpha = torch.exp(m - new_m)
        p = torch.exp(s - new_m[:, None])
        denom = denom * alpha + p.sum(dim=-1)
        if len(keys) == width:
            block = multiply(p.to(v.dtype), values)
            full += 1
        else:
            block = p.to(v.dtype) @ values
        acc = acc * alpha[:, None] + block.float()
        m = new_m
    return acc / denom[:, None], full
