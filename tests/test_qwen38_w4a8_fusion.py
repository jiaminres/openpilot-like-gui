"""CPU-only checks of W4A8 row fusion; no Triton, model downloads or CUDA."""

import gc
import json
import weakref

import pytest
import torch
from torch import nn

from tools.diagnostics.qwen38_w4a8_fusion import fuse_shared_inputs


class _Packed(nn.Module):
    def __init__(self, packed, scales, expected):
        super().__init__()
        n, k = expected
        assert packed.shape == (n, k // 8) and scales.shape == (n, k // 128)
        self.register_buffer("packed", packed)
        self.register_buffer("scales", scales)
        self.fast_unpack = False
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        shifts = torch.arange(0, 32, 4, dtype=torch.int32)
        codes = ((self.packed[..., None] >> shifts) & 15).flatten(1) - 8
        return x @ (codes.float() * self.scales.repeat_interleave(128, 1)).T


def _op(n):
    gen = torch.Generator().manual_seed(n + _op.count)
    _op.count += 1
    packed = torch.randint(-(2**31), 2**31, (n, 32), dtype=torch.int32, generator=gen)
    scales = torch.randint(1, 8, (n, 2), generator=gen).to(torch.bfloat16)
    op = _Packed(packed, scales, (n, 256))
    op.fast_unpack = True
    return op


class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj, self.up_proj = _op(32), _op(32)

    def forward(self, x):
        return torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x)


class _Full(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj = _op(64), _op(16), _op(16)

    def forward(self, x, fault=None):
        q = self.q_proj(x)
        if fault == "raise":
            raise ValueError("q_norm failed")
        if fault == "order":
            return self.v_proj(x)
        k = self.k_proj(x.clone() if fault == "input" else x)
        return q.view(*x.shape[:-1], -1, 16), k, self.v_proj(x)


class _Linear(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_proj_qkv, self.in_proj_z = _op(80), _op(48)
        self.in_proj_a = nn.Linear(256, 16, bias=False)

    def forward(self, x):
        return self.in_proj_qkv(x).transpose(1, 2), self.in_proj_z(x)


def _model():
    _op.count = 0
    full, linear = nn.Module(), nn.Module()
    full.self_attn, full.mlp = _Full(), _MLP()
    linear.linear_attn, linear.mlp = _Linear(), _MLP()
    model = nn.Module()
    model.model = nn.Module()
    model.model.language_model = nn.Module()
    model.model.language_model.layers = nn.ModuleList([full, linear])
    return model.eval(), full, linear


@pytest.mark.parametrize("batch,time", [(1, 1), (1, 17), (2, 5)])
def test_shared_projection_values_strides_and_ownership(batch, time):
    model, full, linear = _model()
    x = torch.arange(batch * time * 256).view(batch, time, -1).remainder(7).float() - 3
    owners = (full.self_attn, linear.linear_attn, full.mlp, linear.mlp)
    expected = [op(x) for op in owners]
    old = [weakref.ref(t) for t in model.buffers()]
    elements = sum(t.numel() for t in model.buffers())
    untouched = linear.linear_attn.in_proj_a
    stats = fuse_shared_inputs(model)
    assert json.loads(json.dumps(stats)) == dict(
        groups=dict(mlp=2, self_attn=1, linear_attn=1),
        merged=4,
        source_projections=9,
        saved_projections=5,
    )
    gc.collect()
    assert all(ref() is None for ref in old)
    assert sum(t.numel() for t in model.buffers()) == elements
    assert len(list(model.buffers())) == 8
    assert linear.linear_attn.in_proj_a is untouched
    for op, ref in zip(owners, expected, strict=True):
        actual = op(x)
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
        if isinstance(ref, tuple):
            assert [t.stride() for t in actual] == [t.stride() for t in ref]
    fused = [op for op in model.modules() if isinstance(op, _Packed)]
    assert len(fused) == 4
    assert sorted(op.projection_widths for op in fused) == [
        (32, 32), (32, 32), (64, 16, 16), (80, 48),
    ]
    assert all(op.calls == 1 and op.fast_unpack and not op.training for op in fused)


def test_exception_and_bad_follower_never_reuse_a_stale_tensor():
    model, full, _ = _model()
    attn = full.self_attn
    x = torch.ones(1, 1, 256)
    expected = attn(x)
    fuse_shared_inputs(model)
    for fault in ("raise", "order", "input"):
        with pytest.raises(ValueError if fault == "raise" else RuntimeError):
            attn(x, fault)
        assert not attn.q_proj.scope.stack
        with pytest.raises(RuntimeError, match="enclosing"):
            attn.k_proj(x)
        torch.testing.assert_close(attn(x), expected)
        x.neg_()
        torch.testing.assert_close(attn(x), tuple(-t for t in expected))
        x.neg_()


def test_mixed_precision_validation_happens_before_replacing_any_weight():
    model, full, linear = _model()
    original = full.mlp.gate_proj
    linear.linear_attn.in_proj_z.scales = linear.linear_attn.in_proj_z.scales.float()
    with pytest.raises(ValueError, match="compatible"):
        fuse_shared_inputs(model)
    assert full.mlp.gate_proj is original
