"""Dense connected oracles and opt-in bounded CUDA kernel checks.

Set GUIPILOT_RUN_SHARED_PREFIX_CUDA=1 for the CUDA tests. The default CPU
suite does not take ownership of a GPU used by a training worker.
"""
import os

import pytest
import torch

from guipilot.training.shared_prefix_attention import (
    reference_shared_prefix_attention,
    shared_prefix_attention,
    shared_prefix_attention_backward,
    shared_prefix_attention_forward,
)
from guipilot.training import shared_prefix_attention as kernel_module


CUDA = pytest.mark.skipif(
    os.environ.get("GUIPILOT_RUN_SHARED_PREFIX_CUDA") != "1" or not torch.cuda.is_available(),
    reason="bounded GPU checks require explicit GPU ownership",
)


def _inputs(b, s, p, h, hk, d, *, device="cpu", dtype=torch.float64, strided=False):
    shapes = [(b, s, h, d), (b, s, hk, d), (b, s, hk, d), (p, hk, d), (p, hk, d)]
    xs = []
    for shape in shapes:
        if strided:
            if len(shape) == 4:
                v = torch.randn((shape[0], shape[2], shape[1], shape[3]), device=device, dtype=dtype).transpose(1, 2)
            else:
                v = torch.randn((shape[1], shape[0], shape[2]), device=device, dtype=dtype).transpose(0, 1)
        else:
            v = torch.randn(shape, device=device, dtype=dtype)
        xs.append(v.requires_grad_())
    return xs


def _independent_oracle(q, k, v, kp, vp, lengths=None, scale=None):
    # Intentionally per-row/per-query/per-head, unlike the dense reference's
    # cat/repeat/matmul implementation. Every input remains graph connected.
    b, s, h, d = q.shape
    hk = k.shape[2]
    anchor = sum(x.sum()*0 for x in (q, k, v, kp, vp))
    out = torch.zeros_like(q)+anchor
    rows = []
    for bi in range(b):
        queries = []
        length = s if lengths is None else int(lengths[bi])
        for si in range(s):
            heads = []
            for hi in range(h):
                if si >= length:
                    heads.append(q[bi, si, hi]*0+anchor)
                    continue
                ki = hi//(h//hk)
                keys = torch.cat((kp[:, ki], k[bi, :si+1, ki]), 0)
                vals = torch.cat((vp[:, ki], v[bi, :si+1, ki]), 0)
                weights = torch.softmax(keys@q[bi, si, hi]*(d**-.5 if scale is None else scale), 0)
                heads.append(weights@vals)
            queries.append(torch.stack(heads))
        if queries:
            rows.append(torch.stack(queries))
    return torch.stack(rows) if s else out


@pytest.mark.parametrize("s,p,group,lengths", [
    (3, 5, 1, [3, 2]), (5, 0, 2, [5, 0]), (3, 4, 6, [0, 0]), (0, 4, 2, [0, 0]),
])
def test_cpu_reference_connected_gradients(s, p, group, lengths):
    torch.manual_seed(81)
    xs = _inputs(2, s, p, 2*group, 2, 8)
    lengths = torch.tensor(lengths)
    out = reference_shared_prefix_attention(*xs, valid_suffix_lengths=lengths, softmax_scale=.37)
    expected = _independent_oracle(*xs, lengths, .37)
    seed = torch.randn_like(out)
    a = torch.autograd.grad(out, xs, seed)
    e = torch.autograd.grad(expected, xs, seed)
    torch.testing.assert_close(out, expected, atol=1e-12, rtol=1e-12)
    for av, ev in zip(a, e):
        torch.testing.assert_close(av, ev, atol=1e-12, rtol=1e-12)


def test_validation_and_no_silent_cpu_fallback():
    xs = _inputs(2, 3, 5, 4, 2, 8)
    with pytest.raises(ValueError, match="requires CUDA"):
        shared_prefix_attention(*xs)
    with pytest.raises(ValueError, match="outside"):
        reference_shared_prefix_attention(*xs, valid_suffix_lengths=torch.tensor([4, 2]))
    with pytest.raises(ValueError, match="integer"):
        reference_shared_prefix_attention(*xs, valid_suffix_lengths=torch.ones(2))
    with pytest.raises(ValueError, match="positive"):
        reference_shared_prefix_attention(*xs, softmax_scale=-1)
    with pytest.raises(ValueError, match="direct mode"):
        shared_prefix_attention(*xs, prefix_grad_mode="direct")
    with pytest.raises(ValueError, match="callable"):
        shared_prefix_attention(*xs, prefix_grad_ready=True)


@CUDA
@pytest.mark.parametrize("s,p,group,lengths,strided", [
    (7, 11, 1, [7, 3], False), (9, 0, 2, [9, 0], False),
    (0, 7, 6, [0, 0], False), (7, 11, 6, [0, 0], False),
    (17, 19, 2, [17, 8], True), (3, 0, 1, [0, 0], True),
])
def test_cuda_float32_forward_backward(s, p, group, lengths, strided):
    torch.manual_seed(91)
    xs = _inputs(2, s, p, 2*group, 2, 32, device="cuda", dtype=torch.float32, strided=strided)
    lengths = torch.tensor(lengths, device="cuda")
    out = shared_prefix_attention(*xs, valid_suffix_lengths=lengths)
    ref = reference_shared_prefix_attention(*xs, valid_suffix_lengths=lengths)
    seed = torch.randn_like(out)
    a = torch.autograd.grad(out, xs, seed)
    e = torch.autograd.grad(ref, xs, seed)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, ref, atol=3e-6, rtol=1e-5)
    for av, ev in zip(a, e):
        torch.testing.assert_close(av, ev, atol=5e-6, rtol=2e-5)


@CUDA
def test_cuda_actual_head_geometry_bfloat16():
    torch.manual_seed(2)
    xs = _inputs(8, 33, 512, 24, 4, 256, device="cuda", dtype=torch.bfloat16)
    lengths = torch.tensor([33, 31, 18, 0, 32, 1, 17, 29], device="cuda")
    out = shared_prefix_attention(*xs, valid_suffix_lengths=lengths)
    zs = [v.detach().float().requires_grad_() for v in xs]
    ref = reference_shared_prefix_attention(*zs, valid_suffix_lengths=lengths)
    seed = torch.randn_like(out)
    a = torch.autograd.grad(out, xs, seed)
    e = torch.autograd.grad(ref, zs, seed.float())
    torch.cuda.synchronize()
    torch.testing.assert_close(out.float(), ref, atol=.003, rtol=.02)
    for av, ev in zip(a, e):
        torch.testing.assert_close(av.float(), ev, atol=.008, rtol=.04)


@CUDA
def test_cuda_direct_prefix_grad_overwrites_and_has_no_duplicate_accumulation():
    torch.manual_seed(13)
    xs = _inputs(2, 7, 11, 12, 2, 32, device="cuda", dtype=torch.float32)
    seed = torch.randn_like(xs[0])
    ref = reference_shared_prefix_attention(*xs)
    expected = torch.autograd.grad(ref, xs, seed)
    # Real layer arenas provide disjoint roots in ONE storage. A coarse
    # same-storage alias test would incorrectly reject this supported layout.
    count = xs[3].numel()
    storage = torch.full((2*count+64,), 123., device="cuda", dtype=xs[3].dtype)
    buffers = (storage[:count].view_as(xs[3]), storage[count+64:].view_as(xs[4]))
    pointers = tuple(x.data_ptr() for x in buffers)
    # Simulates the arena's pre-bound leaf .grad storage. The direct function
    # returns None for prefix leaves, so native AccumulateGrad cannot double it.
    for value, buffer in zip(xs[3:], buffers):
        value.grad = buffer
    ready = []
    out = shared_prefix_attention(*xs, prefix_grad_buffers=buffers,
        prefix_grad_mode="direct", prefix_grad_ready=lambda: ready.append(True))
    out.backward(seed)
    torch.cuda.synchronize()
    assert ready == [True]
    assert tuple(x.data_ptr() for x in buffers) == pointers
    for actual, expected_value in zip([x.grad for x in xs], expected):
        torch.testing.assert_close(actual, expected_value, atol=5e-6, rtol=2e-5)
    # Return mode must reject this self-aliasing configuration.
    with pytest.raises(ValueError, match="leaf .grad"):
        shared_prefix_attention(*xs, prefix_grad_buffers=buffers)


@CUDA
def test_cuda_low_level_prefix_outputs_reused_and_working_memory_bounded():
    torch.manual_seed(14)
    xs = _inputs(8, 33, 4096, 24, 4, 256, device="cuda", dtype=torch.bfloat16)
    buffers = tuple(torch.full_like(x, 123.) for x in xs[3:])
    out, lse = shared_prefix_attention_forward(*xs)
    seed = torch.randn_like(out)
    # Warm compilation before measuring actual live tensor storage.
    grads = shared_prefix_attention_backward(*xs, out, lse, seed, prefix_grad_buffers=buffers)
    del grads
    torch.cuda.synchronize()
    start = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    grads = shared_prefix_attention_backward(*xs, out, lse, seed, prefix_grad_buffers=buffers)
    torch.cuda.synchronize()
    assert grads[3] is buffers[0] and grads[4] is buffers[1]
    suffix_bytes = sum(x.numel()*x.element_size() for x in xs[:3])
    # Only suffix-sized dQ/dKV plus B*H*S FP32 delta; never a P-sized
    # allocation when shared prefix outputs are supplied, much less B*P*Hq.
    assert torch.cuda.max_memory_allocated()-start <= suffix_bytes+4*8*24*33+2**20


@CUDA
def test_cuda_runtime_shapes_and_outer_strides_reuse_compiled_variants():
    # Diagnostic only: pinned Triton 3.7's in-process compiled-kernel cache.
    # Production code does not inspect private cache internals. Tensor/head
    # layout classes stay constant; B/S/P and outer stride values all change,
    # including value=1 and divisible/non-divisible-by-16 shape classes.
    kernels = [getattr(kernel_module, name) for name in ("_forward", "_delta", "_backward_q", "_backward_kv")]
    device = torch.cuda.current_device()
    warmed_counts = None
    for b, s, p, strided in ((2, 31, 37, False), (3, 32, 48, True), (4, 33, 49, False), (1, 16, 17, True)):
        xs = _inputs(b, s, p, 4, 2, 32, device="cuda", dtype=torch.float32, strided=strided)
        lengths = torch.tensor([max(0, s-i) for i in range(b)], device="cuda")
        out = shared_prefix_attention(*xs, valid_suffix_lengths=lengths)
        ref = reference_shared_prefix_attention(*xs, valid_suffix_lengths=lengths)
        seed = torch.randn_like(out)
        actual = torch.autograd.grad(out, xs, seed)
        expected = torch.autograd.grad(ref, xs, seed)
        torch.cuda.synchronize()
        torch.testing.assert_close(out, ref, atol=3e-6, rtol=1e-5)
        for av, ev in zip(actual, expected):
            torch.testing.assert_close(av, ev, atol=5e-6, rtol=2e-5)
        counts = tuple(len(k.device_caches[device][0]) for k in kernels)
        if warmed_counts is None:
            warmed_counts = counts
        assert counts == warmed_counts, "runtime extents/strides unexpectedly created kernel variants"


@CUDA
def test_cuda_nonunit_inner_strides_and_odd_head_dimension():
    shapes = [(2, 5, 4, 17), (2, 5, 2, 17), (2, 5, 2, 17), (7, 2, 17), (7, 2, 17)]
    xs = [torch.randn((*shape[:-1], shape[-1]*2), device="cuda")[..., ::2].requires_grad_() for shape in shapes]
    out = shared_prefix_attention(*xs)
    ref = reference_shared_prefix_attention(*xs)
    seed = torch.randn((*out.shape[:-1], out.shape[-1]*2), device="cuda")[..., ::2]
    actual = torch.autograd.grad(out, xs, seed)
    expected = torch.autograd.grad(ref, xs, seed)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, ref, atol=3e-6, rtol=1e-5)
    for av, ev in zip(actual, expected):
        torch.testing.assert_close(av, ev, atol=5e-6, rtol=2e-5)
