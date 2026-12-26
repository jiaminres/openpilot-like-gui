"""Packed full-attention cache: numeric rows never own their BF16 adjoints."""
import pytest
import torch

from guipilot.training.cpu_cache_bank import CacheBoundaryId, CpuCacheBank, LayerCacheSpec
from guipilot.training.layer_cache_arena import LayerCacheArena, plan_qwen_layer_cache_layout
from guipilot.training import shared_prefix_attention as attn

CUDA = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
                          reason="requires SM120")
NAMES = ("full_key", "full_value")


def test_cpu_and_arena_distinguish_packed_rows_scales_and_cotangents():
    layout = plan_qwen_layer_cache_layout(dict(num_key_value_heads=4, head_dim=256),
                                          ["full_attention"], 128, {0: 0})
    arena = LayerCacheArena(layout, device="cpu", packed_kv=True)
    bank = CpuCacheBank([LayerCacheSpec.full(0, (4, 256), dtype=torch.float8_e4m3fn)], 128)
    old = CacheBoundaryId(0, 47, 0, 1)
    tail = CacheBoundaryId(0, 128, 0, 1)
    k, v = (torch.randn(128, 4, 256).to(torch.float8_e4m3fn) for _ in range(2))
    sk, sv = (torch.rand(128, 4) for _ in range(2))
    with bank.begin(old) as tx:
        with pytest.raises(ValueError, match="scale"):
            tx.append_full(0, k[:47], v[:47])
        with pytest.raises(ValueError, match="scale"):
            tx.append_full(0, k[:47], v[:47], scales=(sk[:47].half(), sv[:47]))
        tx.append_full(0, k[:47], v[:47], scales=(sk[:47], sv[:47]))
        tx.publish()
    with bank.begin(tail, old) as tx:
        tx.append_full(0, k[47:], v[47:], scales=(sk[47:], sv[47:]))
        tx.publish()
    assert bank.value_bytes == 128*4*2*(256+4)
    assert bank.gradient_bytes == 128*4*2*256*2
    assert arena.allocated_bytes == bank.value_bytes + bank.gradient_bytes
    for identity in (old, tail):
        rows = identity.token_count
        values = bank.read_layer(identity, 0)
        lease = arena.load_layer(0, values, parameter_version=1, segment_id=0, boundary_id=identity)
        arena.wait_ready(lease)
        for name, data, scale in zip(NAMES, (k,v), (sk,sv)):
            assert torch.equal(lease.values[name].view(torch.uint8), data[:rows].view(torch.uint8))
            assert torch.equal(lease.values[name + "_scale"], scale[:rows])
        assert set(lease.grad_buffers) == set(NAMES)
        for grad in arena.direct_gradient_buffers(lease, NAMES):
            assert grad.dtype == torch.bfloat16
            grad.fill_(1.)
        arena.finish_direct_gradient_write(lease, NAMES)
        with pytest.raises(RuntimeError, match="already received"):
            arena.finish_direct_gradient_write(lease, NAMES)
        cpu = arena.offload_gradients(lease).wait()
        bank.add_layer_grads(identity, 0, cpu)
        arena.release(lease)
    grad = bank.take_output_seed(tail, old, 0)
    assert grad["full_key"].shape == (81,4,256) and grad["full_key"].eq(1).all()
    bank.consume_output_seed(tail, old, 0)
    root_grad = bank.take_output_seed(old, None, 0)
    assert root_grad["full_key"].eq(2).all()
    bank.consume_output_seed(old, None, 0)
    bank.release_window()
    assert bank.total_bytes == 0
    arena.close()

@CUDA
@pytest.mark.parametrize("p,s", [(0, 17), (129, 65), (4097, 35)])
def test_packed_forward_backward_reuses_quantized_rows_and_exact_history(monkeypatch, p, s):
    torch.manual_seed(33)
    def rand(*dims):
        return torch.randn(dims, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q, k, v = rand(2, s, 6, 256), rand(2, s, 1, 256), rand(2, s, 1, 256)
    kp, vp = rand(p, 1, 256), rand(p, 1, 256)
    do = torch.randn_like(q)
    lengths = torch.tensor([s, s-9], device="cuda", dtype=torch.int32)
    opts = dict(mxfp8=True, valid_suffix_lengths=lengths)
    reference, lse = attn.shared_prefix_attention_forward(q, k, v, kp, vp, **opts)
    expected = attn.shared_prefix_attention_backward(q, k, v, kp, vp, reference, lse, do, **opts)
    pairs = [attn._attention_operand(x, True) for x in (kp, vp)]
    codes = [x.cpu().cuda() for x, _ in pairs]
    scales = tuple(t.cpu().cuda().view(p, 1) for _, t in pairs)
    buf = tuple(torch.full_like(x, float("nan")) for x in (kp, vp))
    calls, done, captured = [], [], []
    original = attn._attention_operand
    def counted(x, mx, query_group=0):
        calls.append(x.data_ptr())
        return original(x, mx, query_group)
    monkeypatch.setattr(attn, "_attention_operand", counted)
    out = attn.shared_prefix_attention(q, k, v, *codes, prefix_scales=scales,
        prefix_grad_buffers=buf, prefix_grad_mode="direct", prefix_grad_ready=lambda: done.append(1),
        capture_kv=lambda *values: captured.append(values), **opts)
    assert len(captured) == 1
    for value, scale, original_value in zip(captured[0][:2], captured[0][2:], (k, v)):
        quant, factors = original(original_value, True)
        assert torch.equal(value.view(torch.uint8), quant.view(torch.uint8))
        assert torch.equal(scale.flatten(), factors)
    assert torch.equal(reference, out)
    assert [a.dtype for a in out.grad_fn.saved_tensors[:5]] == [torch.float8_e4m3fn]*5
    assert [a.dtype for a in out.grad_fn.saved_tensors[5:10]] == [torch.float32]*5
    grads = torch.autograd.grad(out, (q, k, v), do)
    assert done == [1] and calls == [x.data_ptr() for x in (q, k, v, do)]
    for a, b in zip((*grads, *buf), expected, strict=True):
        assert torch.isfinite(a).all() and torch.equal(a, b)
    with pytest.raises(ValueError, match="packed"):
        attn.shared_prefix_attention(q, k, v, *codes, prefix_scales=scales, **opts)
    with pytest.raises(ValueError, match="scale"):
        attn.shared_prefix_attention(q, k, v, *codes, prefix_grad_mode="direct",
            prefix_grad_buffers=buf, prefix_scales=(scales[0].half(), scales[1]), **opts)


@CUDA
@pytest.mark.parametrize("s,p,padded", [(64, 4097, False), (67, 129, True)])
def test_grouped_query_pack_matches_unfolded_mx_for_all_five_gradients(monkeypatch, s, p, padded):
    """Keep head sharing, causal boundaries and masked tail rows sample-local."""
    torch.manual_seed(811)
    b, hk, group, d = 3, 2, 6, 256

    def rand(*dims):
        return torch.randn(dims, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    q = rand(b, hk * group, s, d).transpose(1, 2)
    inputs = q, rand(b, s, hk, d), rand(b, s, hk, d), rand(p, hk, d), rand(p, hk, d)
    do = torch.randn_like(q)
    lengths = torch.tensor([s, 35, 0], device="cuda", dtype=torch.int32) if padded else None
    opts = dict(valid_suffix_lengths=lengths, mxfp8=True)
    actual = attn.shared_prefix_attention(*inputs, **opts)
    packed_q = actual.grad_fn.saved_tensors[0]
    assert packed_q.is_contiguous() and packed_q.shape == (hk, b, group, s, d)
    grads = torch.autograd.grad(actual, inputs, do)
    output, lse = attn.shared_prefix_attention_forward(*inputs, **opts)
    assert lse.shape == (b, hk * group, s) and lse.is_contiguous()
    assert torch.equal(output, actual)

    # Exercise the original MX layout without storing a second copy of the kernel.
    pack = attn._attention_operand
    monkeypatch.setattr(attn, "_attention_operand", lambda x, mx, query_group=0: pack(x, mx))
    ref, ref_lse = attn.shared_prefix_attention_forward(*inputs, **opts)
    expected = attn.shared_prefix_attention_backward(*inputs, ref, ref_lse, do, **opts)
    for a, b_ref in zip((output, lse, *grads), (ref, ref_lse, *expected), strict=True):
        assert torch.equal(a, b_ref)


@CUDA
def test_mx_uses_unit_mma_and_local_fp32_row_scale(monkeypatch):
    from guipilot.training import shared_prefix_attention as kern
    torch.manual_seed(51)
    records = []
    class Watch:
        def __init__(self, fn):
            self.fn = fn
        def __getitem__(self, grid):
            def launch(*a, **kw):
                compiled = self.fn[grid](*a, **kw)
                records.append((self.fn.__name__, compiled.asm["ptx"]))
                return compiled
            return launch
    for name in ("_forward", "_backward_q", "_backward_kv"):
        monkeypatch.setattr(kern, name, Watch(getattr(kern, name)))
    def tensor(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    xs = (tensor(2, 35, 6, 256), tensor(2, 35, 1, 256), tensor(2, 35, 1, 256),
          tensor(41, 1, 256), tensor(41, 1, 256))
    out = kern.shared_prefix_attention(*xs, mxfp8=True)
    ref_x = [x.detach().float().requires_grad_() for x in xs]
    ref = kern.reference_shared_prefix_attention(*ref_x)
    grad = torch.randn_like(out)
    grads = torch.autograd.grad(out, xs, grad)
    refs = torch.autograd.grad(ref, ref_x, grad.float())
    for a, b in zip((out, *grads), (ref, *refs), strict=True):
        assert (a.float()-b).norm()/b.norm() < .10
    assert len(records) == 4
    for _, ptx in records:
        assert "kind::mxf8f6f4.block_scale" in ptx
