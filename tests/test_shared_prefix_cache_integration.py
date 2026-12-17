"""Real cache arenas/native full layer; CPU reference replaces CUDA math only."""
import copy
from types import SimpleNamespace

import pytest
import torch

from guipilot.models import qwen3_5_moe_local as local
from guipilot.training import qwen_streaming_cache as streaming
from guipilot.training.cpu_cache_bank import CacheBoundaryId, CpuCacheBank, LayerCacheSpec
from guipilot.training.layer_cache_arena import LayerCacheArena, plan_qwen_layer_cache_layout
from guipilot.training import shared_prefix_attention as kernels
from tests.test_streaming_real_qwen_cuda import tiny_config


class _ReferenceDirect(torch.autograd.Function):
    calls = 0

    @staticmethod
    def forward(ctx, q, k, v, kp, vp, lengths, buffers, ready):
        ctx.save_for_backward(q, k, v, kp, vp, lengths)
        ctx.buffers, ctx.ready = buffers, ready
        return kernels.reference_shared_prefix_attention(q, k, v, kp, vp, valid_suffix_lengths=lengths)

    @staticmethod
    def backward(ctx, gradient):
        _ReferenceDirect.calls += 1
        *saved, lengths = ctx.saved_tensors
        with torch.enable_grad():
            values = [value.detach().requires_grad_(True) for value in saved]
            out = kernels.reference_shared_prefix_attention(*values, valid_suffix_lengths=lengths)
        gradients = torch.autograd.grad(out, values, gradient)
        for destination, value in zip(ctx.buffers, gradients[3:], strict=True):
            destination.copy_(value)
        ctx.ready()
        return *gradients[:3], None, None, None, None, None


def _fake_kernel(q, k, v, kp, vp, *, valid_suffix_lengths, prefix_grad_buffers,
                 prefix_grad_mode, prefix_grad_ready, **_kwargs):
    if prefix_grad_mode == 'direct':
        assert not kp.requires_grad and not vp.requires_grad
        return _ReferenceDirect.apply(q, k, v, kp, vp, valid_suffix_lengths,
                                      prefix_grad_buffers, prefix_grad_ready)
    return kernels.reference_shared_prefix_attention(q, k, v, kp, vp,
                                                     valid_suffix_lengths=valid_suffix_lengths)


def _cached_layer(monkeypatch, *, grad=True, batch=2):
    torch.manual_seed(102)
    config = tiny_config()
    config.layer_types = ('full_attention',)
    config.num_hidden_layers = 1
    layer = local.GuiPilotQwen3_5MoeAttention(config, 0).double()
    pk, pv = (torch.randn(3, 1, 32, dtype=torch.float64) for _ in range(2))
    bank = CpuCacheBank([LayerCacheSpec.full(0, (1, 32), dtype=torch.float64)], 16)
    boundary = CacheBoundaryId(0, 3, 0, 0)
    tx = bank.begin(boundary)
    tx.append_full(0, pk, pv)
    tx.publish()
    layout = plan_qwen_layer_cache_layout(config, config.layer_types, 16, {0: 0}, dtype=torch.float64)
    arena = LayerCacheArena(layout, device='cpu', pin_transfer_buffers=False)
    finished = []
    engine = SimpleNamespace(bank=bank, arena=arena, layer_types=config.layer_types,
        shared_prefix_attention_enabled=True, shared_prefix_attention_calls=0,
        manager=SimpleNamespace(finish_segment_backward=lambda _: finished.append(True)))
    call = SimpleNamespace(engine=engine, base=boundary, transaction=None, commit_row=0,
                           replay=False, initial_prefill=False)
    cache = streaming._SegmentCache(call, batch, grad)
    monkeypatch.setattr(kernels, 'shared_prefix_attention', _fake_kernel)
    return SimpleNamespace(layer=layer, pk=pk, pv=pv, bank=bank, arena=arena,
                           engine=engine, cache=cache, finished=finished)


def _legacy_flash(q, k, v, mask, *, scaling, **_kwargs):
    q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))
    prefix = k.shape[1]-q.shape[1]
    qindex = torch.arange(q.shape[1])
    kindex = torch.arange(k.shape[1])
    visible = kindex[None, :] <= prefix+qindex[:, None]
    qmask = torch.ones(q.shape[:2], dtype=torch.bool) if mask is None else mask[:, -q.shape[1]:].bool()
    kmask = torch.cat((torch.ones((q.shape[0], prefix), dtype=torch.bool), qmask), 1)
    score = (q.transpose(1, 2) @ k.repeat_interleave(q.shape[2]//k.shape[2], 2).permute(0, 2, 3, 1))*scaling
    score = score.masked_fill(~(visible[None, None] & kmask[:, None, None]), -float('inf'))
    output = (score.softmax(-1) @ v.repeat_interleave(q.shape[2]//v.shape[2], 2).transpose(1, 2)).transpose(1, 2)
    return output*qmask[:, :, None, None]


@pytest.mark.parametrize('batch', [1, 2, 8])
def test_native_layer_direct_prefix_feedback_new_kv_and_parameter_grads_match_old_path(monkeypatch, batch):
    env = _cached_layer(monkeypatch, batch=batch)
    reference = copy.deepcopy(env.layer)
    rpk, rpv = (value.clone().requires_grad_(True) for value in (env.pk, env.pv))

    class Legacy:
        def update(self, k, v, _index):
            return (torch.cat((rpk.permute(1, 0, 2)[None].expand(batch, -1, -1, -1), k), 2),
                    torch.cat((rpv.permute(1, 0, 2)[None].expand(batch, -1, -1, -1), v), 2))

    monkeypatch.setattr(local, '_flash_attention_direct', _legacy_flash)
    hidden = torch.randn(batch, 4, 64, dtype=torch.float64, requires_grad=True)
    expected_hidden = hidden.detach().clone().requires_grad_(True)
    mask = torch.arange(4)[None, :] < torch.tensor([4-i % 3 for i in range(batch)])[:, None]
    rope = (torch.ones(1, 4, 32, dtype=torch.float64), torch.zeros(1, 4, 32, dtype=torch.float64))
    try:
        # Calling the old cache update here would materialize the B-fold prefix.
        monkeypatch.setattr(env.cache, 'update', lambda *_: pytest.fail('unexpected prefix expand/cat'))
        actual = env.layer(hidden, rope, mask, env.cache)[0]
        expected = reference(expected_hidden, rope, mask, Legacy())[0]
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
        seed = torch.randn_like(actual)
        actual.backward(seed)
        expected.backward(seed)
        lease = env.cache.leases[0]
        assert lease.gradient_seen == {'full_key', 'full_value'}
        for name, expected_grad in (('full_key', rpk.grad), ('full_value', rpv.grad)):
            assert lease.values[name].grad is lease._grad_buffers[name]
            torch.testing.assert_close(lease.values[name].grad, expected_grad, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(hidden.grad, expected_hidden.grad, rtol=1e-5, atol=1e-7)
        for p, r in zip(env.layer.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(p.grad, r.grad, rtol=1e-5, atol=1e-7)
        env.cache.finish_backward()
        assert env.finished == [True] and not env.cache.leases
        assert env.bank.gradient_bytes > 0
        assert env.engine.shared_prefix_attention_calls == 1
    finally:
        env.arena.close(force=True)


def test_no_grad_shared_forward_does_not_publish_gradients(monkeypatch):
    env = _cached_layer(monkeypatch, grad=False)
    before_bytes = env.bank.gradient_bytes
    boundary = env.cache.base
    try:
        with torch.no_grad():
            env.cache.try_shared_prefix_attention(
                torch.randn(2, 2, 4, 32, dtype=torch.float64),
                torch.randn(2, 1, 4, 32, dtype=torch.float64),
                torch.randn(2, 1, 4, 32, dtype=torch.float64),
                layer_idx=0, attention_mask=None, dropout=0, scaling=32**-.5)
        assert not env.cache.leases[0].gradient_seen
        env.cache.finish_nograd()
        assert env.bank.gradient_bytes == before_bytes
        seed = env.bank.take_output_seed(boundary, None, 0)
        assert all(torch.count_nonzero(value) == 0 for value in seed.values())
    finally:
        env.arena.close(force=True)


def test_released_lease_is_rejected_before_operator_backward_writes(monkeypatch):
    env = _cached_layer(monkeypatch)
    try:
        q = torch.randn(2, 2, 4, 32, dtype=torch.float64, requires_grad=True)
        k, v = (torch.randn(2, 1, 4, 32, dtype=torch.float64, requires_grad=True) for _ in range(2))
        out = env.cache.try_shared_prefix_attention(q, k, v, layer_idx=0,
            attention_mask=None, dropout=0, scaling=32**-.5)
        env.arena.release(env.cache.leases[0], discard_gradients=True)
        before = _ReferenceDirect.calls
        with pytest.raises(RuntimeError, match='stale|cannot receive'):
            out.sum().backward()
        assert _ReferenceDirect.calls == before
    finally:
        env.arena.close(force=True)


@pytest.mark.parametrize('mask', [torch.tensor([[0, 1, 1, 0]]), torch.ones(1, 3), torch.ones(1, 1, 4)])
def test_unsupported_padding_is_not_silently_reinterpreted(mask):
    with pytest.raises(ValueError, match='padding|length|dimensional'):
        streaming._shared_suffix_lengths(mask, 1, 4, 3, torch.device('cpu'))


def test_full_mask_and_suffix_mask_have_identical_lengths():
    suffix = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]])
    full = torch.cat((torch.ones(2, 3, dtype=torch.long), suffix), 1)
    a = streaming._shared_suffix_lengths(suffix, 2, 4, 3, torch.device('cpu'))
    b = streaming._shared_suffix_lengths(full, 2, 4, 3, torch.device('cpu'))
    assert torch.equal(a, b) and a.tolist() == [2, 4]
