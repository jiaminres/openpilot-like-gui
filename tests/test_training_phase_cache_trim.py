"""Phase trims free cached blocks, never the live numerical state."""
from contextlib import nullcontext

import pytest
import torch

from guipilot.training import qwen_lora_resident_training as core


def test_cpu_phase_trim_never_initializes_cuda(monkeypatch):
    def forbidden():
        raise AssertionError('CPU must not query or initialize CUDA')
    monkeypatch.setattr(torch.cuda, 'is_initialized', forbidden)
    assert core.release_idle_training_phase_cache(torch.device('cpu')) == {}


def test_uncertain_capture_query_skips_free_but_allocator_failures_propagate(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device', lambda _: nullcontext())
    def uncertain():
        raise RuntimeError('capture state unavailable')
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', uncertain)
    def forbidden():
        raise AssertionError('must not free under uncertain graph state')
    monkeypatch.setattr(torch.cuda, 'empty_cache', forbidden)
    assert core.release_idle_training_phase_cache(torch.device('cuda')) == {'skipped_capture_query': True}
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda _: 100)
    monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda _: 1000)
    def failed_free():
        raise RuntimeError('injected allocator failure')
    monkeypatch.setattr(torch.cuda, 'empty_cache', failed_free)
    with pytest.raises(RuntimeError, match='injected allocator failure'):
        core.release_idle_training_phase_cache(torch.device('cuda'), minimum_idle_bytes=1)


@pytest.mark.parametrize('reserved,allocated,expected', [(20,10,False),(30,29.5,False),(30,16,True)])
def test_private_checkpoint_only_trims_under_device_reservation_pressure(monkeypatch, reserved, allocated, expected):
    from types import SimpleNamespace
    from guipilot.training.qwen_streaming_cache import StreamingCacheRuntime
    gib = 1024**3
    called = []
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: True)
    monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda _: int(reserved*gib))
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda _: int(allocated*gib))
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(total_memory=32*gib))
    def trim(device, *, minimum_idle_bytes):
        called.append(device)
        assert minimum_idle_bytes == gib
        return {'applied':True,'reserved_after':18*gib,'released_bytes':int((reserved-18)*gib)}
    monkeypatch.setattr(core, 'release_idle_training_phase_cache', trim)
    engine = SimpleNamespace(device=torch.device('cuda'),private_checkpoint_idle_trims={})
    StreamingCacheRuntime._trim_private_checkpoint_scratch(engine, 'forward')
    assert bool(called) == expected
    if expected:
        assert engine.private_checkpoint_idle_trims['forward']['requests'] == 1
        assert engine.private_checkpoint_idle_trims['forward']['released_sum_bytes'] == 12*gib
    else:
        assert not engine.private_checkpoint_idle_trims


@pytest.mark.parametrize('capturing,gap,expected_calls', [(True,1000,0),(False,10,0),(False,100,1),(False,1000,1)])
def test_trim_trigger_is_not_a_promise_to_release_split_or_live_blocks(monkeypatch, capturing, gap, expected_calls):
    calls = []
    reserved = [2000+gap]
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device', lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: capturing)
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda _: 2000)
    monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda _: reserved[0])
    def trim():
        calls.append(True)
        reserved[0] -= 100  # The rest could be split/event-pending blocks.
    monkeypatch.setattr(torch.cuda, 'empty_cache', trim)
    result = core.release_idle_training_phase_cache(torch.device('cuda'), minimum_idle_bytes=100)
    assert len(calls) == expected_calls
    if capturing:
        assert result == {'skipped_cuda_graph': True}
    else:
        assert result['released_bytes'] == 100*expected_calls
        assert result['allocated_before'] == 2000


@pytest.mark.skipif(not torch.cuda.is_available(), reason='actual allocator lifetime needs CUDA')
def test_cuda_phase_trim_preserves_active_parameter_gradient_and_aliases():
    x = torch.arange(4096, dtype=torch.float32, device='cuda').requires_grad_()
    x.grad = torch.ones_like(x)
    alias = x.detach().view(32,128)
    pointers = (x.data_ptr(), x.grad.data_ptr(), alias.data_ptr())
    temp = torch.empty(256*1024*1024, dtype=torch.uint8, device='cuda')
    del temp
    torch.cuda.synchronize()
    result = core.release_idle_training_phase_cache(torch.device('cuda'), minimum_idle_bytes=1)
    assert result['reserved_after'] <= result['reserved_before']
    assert pointers == (x.data_ptr(), x.grad.data_ptr(), alias.data_ptr())
    assert torch.equal(alias.flatten(), x.detach())
    x.square().sum().backward()
    assert x.grad.data_ptr() == pointers[1]
    torch.testing.assert_close(x.grad, 1+2*x.detach())


@pytest.mark.skipif(not torch.cuda.is_available(), reason='actual checkpoint graph needs CUDA')
def test_cuda_visual_checkpoint_saved_inputs_and_gradients_match_untrimmed():
    import copy
    from torch.utils.checkpoint import checkpoint
    torch.manual_seed(23)
    reference = torch.nn.Sequential(torch.nn.Linear(64,128),torch.nn.SiLU(),torch.nn.Linear(128,32)).cuda()
    tested = copy.deepcopy(reference)
    x = torch.randn((40,64),device='cuda',requires_grad=True)
    y = x.detach().clone().requires_grad_()
    reference(x).square().mean().backward()
    hidden = checkpoint(tested[:2], y, use_reentrant=False)
    pointer = hidden.data_ptr()
    core.release_idle_training_phase_cache(torch.device('cuda'), minimum_idle_bytes=1)
    assert hidden.data_ptr() == pointer
    checkpoint(tested[2:], hidden, use_reentrant=False).square().mean().backward()
    torch.testing.assert_close(y.grad, x.grad)
    for actual, expected in zip(tested.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, expected.grad)
