"""Small cache arena metadata, autograd and transfer lifetime oracles."""
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import threading
import gc
import weakref

import pytest
import torch

from guipilot.training.layer_cache_arena import (
    CacheArenaBackpressure, LayerCacheArena, LayerCacheTensorSpec,
    plan_layer_cache_layout, plan_qwen_layer_cache_layout,
)


def layout():
    full = (LayerCacheTensorSpec("full_key", torch.float64, (8, 1, 2), 0),
            LayerCacheTensorSpec("full_value", torch.float64, (8, 1, 2), 0))
    linear = (LayerCacheTensorSpec("linear_conv", torch.float32, (1, 6, 4)),
              LayerCacheTensorSpec("linear_recurrent", torch.float64, (1, 1, 2, 2)))
    return plan_layer_cache_layout({0: full, 1: linear, 2: full}, {0: 0, 1: 1, 2: 0})


def full_values(length=3):
    return {"full_key": torch.full((length, 1, 2), 2.0, dtype=torch.float64),
            "full_value": torch.full((length, 1, 2), 3.0, dtype=torch.float64)}


def linear_values():
    return {"linear_conv": torch.ones((1, 6, 4), dtype=torch.float32),
            "linear_recurrent": torch.ones((1, 1, 2, 2), dtype=torch.float64)}


def load(arena, layer=0, values=None, **kwargs):
    return arena.load_layer(layer, full_values() if values is None else values,
                            parameter_version=7, segment_id=3, boundary_id="C100", **kwargs)


class DelayedEvent:
    def __init__(self, failures=0):
        self.completed = False
        self.failures = failures
        self.wait_count = 0

    def is_complete(self):
        return self.completed

    def wait(self):
        self.wait_count += 1
        if self.wait_count <= self.failures:
            raise RuntimeError("injected event wait failure")
        self.completed = True


def test_real_qwen_metadata_mixed_R4_is_not_four_full_plus_four_linear_slots():
    config = SimpleNamespace(num_key_value_heads=4, head_dim=256,
        linear_num_key_heads=16, linear_num_value_heads=48,
        linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4)
    types = ("linear_attention", "linear_attention", "linear_attention", "full_attention")*16
    planned = plan_qwen_layer_cache_layout(config, types, 8192, {layer: layer%4 for layer in range(64)})
    assert planned.slot_count == 4
    assert planned.arena_bytes/2**20 == 41.234375
    assert 2*planned.arena_bytes/2**20 == 82.46875
    assert planned.layers[0].tensors[0].spec.max_shape == (1, 10240, 4)
    assert planned.layers[0].tensors[1].spec.dtype == torch.float32
    assert planned.layers[3].tensors[0].spec.max_shape == (8192, 4, 256)
    assert planned.layers[3].tensors[0].spec.dtype == torch.bfloat16


def test_only_two_nonempty_device_allocations_and_alignment(monkeypatch):
    planned = layout()
    original = torch.empty
    allocations = []
    def count(*args, **kwargs):
        if kwargs.get("device") == torch.device("cpu") and kwargs.get("dtype") == torch.uint8:
            allocations.append(args[0])
        return original(*args, **kwargs)
    monkeypatch.setattr(torch, "empty", count)
    arena = LayerCacheArena(planned, device="cpu")
    lease = load(arena)
    assert allocations == [planned.arena_bytes, planned.arena_bytes]
    assert arena.allocated_bytes == 2*planned.arena_bytes
    for layer in planned.layers.values():
        for tensor in layer.tensors:
            size = torch.empty((), dtype=tensor.spec.dtype).element_size()
            assert (planned.slot_offsets_bytes[layer.home_slot]+tensor.offset_bytes)%size == 0
    assert lease.values["full_key"].shape == (3, 1, 2)
    assert lease.values["full_key"].untyped_storage().data_ptr() == arena.value_arena.data_ptr()
    assert lease.grad_buffers["full_key"].untyped_storage().data_ptr() == arena.grad_arena.data_ptr()
    assert arena.value_arena.data_ptr() != arena.grad_arena.data_ptr()
    arena.release(lease, discard_gradients=True)
    arena.close()


def test_independent_roots_protect_saved_versions_across_fields_homes_and_grad_zero():
    arena = LayerCacheArena(layout(), device="cpu")
    lease = load(arena)
    key, value = lease.values["full_key"], lease.values["full_value"]
    versions = (key._version, value._version)
    loss = key.square().sum()+value.square().sum()
    for gradient in lease.grad_buffers.values():
        gradient.zero_()
    other = load(arena, 1, linear_values(), requires_grad=False)
    assert (key._version, value._version) == versions
    loss.backward()
    assert key.grad is lease.grad_buffers["full_key"]
    assert value.grad is lease.grad_buffers["full_value"]
    transfer = arena.offload_gradients(lease)
    transfer.wait()
    torch.testing.assert_close(transfer.cpu_tensors["full_key"], torch.full_like(key, 4))
    torch.testing.assert_close(transfer.cpu_tensors["full_value"], torch.full_like(value, 6))
    arena.release(lease)
    arena.release(other)
    arena.close()


@pytest.mark.parametrize("accumulate", [True, False])
def test_new_cpu_output_is_fully_written_including_unused_cotangents(monkeypatch, accumulate):
    arena = LayerCacheArena(layout(), device="cpu")
    lease = load(arena)
    lease.values["full_key"].sum().backward()
    empty = torch.empty_like
    calls = []
    def poisoned(*a, **kw):
        calls.append(1)
        return empty(*a, **kw).fill_(float("nan"))
    with monkeypatch.context() as m:
        m.setattr(torch, "empty_like", poisoned)
        grads = arena.offload_gradients(lease, accumulate=accumulate, require_all=False).wait()
    assert len(calls) == 2
    assert torch.all(grads["full_key"] == 1)
    assert torch.all(grads["full_value"] == 0)
    arena.release(lease)
    arena.close()


def test_preallocated_zero_grad_does_not_hide_a_missing_cutset_gradient():
    arena = LayerCacheArena(layout(), device="cpu")
    lease = load(arena)
    lease.values["full_key"].sum().backward()
    assert lease.values["full_value"].grad is not None
    with pytest.raises(RuntimeError, match="received no gradient.*full_value"):
        arena.offload_gradients(lease)
    with pytest.raises(RuntimeError, match="offload cache gradients"):
        arena.release(lease)
    arena.release(lease, discard_gradients=True)
    arena.close()


def test_grad_none_can_be_rebound_without_another_device_allocation():
    arena = LayerCacheArena(layout(), device="cpu")
    lease = load(arena)
    pointers = {name: gradient.data_ptr() for name, gradient in lease.grad_buffers.items()}
    for value in lease.values.values():
        value.grad = None
    arena.restore_grad_bindings(lease, zero=True)
    sum(value.sum() for value in lease.values.values()).backward()
    assert {name: value.grad.data_ptr() for name, value in lease.values.items()} == pointers
    result = arena.offload_gradients(lease).wait()
    for tensor in result.values():
        torch.testing.assert_close(tensor, torch.ones_like(tensor))
    arena.release(lease)
    arena.close()


def test_cache_and_parameter_gradients_equal_fully_resident_reference():
    sources = full_values()
    reference = {name: value.clone().requires_grad_() for name, value in sources.items()}
    theta = torch.tensor([[.7, .2], [-.1, .8]], dtype=torch.float64, requires_grad=True)
    reference_theta = theta.detach().clone().requires_grad_()
    arena = LayerCacheArena(layout(), device="cpu")
    lease = load(arena, values=sources)
    actual = ((lease.values["full_key"].reshape(-1, 2)@theta)*lease.values["full_value"].reshape(-1, 2)).square().mean()
    expected = ((reference["full_key"].reshape(-1, 2)@reference_theta)*reference["full_value"].reshape(-1, 2)).square().mean()
    actual.backward()
    expected.backward()
    gradients = arena.offload_gradients(lease).wait()
    torch.testing.assert_close(theta.grad, reference_theta.grad)
    for name in reference:
        torch.testing.assert_close(gradients[name], reference[name].grad)
    arena.release(lease)
    arena.close()


def test_pending_gradient_transfer_and_compute_event_prevent_reuse_and_old_generation_release():
    arena = LayerCacheArena(layout(), device="cpu")
    lease = load(arena)
    sum(value.sum() for value in lease.values.values()).backward()
    target = {name: torch.ones_like(gradient) for name, gradient in lease.grad_buffers.items()}
    transfer = arena.offload_gradients(lease, target, accumulate=True)
    dma, compute = DelayedEvent(), DelayedEvent()
    transfer.event = dma
    arena.release(lease, compute_event=compute)
    with pytest.raises(CacheArenaBackpressure):
        load(arena, 2)
    assert all(torch.equal(value, torch.ones_like(value)) for value in target.values())
    compute.completed = True
    with pytest.raises(CacheArenaBackpressure):
        load(arena, 2)
    dma.completed = True
    replacement = load(arena, 2, requires_grad=False)
    assert replacement.identity.generation == lease.identity.generation+1
    transfer.wait()
    transfer.wait()
    assert all(torch.equal(value, torch.full_like(value, 2)) for value in target.values())
    with pytest.raises(RuntimeError, match="stale"):
        arena.release(lease, discard_gradients=True)
    assert arena._leases[0] is replacement
    arena.release(replacement)
    arena.close()


def test_failed_event_quarantines_home_and_close_retains_arenas_until_success():
    arena = LayerCacheArena(layout(), device="cpu")
    lease = load(arena, requires_grad=False)
    failed = DelayedEvent(failures=2)
    pointers = (arena.value_arena.data_ptr(), arena.grad_arena.data_ptr())
    arena.release(lease, compute_event=failed)
    with pytest.raises(RuntimeError, match="event wait failure"):
        load(arena, 2, block=True)
    with pytest.raises(CacheArenaBackpressure):
        load(arena, 2)
    with pytest.raises(RuntimeError, match="event wait failure"):
        arena.close()
    assert (arena.value_arena.data_ptr(), arena.grad_arena.data_ptr()) == pointers
    arena.close()
    assert arena.value_arena is None and arena.grad_arena is None


def test_concurrent_loads_never_publish_two_leases_at_the_same_home():
    arena = LayerCacheArena(layout(), device="cpu")
    barrier = threading.Barrier(2)
    def attempt(layer):
        barrier.wait()
        try:
            return load(arena, layer, requires_grad=False)
        except CacheArenaBackpressure:
            return None
    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(attempt, (0, 2)))
    leases = [lease for lease in results if lease is not None]
    assert len(leases) == 1
    arena.release(leases[0])
    arena.close()


def test_transfer_cpu_accumulation_finalizes_exactly_once_with_concurrent_waiters():
    arena = LayerCacheArena(layout(), device="cpu")
    lease = load(arena)
    sum(value.sum() for value in lease.values.values()).backward()
    target = {name: torch.ones_like(value) for name, value in lease.grad_buffers.items()}
    transfer = arena.offload_gradients(lease, target, accumulate=True)
    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(lambda _index: transfer.wait(), range(8)))
    assert all(torch.equal(value, torch.full_like(value, 2)) for value in target.values())
    arena.release(lease)
    arena.close()


def test_successful_transfer_and_lease_drop_pinned_style_grad_refs_without_cyclic_gc():
    def completed():
        arena = LayerCacheArena(layout(), device="cpu")
        lease = load(arena)
        sum(value.sum() for value in lease.values.values()).backward()
        transfer = arena.offload_gradients(lease)
        references = (weakref.ref(lease), weakref.ref(transfer),
                      weakref.ref(transfer.cpu_tensors["full_key"]))
        transfer.wait()
        assert transfer._finalize is None and transfer._failure is None
        assert transfer._keepalive == ()
        arena.release(lease)
        assert lease.gradient_transfer is None
        arena.close()
        return references
    previously_enabled = gc.isenabled()
    gc.disable()
    try:
        references = completed()
        assert all(reference() is None for reference in references)
    finally:
        if previously_enabled:
            gc.enable()


def test_pending_gradient_dma_keeps_callbacks_and_payload_until_completion():
    arena = LayerCacheArena(layout(), device="cpu")
    lease = load(arena)
    sum(value.sum() for value in lease.values.values()).backward()
    transfer = arena.offload_gradients(lease)
    pending = DelayedEvent()
    transfer.event = pending
    arena.release(lease)
    assert transfer._keepalive and transfer._failure is not None and transfer._finalize is not None
    with pytest.raises(RuntimeError, match="pending gradient DMA"):
        arena._retire(lease)
    assert arena._leases[0] is lease
    pending.completed = True
    transfer.wait()
    assert arena._try_retire(lease, block=True)
    assert transfer._keepalive == () and transfer._failure is None and transfer._finalize is None
    arena.close()


def test_failed_h2d_submission_and_failed_cleanup_keep_both_arenas_quarantined(monkeypatch):
    arena = LayerCacheArena(layout(), device="cpu")
    arena.device = torch.device("cuda")
    class FailedStream:
        def __init__(self):
            self.waits = 0
        def synchronize(self):
            self.waits += 1
            if self.waits <= 2:
                raise RuntimeError("fake H2D synchronization failure")
    class FailedRecord:
        def record(self, _stream):
            raise RuntimeError("primary cache event failure")
    stream = FailedStream()
    arena._h2d_stream = stream
    original_empty = torch.empty
    def cpu_empty(*args, **kwargs):
        if kwargs.get("device") == torch.device("cuda"):
            assert args[0] == 0  # Only typed wrappers, never another payload.
            kwargs["device"] = "cpu"
        return original_empty(*args, **kwargs)
    monkeypatch.setattr(torch, "empty", cpu_empty)
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", FailedRecord)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)
    pointers = (arena.value_arena.data_ptr(), arena.grad_arena.data_ptr())
    with pytest.raises(RuntimeError, match="primary cache event failure") as caught:
        load(arena, requires_grad=False)
    assert any("home quarantined" in note for note in caught.value.__notes__)
    assert arena._leases[0].quarantined
    with pytest.raises(CacheArenaBackpressure):
        load(arena, 2, requires_grad=False)
    with pytest.raises(RuntimeError, match="H2D synchronization failure"):
        arena.close()
    assert (arena.value_arena.data_ptr(), arena.grad_arena.data_ptr()) == pointers
    arena.close()
    assert stream.waits == 3 and arena.value_arena is None and arena.grad_arena is None


@pytest.mark.parametrize("bad", [
    {"full_key": torch.zeros((9, 1, 2), dtype=torch.float64), "full_value": torch.zeros((9, 1, 2), dtype=torch.float64)},
    {"full_key": torch.zeros((3, 1, 2), dtype=torch.float32), "full_value": torch.zeros((3, 1, 2), dtype=torch.float64)},
    {"full_key": torch.zeros((3, 1, 2), dtype=torch.float64), "full_value": torch.zeros((4, 1, 2), dtype=torch.float64)},
    {"full_key": torch.zeros((3, 1, 2), dtype=torch.float64)},
])
def test_bad_bank_mapping_is_rejected_before_any_home_is_acquired(bad):
    arena = LayerCacheArena(layout(), device="cpu")
    with pytest.raises(ValueError):
        load(arena, values=bad)
    assert arena._leases == [None, None]
    arena.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="tiny real CUDA cache transfer oracle")
def test_cuda_grad_dma_prevents_home_reuse_and_matches_reference(record_property):
    arena = LayerCacheArena(layout(), device="cuda")
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    sources = {name: value.pin_memory() for name, value in full_values().items()}
    lease = load(arena, values=sources)
    arena.wait_ready(lease)
    values = lease.values
    loss = sum(value.square().sum() for value in values.values())
    loss.backward()
    torch.cuda._sleep(100_000_000)
    transfer = arena.offload_gradients(lease)
    arena.release(lease)
    with pytest.raises(CacheArenaBackpressure):
        load(arena, 2, requires_grad=False)
    result = transfer.wait()
    for name, value in result.items():
        torch.testing.assert_close(value, 2*sources[name])
    second = load(arena, 2, requires_grad=False, block=True)
    arena.wait_ready(second)
    arena.release(second)
    record_property("arena_payload_bytes", arena.allocated_bytes)
    record_property("peak_torch_allocated_delta_bytes", torch.cuda.max_memory_allocated()-baseline)
    arena.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="tiny real CUDA H2D lifetime oracle")
def test_cuda_pending_h2d_keeps_lease_and_source_alive_until_completion():
    arena = LayerCacheArena(layout(), device="cuda")
    arena._h2d_stream = torch.cuda.Stream()
    with torch.cuda.stream(arena._h2d_stream):
        torch.cuda._sleep(100_000_000)
    sources = {name: value.pin_memory() for name, value in full_values().items()}
    lease = load(arena, values=sources, requires_grad=False)
    arena.release(lease)
    with pytest.raises(CacheArenaBackpressure):
        load(arena, 2, requires_grad=False)
    assert lease._source_keepalive
    second = load(arena, 2, requires_grad=False, block=True)
    arena.wait_ready(second)
    arena.release(second)
    arena.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="tiny mixed precision CUDA cache oracle")
def test_cuda_linear_conv_bf16_and_recurrent_fp32_keep_distinct_dtypes_and_grad_bindings():
    planned = plan_layer_cache_layout({0: (
        LayerCacheTensorSpec("linear_conv", torch.bfloat16, (1, 3, 4)),
        LayerCacheTensorSpec("linear_recurrent", torch.float32, (1, 1, 2, 2)),
    )}, {0: 0})
    arena = LayerCacheArena(planned, device="cuda")
    sources = {"linear_conv": torch.ones((1, 3, 4), dtype=torch.bfloat16),
               "linear_recurrent": torch.ones((1, 1, 2, 2), dtype=torch.float32)}
    lease = load(arena, values=sources)
    arena.wait_ready(lease)
    sum(value.float().square().sum() for value in lease.values.values()).backward()
    for name, value in lease.values.items():
        assert value.grad is lease.grad_buffers[name]
        assert value.dtype == value.grad.dtype == sources[name].dtype
    result = arena.offload_gradients(lease).wait()
    for name, tensor in result.items():
        assert tensor.dtype == sources[name].dtype
        torch.testing.assert_close(tensor, 2*sources[name])
    arena.release(lease)
    arena.close()
