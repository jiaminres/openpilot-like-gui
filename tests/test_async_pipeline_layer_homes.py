"""Variable-size independent layer homes; every test is CPU-only."""
from types import SimpleNamespace
from contextlib import nullcontext
import copy

import pytest
import torch
from torch import nn

import guipilot.training.async_pipeline as pipeline
from guipilot.training.parameter_store import CpuMasterParameterStore


class VariableLayerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([
            nn.Linear(2, 2, bias=False), nn.Linear(4, 2, bias=False),
            nn.Linear(2, 2, bias=False),
        ])
        self.requires_grad_(False)


class FakeCudaEvent:
    def __init__(self):
        self.completed = False
        self.wait_count = 0

    def query(self):
        return self.completed

    def synchronize(self):
        self.wait_count += 1
        self.completed = True


class CountingEvent:
    def __init__(self):
        self.wait_count = 0

    def wait(self):
        self.wait_count += 1


def layer_fixture():
    source, target = VariableLayerModel(), VariableLayerModel()
    with torch.no_grad():
        for index, layer in enumerate(source.model.language_model.layers):
            layer.weight.fill_(index + 2)
    # Explicitly small buckets work with the generic store too; the middle
    # tensor is indivisible and therefore has its exact 32-byte payload.
    store = CpuMasterParameterStore.from_model(source, dtype=torch.float32, bucket_max_bytes=16)
    buckets = tuple(store.bucket_indices_for_layers([index])[0] for index in range(3))
    assert len(set(buckets)) == 3
    homes = {buckets[0]: 1, buckets[1]: 0, buckets[2]: 1}
    pool = pipeline.LayerParameterTransferPool(
        target, bucket_slot_count=2, slot_capacities_bytes=(32, 16),
        bucket_home_slots=homes, device="cpu")
    return store, target, buckets, pool


def test_variable_homes_allocate_exact_sum_not_r_times_maximum():
    pool = pipeline.LayerParameterTransferPool(
        VariableLayerModel(), bucket_slot_count=2,
        slot_capacities_bytes=(32, 16), bucket_home_slots={}, device="cpu")
    assert pool.slot_capacities_bytes == (32, 16)
    assert [storage.numel() for storage in pool._slot_storage] == [32, 16]
    assert sum(storage.numel() for storage in pool._slot_storage) == 48 < 2*32
    assert pool._staging_offsets == (0, 32)
    assert pool._slot_storage[0].untyped_storage().data_ptr() != pool._slot_storage[1].untyped_storage().data_ptr()
    pool.close()


@pytest.mark.parametrize("block", [False, True])
def test_busy_home_backpressures_without_borrowing_or_releasing_active_layer(block):
    store, target, buckets, pool = layer_fixture()
    first = pool.load_bucket(store, bucket_index=buckets[0])
    original = target.model.language_model.layers[2].weight
    storage_ids = tuple(storage.data_ptr() for storage in pool._slot_storage)
    assert first.slot_id == 1
    assert pool.free_parameter_slots == 1
    assert not pool.is_bucket_home_available(buckets[2])
    with pytest.raises(pipeline.ParameterStagingBackpressure, match="home slot 1 is busy"):
        pool.load_bucket(store, bucket_index=buckets[2], block=block)
    assert pool.slot_pool.slot(1).bucket_index == buckets[0]
    assert pool.slot_pool.slot(1).status == pipeline.LayerSlotStatus.READY
    assert pool.free_parameter_slots == 1
    assert set(pool._slot_specs) == {1}
    assert target.model.language_model.layers[2].weight is original
    assert tuple(storage.data_ptr() for storage in pool._slot_storage) == storage_ids
    event = CountingEvent()
    pool.release_loaded_slot(first.slot_id, reuse_ready_event=event)
    replacement = pool.load_bucket(store, bucket_index=buckets[2])
    assert replacement.slot_id == 1 and event.wait_count == 1
    torch.testing.assert_close(target.model.language_model.layers[2].weight, torch.full((2, 2), 4.0))
    pool.release_loaded_slot(replacement.slot_id)
    pool.close()


def test_home_capacity_is_checked_before_acquiring_and_never_borrows_large_slot():
    store, target, buckets, original_pool = layer_fixture()
    original_pool.close()
    pool = pipeline.LayerParameterTransferPool(
        target, bucket_slot_count=2, slot_capacities_bytes=(32, 16),
        bucket_home_slots={buckets[1]: 1}, device="cpu")
    original = target.model.language_model.layers[1].weight
    with pytest.raises(RuntimeError, match="slot capacity exceeded.*capacity=16"):
        pool.load_bucket(store, bucket_index=buckets[1])
    assert pool.free_parameter_slots == 2
    assert target.model.language_model.layers[1].weight is original
    with pytest.raises(ValueError, match="No parameter home configured"):
        pool.load_bucket(store, bucket_index=buckets[0])
    assert pool.free_parameter_slots == 2
    pool.close()


def test_copying_and_reusing_another_home_preserves_saved_weight_versions_and_gradient(monkeypatch):
    store, target, buckets, pool = layer_fixture()
    pointers = tuple(storage.data_ptr() for storage in pool._slot_storage)
    first = pool.load_bucket(store, bucket_index=buckets[0])
    parameter = target.model.language_model.layers[0].weight
    input_value = torch.ones((1, 2), requires_grad=True)
    output = target.model.language_model.layers[0](input_value).sum()
    saved_version = parameter._version

    def no_new_array(*args, **kwargs):
        raise AssertionError("parameter rotation must not allocate another storage")

    with monkeypatch.context() as context:
        context.setattr(torch, "empty", no_new_array)
        second = pool.load_bucket(store, bucket_index=buckets[1])
        pool.release_loaded_slot(second.slot_id)
        second = pool.load_bucket(store, bucket_index=buckets[1])
    assert parameter._version == saved_version
    output.backward()
    torch.testing.assert_close(input_value.grad, torch.full((1, 2), 4.0))
    assert tuple(storage.data_ptr() for storage in pool._slot_storage) == pointers
    pool.release_loaded_slot(first.slot_id)
    pool.release_loaded_slot(second.slot_id)
    pool.close()


def test_variable_staging_waits_only_for_matching_home_and_keeps_other_capacity_free():
    pool = pipeline.LayerParameterTransferPool(
        VariableLayerModel(), bucket_slot_count=2, slot_capacities_bytes=(32, 16),
        bucket_home_slots={}, device="cpu")
    # Exercise only the lease/event state machine; no CUDA or pinned allocation.
    pool.staging_buffer = object()
    event = FakeCudaEvent()
    ready = pipeline.CudaReadyEvent(event)
    assert pool._acquire_staging_slot(slot_id=0, block=False) == 0
    pool._register_staging_slot(0, 0, ready)
    with pytest.raises(pipeline.ParameterStagingBackpressure, match="staging home slot 0"):
        pool._acquire_staging_slot(slot_id=0, block=False)
    assert event.wait_count == 0
    assert pool._fixed_staging_slot_pool.free_slots == 1
    assert pool._acquire_staging_slot(slot_id=1, block=False) == 1
    pool._release_staging_slot(1)
    assert pool._acquire_staging_slot(slot_id=0, block=True) == 0
    assert event.wait_count == 1
    assert not pool._active_staging_transfers
    pool._release_staging_slot(0)
    pool.close()


def test_variable_staging_old_event_cannot_free_a_new_generation_at_same_home():
    pool = pipeline.LayerParameterTransferPool(
        VariableLayerModel(), bucket_slot_count=1, slot_capacities_bytes=(16,),
        bucket_home_slots={}, device="cpu")
    pool.staging_buffer = object()
    old, new = FakeCudaEvent(), FakeCudaEvent()
    old_ready, new_ready = pipeline.CudaReadyEvent(old), pipeline.CudaReadyEvent(new)
    pool._acquire_staging_slot(slot_id=0, block=False)
    pool._register_staging_slot(0, 0, old_ready)
    old.completed = True
    pool._reclaim_completed_staging_slots()
    pool._acquire_staging_slot(slot_id=0, block=False)
    pool._register_staging_slot(0, 0, new_ready)
    pool._release_registered_staging_slot(0, 0, old_ready)
    assert pool._fixed_staging_slot_pool.free_slots == 0
    assert len(pool._active_staging_transfers) == 1
    new.completed = True
    pool._reclaim_completed_staging_slots()
    assert pool._fixed_staging_slot_pool.free_slots == 1
    pool.close()


def test_variable_staging_allocation_uses_sum_of_capacities_without_cuda(monkeypatch):
    allocations = []
    original_empty = torch.empty

    def cpu_only_empty(*args, **kwargs):
        if str(kwargs.get("device")) == "cuda":
            kwargs["device"] = "cpu"
        return original_empty(*args, **kwargs)

    def fake_pinned(capacity):
        allocations.append(capacity)
        return SimpleNamespace(capacity_bytes=capacity, storage=SimpleNamespace(is_pinned=lambda: True))

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "empty", cpu_only_empty)
    monkeypatch.setattr(pipeline, "PinnedTensorStagingBuffer", fake_pinned)
    pool = pipeline.LayerParameterTransferPool(
        VariableLayerModel(), bucket_slot_count=2, slot_capacities_bytes=(32, 16),
        bucket_home_slots={}, device="cuda")
    assert allocations == [48]
    assert [storage.numel() for storage in pool._slot_storage] == [32, 16]
    assert pool._staging_offsets == (0, 32)
    pool.close()


@pytest.mark.parametrize("kwargs", [
    {"slot_capacities_bytes": (16,)},
    {"slot_capacities_bytes": (16, 0)},
    {"slot_capacities_bytes": (16, True)},
    {"slot_capacities_bytes": (16, 32), "max_bucket_bytes": 64},
    {"slot_capacities_bytes": (16, 32), "bucket_home_slots": {0: 2}},
    {"slot_capacities_bytes": (16, 32), "bucket_home_slots": {-1: 0}},
])
def test_invalid_variable_slot_geometry_and_home_mapping_fail_before_allocation(kwargs):
    with pytest.raises(ValueError):
        pipeline.LayerParameterTransferPool(VariableLayerModel(), bucket_slot_count=2, device="cpu", **kwargs)


def test_failed_cuda_copy_and_failed_quiescence_quarantine_home_until_close_sync(monkeypatch):
    store, _target, buckets, pool = layer_fixture()

    class FailingStream:
        def __init__(self):
            self.calls = 0

        def synchronize(self):
            self.calls += 1
            if self.calls <= 2:
                raise RuntimeError("injected stream quiescence failure")

    stream = FailingStream()
    pool.device = torch.device("cuda")
    pool.h2d_stream = stream
    pool.staging_buffer = SimpleNamespace(capacity_bytes=48, storage=torch.empty(48, dtype=torch.uint8))
    pointers = tuple(storage.data_ptr() for storage in pool._slot_storage)
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: nullcontext())

    def failed_event():
        raise RuntimeError("primary event creation failure")

    monkeypatch.setattr(torch.cuda, "Event", failed_event)
    with pytest.raises(RuntimeError, match="primary event creation failure") as caught:
        pool.load_bucket(store, bucket_index=buckets[0], block=False)
    assert any("H2D stream cleanup also failed" in note for note in caught.value.__notes__)
    assert any("failed transfer cleanup also failed" in note for note in caught.value.__notes__)
    assert pool._quarantined_parameter_slots == {1}
    assert pool.slot_pool.slot(1).status == pipeline.LayerSlotStatus.H2D_PENDING
    assert pool._fixed_staging_slot_pool.free_slots == 1
    with pytest.raises(pipeline.ParameterStagingBackpressure):
        pool.load_bucket(store, bucket_index=buckets[2], block=False)
    with pytest.raises(RuntimeError, match="quarantined"):
        pool.release_loaded_slot(1, allow_h2d_pending=True)
    with pytest.raises(RuntimeError, match="stream quiescence failure"):
        pool.close()
    assert tuple(storage.data_ptr() for storage in pool._slot_storage) == pointers
    assert pool._quarantined_parameter_slots == {1}
    pool.close()
    assert stream.calls == 3 and not pool._quarantined_parameter_slots
    assert pool._slot_storage == () and pool.staging_buffer is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="tiny real CUDA event test")
def test_cuda_home_reuse_waits_for_pending_backward_and_other_home_has_independent_versions(record_property):
    store, _target, buckets, cpu_pool = layer_fixture()
    target = cpu_pool.model
    cpu_pool.close()
    compute = torch.cuda.Stream()
    # Exercise the same mm/sum/first-leaf-backward path on this exact stream
    # before measuring the pool. Cold BLAS/autograd setup can take longer on
    # the CPU than the deliberate GPU delay, leaving no pending consumer for
    # this test to exercise. Do not empty the allocator cache after warming:
    # another first allocation could synchronize the delayed stream again.
    with torch.cuda.stream(compute):
        warm_input = torch.ones((1, 2), device="cuda", requires_grad=True)
        warm_weight = torch.ones((2, 2), device="cuda")
        warm_loss = torch.nn.functional.linear(warm_input, warm_weight).sum()
        warm_loss.backward()
        torch.cuda._sleep(1)
    compute.synchronize()
    del warm_input, warm_weight, warm_loss
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    pool = pipeline.LayerParameterTransferPool(
        target, bucket_slot_count=2, slot_capacities_bytes=(32, 16),
        bucket_home_slots={buckets[0]: 1, buckets[1]: 0, buckets[2]: 1}, device="cuda")
    pointers = tuple(storage.data_ptr() for storage in pool._slot_storage)
    try:
        with torch.cuda.stream(compute):
            first = pool.load_bucket(store, bucket_index=buckets[0])
            pool.wait_ready(first)
            input_value = torch.ones((1, 2), device="cuda", requires_grad=True)
            old_weight = target.model.language_model.layers[0].weight
            saved_version = old_weight._version
            loss = target.model.language_model.layers[0](input_value).sum()
            other = pool.load_bucket(store, bucket_index=buckets[1])
            pool.wait_ready(other)
            assert old_weight._version == saved_version
            # A short deliberate delay keeps the backward consumer genuinely
            # in flight when the CPU scheduler reuses this same home.
            torch.cuda._sleep(100_000_000)
            loss.backward()
            consumed = torch.cuda.Event()
            consumed.record(compute)
            assert not consumed.query()
            pool.release_loaded_slot(first.slot_id, reuse_ready_event=pipeline.CudaReadyEvent(consumed))
            replacement = pool.load_bucket(store, bucket_index=buckets[2], block=False)
            pool.wait_ready(replacement)
            next_input = torch.ones((1, 2), device="cuda", requires_grad=True)
            target.model.language_model.layers[2](next_input).sum().backward()
        compute.synchronize()
        torch.testing.assert_close(input_value.grad, torch.full((1, 2), 4.0, device="cuda"))
        torch.testing.assert_close(next_input.grad, torch.full((1, 2), 8.0, device="cuda"))
        assert tuple(storage.data_ptr() for storage in pool._slot_storage) == pointers
        record_property("parameter_pool_bytes", 48)
        record_property("peak_torch_allocated_delta_bytes", torch.cuda.max_memory_allocated()-baseline)
        pool.release_loaded_slot(other.slot_id)
        pool.release_loaded_slot(replacement.slot_id)
    finally:
        compute.synchronize()
        for index in range(pool.bucket_slot_count):
            if pool.slot_pool.slot(index).status == pipeline.LayerSlotStatus.READY:
                pool.release_loaded_slot(index)
        pool.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="tiny real CUDA checkpoint/gradient test")
@pytest.mark.parametrize("resident_layers", [1, 2, 3])
def test_cuda_layer_homes_checkpoint_gradients_match_fully_resident_reference(resident_layers, record_property):
    from tests.test_layer_residency_execution import VariableModel, checkpointed_forward
    from guipilot.training.parameter_residency import ParameterBucketResidentManager
    from guipilot.training.qwen_lora_resident_training import (
        build_shared_parameter_transfer_pool, derive_layer_resident_schedule,
    )
    from guipilot.training.schedule import TrainingScheduleConfig

    torch.manual_seed(41)
    reference = VariableModel((8, 4, 7, 5, 9))
    target = copy.deepcopy(reference)
    names = tuple(name for name, param in reference.named_parameters() if not param.requires_grad)
    store = CpuMasterParameterStore.from_model(reference, names=names, dtype=torch.float32, bucket_by_layer=True)
    schedule = derive_layer_resident_schedule(TrainingScheduleConfig(
        num_layers=5, max_resident_layers=resident_layers, layer_types=("linear_attention",)*5), store)
    reference.to("cuda")
    target.to("cuda")
    store.evict_from_model(target, store.names)
    resident_ids = {name: id(param) for name, param in target.named_parameters() if param.requires_grad}
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    pool = build_shared_parameter_transfer_pool(target, store, resolved_schedule=schedule, target_device=torch.device("cuda"))
    manager = ParameterBucketResidentManager(target, schedule, store, device="cuda", parameter_transfer_pool=pool)
    pointers = tuple(storage.data_ptr() for storage in pool._slot_storage)
    compute = torch.cuda.Stream()
    compute.wait_stream(torch.cuda.current_stream())
    try:
        with torch.cuda.stream(compute):
            for _window in range(2):
                reference.zero_grad(set_to_none=True)
                target.zero_grad(set_to_none=True)
                first = torch.randn(2, 4, device="cuda", requires_grad=True)
                second = first.detach().clone().requires_grad_()
                expected = reference(first)
                actual = checkpointed_forward(target, manager, second)
                torch.testing.assert_close(actual, expected)
                expected.square().mean().backward()
                actual.square().mean().backward()
                torch.testing.assert_close(second.grad, first.grad)
                for (name, actual_param), (_, expected_param) in zip(target.named_parameters(), reference.named_parameters(), strict=True):
                    if "adapter" in name:
                        torch.testing.assert_close(actual_param.grad, expected_param.grad)
                assert pool.free_parameter_slots == len(pool.slot_capacities_bytes)
                assert manager.submitted_bucket_indices == ()
                assert tuple(storage.data_ptr() for storage in pool._slot_storage) == pointers
                assert {name: id(param) for name, param in target.named_parameters() if param.requires_grad} == resident_ids
        compute.synchronize()
        record_property("parameter_pool_bytes", sum(pool.slot_capacities_bytes))
        record_property("peak_torch_allocated_delta_bytes", torch.cuda.max_memory_allocated()-baseline)
    finally:
        compute.synchronize()
        manager.close()
        pool.close()
