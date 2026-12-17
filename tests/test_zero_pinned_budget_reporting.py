"""Read-only zero-budget reporting: CPU payloads, never a pin/unpin request."""
from dataclasses import dataclass
import logging
from types import SimpleNamespace

import pytest
import torch

from guipilot.training import qwen_lora_resident_training as core
from guipilot.training.parameter_store import CpuMasterParameterStore, ParameterPinningPlan, ParameterSpec


class FakeStore:
    def __init__(self, tensors):
        self.tensors = tensors
        self.names = tuple(tensors)

    def tensor(self, name):
        return self.tensors[name]

    def plan_pinning_by_budget(self, *_args, **_kwargs):
        pytest.fail("zero budget must not plan or request additional pinning")

    def pin_by_plan(self, *_args, **_kwargs):
        pytest.fail("zero budget must not pin or unpin existing storage")


@dataclass(frozen=True)
class TensorMetadata:
    elements: int
    width: int
    pinned: bool

    def numel(self):
        return self.elements

    def element_size(self):
        return self.width

    def is_pinned(self):
        return self.pinned


@pytest.fixture(autouse=True)
def forbid_pinning_and_cuda(monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("reporting must not allocate pinned storage or initialize CUDA")

    monkeypatch.setattr(torch.Tensor, "pin_memory", forbidden)
    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)


@pytest.fixture(autouse=True)
def isolate_core_log_routing(monkeypatch, caplog):
    # CLI logging setup intentionally disables propagation and installs stdout
    # handlers on the production logger. These assertions must not depend on
    # whichever CLI test ran first, or reconfigure production routing to pass.
    logger = logging.getLogger(f"{__name__}.isolated")
    saved = (logger.level, logger.disabled, logger.propagate, tuple(logger.handlers), tuple(logger.filters))
    logger.handlers[:] = [caplog.handler]
    logger.filters[:] = []
    logger.disabled = False
    logger.propagate = False
    logger.setLevel(logging.INFO)
    monkeypatch.setattr(core, "LOG", logger)
    try:
        yield
    finally:
        level, disabled, propagate, handlers, filters = saved
        logger.handlers[:] = handlers
        logger.filters[:] = filters
        logger.disabled = disabled
        logger.propagate = propagate
        logger.setLevel(level)


def report_zero(store, caplog):
    with caplog.at_level(logging.INFO, logger=core.LOG.name):
        result = core.apply_pinned_host_parameter_plan(
            store, resolved_schedule=SimpleNamespace(num_layers=64), pinned_backbone_budget_bytes=0)
    assert result is None
    return next(record for record in reversed(caplog.records) if record.msg.startswith("冻结参数锁页结果"))


def test_zero_budget_reports_actual_mixed_dtype_cpu_payload_without_changes(caplog):
    tensors = {
        "bf16": torch.arange(7, dtype=torch.bfloat16),
        "fp32": torch.arange(11, dtype=torch.float32),
        "fp64": torch.arange(3, dtype=torch.float64),
    }
    store = FakeStore(tensors)
    expected_bytes = 7 * 2 + 11 * 4 + 3 * 8
    before = {name: (id(value), value.data_ptr(), value.clone()) for name, value in tensors.items()}
    record = report_zero(store, caplog)
    assert record.args == (0, 0, expected_bytes / 1024**3, 3)
    for name, value in tensors.items():
        assert id(value) == before[name][0] and value.data_ptr() == before[name][1]
        assert torch.equal(value, before[name][2]) and not value.is_pinned()


def test_zero_budget_keeps_and_counts_preexisting_pinned_payload(caplog):
    # Metadata simulates already-pinned CPU storage without requesting a CUDA
    # driver, hardware pinning, or multi-GiB allocation in this CPU-only test.
    store = FakeStore({
        "existing_pinned": TensorMetadata(1024**3, 2, True),
        "pageable_bf16": TensorMetadata(1024**3, 2, False),
        "pageable_fp32": TensorMetadata(1024**3 // 4, 4, False),
    })
    record = report_zero(store, caplog)
    assert record.args == (2, 1, 3, 2)
    assert "已锁页：2.000 GiB（1 个张量）| 未锁页：3.000 GiB（2 个张量）" in record.getMessage()


def test_zero_budget_reports_large_pageable_backbone_not_zero_GiB(caplog):
    per_tensor_elements = round(45.36 * 1024**3 / (848 * 2))
    store = FakeStore({str(index): TensorMetadata(per_tensor_elements, 2, False) for index in range(848)})
    record = report_zero(store, caplog)
    assert record.args == (0, 0, 848 * per_tensor_elements * 2 / 1024**3, 848)
    assert "未锁页：45.360 GiB（848 个张量）" in record.getMessage()


def test_zero_budget_empty_store_reports_zero_without_pinning(caplog):
    assert report_zero(FakeStore({}), caplog).args == (0, 0, 0, 0)


def test_real_bucket_store_zero_budget_counts_visible_payload_and_preserves_storage(monkeypatch, caplog):
    tensors = {"one": torch.arange(5, dtype=torch.bfloat16), "two": torch.arange(3, dtype=torch.float32)}
    specs = {name: ParameterSpec(name, tuple(value.shape), value.dtype, value.numel(), None, False)
             for name, value in tensors.items()}
    store = CpuMasterParameterStore(tensors, specs)
    before = {name: (store.tensor(name).data_ptr(), store.tensor(name).clone()) for name in store.names}
    monkeypatch.setattr(store, "plan_pinning_by_budget", lambda *_a, **_k: pytest.fail("zero budget planned pinning"))
    monkeypatch.setattr(store, "pin_by_plan", lambda *_a, **_k: pytest.fail("zero budget requested pinning"))
    assert report_zero(store, caplog).args == (0, 0, (5 * 2 + 3 * 4) / 1024**3, 2)
    for name in store.names:
        assert store.tensor(name).data_ptr() == before[name][0]
        assert torch.equal(store.tensor(name), before[name][1])


def test_nonzero_budget_retains_existing_plan_and_apply_path(caplog):
    plan = ParameterPinningPlan(("new",), 16, ("old_pageable",), 32)
    applied = ParameterPinningPlan(("already_pinned", "new"), 64, ("old_pageable",), 32)
    calls = []

    def planning(budget, *, preferred_layer_indices):
        calls.append(("plan", budget, preferred_layer_indices))
        return plan

    def apply(received):
        assert received is plan
        calls.append(("apply",))
        return applied

    store = SimpleNamespace(plan_pinning_by_budget=planning, pin_by_plan=apply)
    with caplog.at_level(logging.INFO, logger=core.LOG.name):
        assert core.apply_pinned_host_parameter_plan(
            store, resolved_schedule=SimpleNamespace(num_layers=3), pinned_backbone_budget_bytes=16) is None
    assert calls == [("plan", 16, (0, 1, 2)), ("apply",)]
    record = next(record for record in reversed(caplog.records) if record.msg.startswith("冻结参数锁页结果"))
    assert record.args == (64 / 1024**3, 2, 32 / 1024**3, 1)


def padded_store():
    tensors = {
        "model.language_model.layers.0.small": torch.full((1,), .25, dtype=torch.bfloat16),
        "model.language_model.layers.0.wide": torch.full((1,), .5, dtype=torch.float32),
        "model.language_model.layers.1.small": torch.full((1,), .75, dtype=torch.bfloat16),
        "model.language_model.layers.1.wide": torch.full((1,), 1., dtype=torch.float64),
    }
    specs = {name: ParameterSpec(name, tuple(tensor.shape), tensor.dtype, tensor.numel(),
                                int(name.split(".")[3]), False)
             for name, tensor in tensors.items()}
    store = CpuMasterParameterStore(tensors, specs, bucket_by_layer=True)
    assert tuple(store.bucket_storage(index).numel() for index in store.visible_bucket_indices()) == (8, 16)
    assert sum(store.tensor(name).numel()*store.tensor(name).element_size() for name in store.names) == 16
    return store


@pytest.mark.parametrize("requested", [24, 1024])
def test_full_pin_budget_clamp_includes_real_bucket_padding_and_selects_all(requested, caplog):
    store = padded_store()
    pointers = tuple(storage.data_ptr() for storage in store.bucket_storages)
    # Old payload-only clamp incorrectly reduced this full budget to16 bytes:
    # bucket0 fits but the last16-byte bucket then exceeds the remaining8.
    old_plan = store.plan_pinning_by_budget(16)
    assert old_plan.names == store.bucket_names(0) and old_plan.skipped_names == store.bucket_names(1)
    with caplog.at_level(logging.INFO, logger=core.LOG.name):
        budget = core.resolve_pinned_host_parameter_budget(store, pinned_frozen_parameter_bytes=requested)
    assert budget == 24
    plan = store.plan_pinning_by_budget(budget)
    assert plan.names == store.names and plan.pinned_bytes == 24 and not plan.skipped_names
    assert tuple(storage.data_ptr() for storage in store.bucket_storages) == pointers
    assert "可见CPU Bucket存储容量（含对齐，不含锁页分配器取整）" in caplog.records[-1].getMessage()


@pytest.mark.parametrize(("requested", "expected_names"), [(7, ()), (8, (0,)), (16, (0,)), (23, (0,))])
def test_lower_pin_budget_still_respects_user_limit_and_whole_bucket_cost(requested, expected_names):
    store = padded_store()
    budget = core.resolve_pinned_host_parameter_budget(store, pinned_frozen_parameter_bytes=requested)
    assert budget == requested
    plan = store.plan_pinning_by_budget(budget)
    assert plan.names == tuple(name for index in expected_names for name in store.bucket_names(index))
    assert plan.pinned_bytes <= requested


def test_subset_pin_budget_counts_visible_whole_storage_once_not_parameter_payload():
    store = padded_store()
    first_names = store.bucket_names(0)
    first = store.subset(first_names)
    assert core.resolve_pinned_host_parameter_budget(first, pinned_frozen_parameter_bytes=1024) == 8
    # A single visible2-byte view still requires the whole8-byte bucket.
    partial = store.subset(first_names[:1])
    assert core.resolve_pinned_host_parameter_budget(partial, pinned_frozen_parameter_bytes=1024) == 8
    assert partial.plan_pinning_by_budget(8).pinned_bytes == 8
    both = store.subset((first_names[0], store.bucket_names(1)[1]))
    assert core.resolve_pinned_host_parameter_budget(both, pinned_frozen_parameter_bytes=1024) == 24
    empty = store.subset(())
    assert empty.bucket_storages  # underlying parent tuple is shared, not all visible
    assert core.resolve_pinned_host_parameter_budget(empty, pinned_frozen_parameter_bytes=1024) == 0


def test_zero_pin_budget_resolution_is_metadata_only_and_never_initializes_cuda(monkeypatch):
    store = padded_store()
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda *_a, **_k: pytest.fail("budget resolution queried CUDA pin state"))
    monkeypatch.setattr(torch.cuda, "cudart", lambda: pytest.fail("zero budget initialized CUDA"))
    assert core.resolve_pinned_host_parameter_budget(store, pinned_frozen_parameter_bytes=0) == 0
    with pytest.raises(ValueError, match="cannot be negative"):
        core.resolve_pinned_host_parameter_budget(store, pinned_frozen_parameter_bytes=-1)
