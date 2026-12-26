"""CPU/fake-CUDA ownership integration; never opens a real CUDA context."""
from __future__ import annotations

from dataclasses import replace
import inspect
from types import SimpleNamespace

import pytest
import torch

from guipilot.training import host_registration as registration
from guipilot.training import qwen_lora_resident_training as core
from guipilot.training import qwen_streaming_loop as loop
from guipilot.training.host_registration import FrozenHostRegistrationOwner
from guipilot.training.schedule import TrainingScheduleConfig
from tests import test_host_registration as host_unit
from tests import test_resident_gradient_arena_integration as arena_unit
from tests.test_qwen_streaming_loop import Cycler, records
from tests.test_qwen_streaming_loop import environment as streaming_environment


@pytest.fixture
def api(monkeypatch):
    generator = host_unit.api.__wrapped__(monkeypatch)
    result = next(generator)
    try:
        yield result
    finally:
        next(generator, None)


@pytest.fixture
def environment(monkeypatch):
    return arena_unit.runtime_builder.__wrapped__(monkeypatch)


def _injected_factory(monkeypatch, api, calls):
    original = FrozenHostRegistrationOwner.from_store.__func__

    def factory(cls, store, *, plan, device):
        calls.append((store, plan, device))
        return original(cls, store, plan=plan, device=device, api=api, synchronize=api.synchronize)

    monkeypatch.setattr(FrozenHostRegistrationOwner, "from_store", classmethod(factory))


def test_zero_budget_reports_existing_state_without_registering_pinning_copy_or_cuda(monkeypatch, api):
    store = host_unit._store()
    pointers = [store.bucket_storage(index).data_ptr() for index in store.visible_bucket_indices()]
    before = torch.cuda.is_initialized()
    monkeypatch.setattr(FrozenHostRegistrationOwner, "from_store", lambda *a, **k: pytest.fail("registration"))
    monkeypatch.setattr(store, "plan_pinning_by_budget", lambda *a, **k: pytest.fail("pin plan"))
    monkeypatch.setattr(store, "pin_by_plan", lambda *a, **k: pytest.fail("copying pin plan"))
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda *a, **k: pytest.fail("pin copy"))
    monkeypatch.setattr(torch.Tensor, "copy_", lambda *a, **k: pytest.fail("payload copy"))
    result = core.register_frozen_host_parameter_plan(store, resolved_schedule=TrainingScheduleConfig(num_layers=2),
        pinned_backbone_budget_bytes=0, device=torch.device("cuda:0"))
    assert result is None and api.events == []
    assert [store.bucket_storage(index).data_ptr() for index in store.visible_bucket_indices()] == pointers
    assert torch.cuda.is_initialized() is before


def test_positive_budget_uses_real_whole_bucket_layer_order_and_returns_in_place_owner(monkeypatch, api):
    store = host_unit._store()
    pointers = [store.bucket_storage(index).data_ptr() for index in store.visible_bucket_indices()]
    snapshots = {name: store.tensor(name).clone() for name in store.names}
    planning, factories = [], []
    original_plan = store.plan_pinning_by_budget

    def plan(budget, *, preferred_layer_indices):
        planning.append((budget, preferred_layer_indices))
        return original_plan(budget, preferred_layer_indices=preferred_layer_indices)

    monkeypatch.setattr(store, "plan_pinning_by_budget", plan)
    monkeypatch.setattr(store, "pin_by_plan", lambda *a, **k: pytest.fail("copy fallback"))
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda *a, **k: pytest.fail("copy fallback"))
    _injected_factory(monkeypatch, api, factories)
    owner = core.register_frozen_host_parameter_plan(store, resolved_schedule=TrainingScheduleConfig(num_layers=2),
        pinned_backbone_budget_bytes=host_unit._PAGE, device=torch.device("cuda:0"))
    try:
        assert planning == [(host_unit._PAGE, (0, 1))]
        assert len(factories) == 1 and factories[0][0] is store
        assert factories[0][1].names == store.bucket_names(0)
        assert owner.names == store.bucket_names(0) and owner.region_count == 1
        assert owner.registered_payload_bytes == host_unit._PAGE
        assert api.events == [("register", pointers[0], host_unit._PAGE, 0)]
        assert all(torch.equal(store.tensor(name), value) for name, value in snapshots.items())
        assert [store.bucket_storage(index).data_ptr() for index in store.visible_bucket_indices()] == pointers
    finally:
        owner.close()


def test_registration_error_is_explicit_and_never_uses_old_copying_fallback(monkeypatch, api):
    store = host_unit._store()

    def fail(*args, **kwargs):
        raise RuntimeError("injected unsupported registration")

    monkeypatch.setattr(FrozenHostRegistrationOwner, "from_store", fail)
    monkeypatch.setattr(core, "apply_pinned_host_parameter_plan", lambda *a, **k: pytest.fail("silent copy fallback"))
    monkeypatch.setattr(store, "pin_by_plan", lambda *a, **k: pytest.fail("silent copy fallback"))
    with pytest.raises(RuntimeError, match="no copying pin_memory fallback") as caught:
        core.register_frozen_host_parameter_plan(store, resolved_schedule=TrainingScheduleConfig(num_layers=2),
            pinned_backbone_budget_bytes=host_unit._PAGE, device=torch.device("cuda:0"))
    assert str(caught.value.__cause__) == "injected unsupported registration"
    assert api.events == []


def test_sub_bucket_budget_yields_none_without_cuda_actions_or_copy(monkeypatch, api):
    store, calls = host_unit._store(), []
    _injected_factory(monkeypatch, api, calls)
    result = core.register_frozen_host_parameter_plan(store, resolved_schedule=TrainingScheduleConfig(num_layers=2),
        pinned_backbone_budget_bytes=1, device=torch.device("cuda:0"))
    assert result is None and len(calls) == 1
    assert calls[0][1].names == () and calls[0][1].pinned_bytes == 0
    assert api.events == []


def _real_registered_runtime(env, monkeypatch, api):
    runtime = env.build()
    store = host_unit._store()
    owner = FrozenHostRegistrationOwner.from_store(store, plan=host_unit._plan(store),
        device="cuda:0", api=api, synchronize=api.synchronize)
    runtime.backbone_store = store
    runtime.frozen_host_registration_owner = owner
    runtime.resolved_device = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: env.events.append("empty_cache"))

    def synchronize(_device):
        env.events.append("global.sync")
        if "sync" in env.failures:
            env.failures.remove("sync")
            raise RuntimeError("injected global sync failure")

    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    original_close, original_quarantine = owner.close, owner.quarantine

    def close():
        env.events.append("host.close")
        original_close()

    def quarantine():
        env.events.append("host.quarantine")
        original_quarantine()

    monkeypatch.setattr(owner, "close", close)
    monkeypatch.setattr(owner, "quarantine", quarantine)
    env.events.clear()
    api.events.clear()
    return runtime, owner, store


def test_runtime_default_is_kwonly_none_and_old_fixture_closes_without_host_actions(environment):
    parameter = inspect.signature(core.QwenLoraResidentTrainingRuntime).parameters["frozen_host_registration_owner"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY and parameter.default is None
    runtime = environment.build()
    assert runtime.frozen_host_registration_owner is None
    old_style = replace(runtime, frozen_host_registration_owner=None)
    old_style.close()
    assert not any("host." in str(event) for event in environment.events)


def test_runtime_closes_producers_sync_and_optimizer_before_real_unregister(environment, monkeypatch, api):
    env = environment
    runtime, owner, store = _real_registered_runtime(env, monkeypatch, api)
    pointers = [store.bucket_storage(index).data_ptr() for index in store.visible_bucket_indices()]
    runtime.close()
    assert env.events == ["manager", "pool", "global.sync", "cache", "optimizer", "host.close", "arena.close", "resident", "empty_cache"]
    assert api.events == [("synchronize",), ("unregister", pointers[1]), ("unregister", pointers[0])]
    assert owner.closed and not owner.quarantined and runtime._closed
    runtime.close()
    assert env.events.count("host.close") == 1


@pytest.mark.parametrize("stage", ["manager", "pool", "sync", "cache", "optimizer"])
def test_runtime_any_failed_producer_quarantines_A_without_unregister_until_retry(environment, monkeypatch, api, stage):
    env = environment
    runtime, owner, store = _real_registered_runtime(env, monkeypatch, api)
    pointers = [store.bucket_storage(index).data_ptr() for index in store.visible_bucket_indices()]
    env.failures.add(stage)
    with pytest.raises(RuntimeError, match="cleanup failed"):
        runtime.close()
    assert owner.quarantined and not owner.closed and not runtime._closed
    assert "host.close" not in env.events and "host.quarantine" in env.events
    assert "arena.close" not in env.events and "arena.quarantine" in env.events
    assert not any(event[0] == "unregister" for event in api.events)
    assert set(api.registered) == set(pointers)
    runtime.close()
    assert runtime._closed and owner.closed and not api.registered
    assert env.events.index("optimizer", env.events.index("host.quarantine")) < env.events.index("host.close")
    assert env.events.index("host.close") < env.events.index("arena.close")


@pytest.mark.parametrize("failure", ["drain", "unregister", "partial_unregister"])
def test_runtime_owner_failure_is_retryable_and_also_quarantines_gradient_arena(environment, monkeypatch, api, failure):
    env = environment
    runtime, owner, store = _real_registered_runtime(env, monkeypatch, api)
    if failure == "drain":
        api.sync_failures = 1
    else:
        failed_index = 0 if failure == "partial_unregister" else 1
        api.unregister_failures[store.bucket_storage(failed_index).data_ptr()] = 1
    with pytest.raises(RuntimeError, match="frozen_host_registration"):
        runtime.close()
    assert owner.quarantined and not owner.closed and not runtime._closed
    assert "arena.quarantine" in env.events and "arena.close" not in env.events
    if failure == "drain":
        assert not any(event[0] == "unregister" for event in api.events)
    if failure == "partial_unregister":
        assert owner.names == store.bucket_names(0)
        assert all(store.tensor(name).is_pinned() for name in store.bucket_names(0))
        assert all(not store.tensor(name).is_pinned() for name in store.bucket_names(1))
        metrics = core.frozen_host_registration_metrics(runtime)
        assert metrics["frozen_host_registered_payload_bytes"] == host_unit._PAGE
        assert metrics["frozen_host_registered_bucket_count"] == 1
        assert metrics["frozen_host_registration_quarantined"]
    else:
        assert all(store.tensor(name).is_pinned() for name in store.names)
    runtime.close()
    assert owner.closed and runtime._closed and not api.registered
    assert all(not store.tensor(name).is_pinned() for name in store.names)
    assert env.events.count("host.close") == 2 and env.events.count("arena.close") == 1


class _BuildOwner:
    registered_payload_bytes = 4096
    page_covered_bytes = 8192
    region_count = 1

    def __init__(self, events):
        self.events, self.closed, self.quarantined = events, False, False
        self.fail_close = False

    def close(self):
        self.events.append("host.close")
        if self.fail_close:
            self.quarantine()
            raise RuntimeError("injected owner close failure")
        self.closed, self.quarantined = True, False

    def quarantine(self):
        self.events.append("host.quarantine")
        self.quarantined = True


def _fake_cuda_builder(env, monkeypatch):
    owner = _BuildOwner(env.events)
    # This fixture checks the lifetime of registered CPU buffers, not the
    # SM of a physical GPU or the geometry of the tiny stand-in model.
    monkeypatch.setattr("guipilot.training.frozen_compute.validate_backend", lambda *_: None)
    monkeypatch.setattr(core, "resolve_device", lambda *_: torch.device("cuda:0"))
    monkeypatch.setattr(core, "require_training_operator_stack", lambda **_: None)
    monkeypatch.setattr(core, "resolve_pinned_host_parameter_budget", lambda *a, **k: 4096)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *_: None)

    def sync(_device):
        env.events.append("global.sync")
        if "sync" in env.failures:
            env.failures.remove("sync")
            raise RuntimeError("injected global sync failure")

    def register(store, **kwargs):
        assert kwargs["device"] == torch.device("cuda:0") and kwargs["pinned_backbone_budget_bytes"] == 4096
        env.events.append("host.register")
        return owner

    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    monkeypatch.setattr(core, "register_frozen_host_parameter_plan", register)
    return owner


def test_cuda_constructor_success_transfers_registered_owner_into_runtime_without_new_model_keys(environment, monkeypatch):
    env = environment
    owner = _fake_cuda_builder(env, monkeypatch)
    runtime = env.build(dtype=torch.bfloat16)
    assert runtime.frozen_host_registration_owner is owner
    assert not owner.closed and not owner.quarantined
    assert tuple(runtime.model.state_dict()) == env.before_names
    runtime.close()
    assert env.events.index("optimizer") < env.events.index("host.close") < env.events.index("arena.close")


@pytest.mark.parametrize("failure_point", ["pool_build", "manager_build", "after_cache"])
def test_constructor_failure_after_registration_drains_before_host_callback(environment, monkeypatch, failure_point):
    env = environment
    owner = _fake_cuda_builder(env, monkeypatch)

    def fail(*args, **kwargs):
        raise RuntimeError("original constructor failure")

    if failure_point == "pool_build":
        monkeypatch.setattr(core, "build_shared_parameter_transfer_pool", fail)
    elif failure_point == "manager_build":
        monkeypatch.setattr(core, "build_qwen_parameter_bucket_resident_manager", fail)
    else:
        monkeypatch.setattr(core, "QwenLoraResidentTrainingRuntime", fail)
    with pytest.raises(RuntimeError, match="original constructor failure"):
        env.build(dtype=torch.bfloat16)
    assert owner.closed and not owner.quarantined
    assert env.events.index("global.sync") < env.events.index("host.close")
    assert env.events.index("optimizer") < env.events.index("host.close") < env.events.index("arena.close")
    if failure_point != "pool_build":
        assert env.events.index("pool") < env.events.index("host.close")
    if failure_point == "after_cache":
        assert env.events.index("cache") < env.events.index("host.close")


@pytest.mark.parametrize("stage", ["manager", "pool", "sync", "cache", "optimizer"])
def test_constructor_cleanup_failure_quarantines_registered_A_and_grads_preserving_original_error(environment, monkeypatch, stage):
    env = environment
    owner = _fake_cuda_builder(env, monkeypatch)
    env.failures.add(stage)

    def fail(*args, **kwargs):
        raise RuntimeError("original constructor failure")

    monkeypatch.setattr(core, "QwenLoraResidentTrainingRuntime", fail)
    with pytest.raises(RuntimeError, match="original constructor failure"):
        env.build(dtype=torch.bfloat16)
    assert owner.quarantined and not owner.closed
    assert "host.close" not in env.events
    assert "arena.quarantine" in env.events and "arena.close" not in env.events


def test_constructor_owner_close_failure_also_quarantines_gradients_without_masking_original(environment, monkeypatch):
    env = environment
    owner = _fake_cuda_builder(env, monkeypatch)
    owner.fail_close = True
    monkeypatch.setattr(core, "build_shared_parameter_transfer_pool", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("pool build failed")))
    with pytest.raises(RuntimeError, match="pool build failed"):
        env.build(dtype=torch.bfloat16)
    assert owner.quarantined and not owner.closed
    assert "arena.quarantine" in env.events and "arena.close" not in env.events


def test_constructor_registration_failure_does_not_fabricate_owner_or_copy_fallback(environment, monkeypatch):
    env = environment
    owner = _fake_cuda_builder(env, monkeypatch)

    def fail(*args, **kwargs):
        raise RuntimeError("original host registration failure")

    monkeypatch.setattr(core, "register_frozen_host_parameter_plan", fail)
    monkeypatch.setattr(core, "apply_pinned_host_parameter_plan", lambda *a, **k: pytest.fail("silent copy fallback"))
    with pytest.raises(RuntimeError, match="original host registration failure"):
        env.build(dtype=torch.bfloat16)
    assert not owner.closed and not owner.quarantined
    assert "host.close" not in env.events and "host.quarantine" not in env.events
    assert "arena.close" in env.events


def test_metrics_count_only_owned_external_registrations_and_never_query_torch_host_allocator(monkeypatch, api):
    store = host_unit._store()
    first = store.bucket_storage(0)
    api.preexisting[first.data_ptr()] = first.numel()
    owner = FrozenHostRegistrationOwner.from_store(store, plan=host_unit._plan(store),
        device="cuda:0", api=api, synchronize=api.synchronize)
    monkeypatch.setattr(torch.cuda.memory, "host_memory_stats", lambda: pytest.fail("external registration is not Torch allocator accounting"))
    try:
        off = core.frozen_host_registration_metrics(SimpleNamespace())
        assert off["frozen_host_registered_payload_bytes"] == off["frozen_host_registered_page_bytes"] == 0
        values = core.frozen_host_registration_metrics(SimpleNamespace(frozen_host_registration_owner=owner))
        assert values["frozen_host_registered_payload_bytes"] == 2*host_unit._PAGE
        assert values["frozen_host_registered_page_bytes"] == 2*host_unit._PAGE
        assert values["frozen_host_registered_bucket_count"] == 1
        assert values["frozen_host_registration_accounting"] == "external_registered_pages_not_in_torch_host_allocator"
        assert not values["frozen_host_registration_quarantined"]
        owner.quarantine()
        assert core.frozen_host_registration_metrics(SimpleNamespace(frozen_host_registration_owner=owner))["frozen_host_registration_quarantined"]
    finally:
        owner.close()
    assert first.data_ptr() in api.preexisting and not api.registered


def test_streaming_loop_direct_metrics_import_overrides_stale_phase_and_keeps_allocator_categories_distinct(monkeypatch, tmp_path):
    class ProgressCycler(Cycler):
        sample_fingerprint = "toy-exact-samples"

        @property
        def sample_cursor(self):
            return self._cursor

        @property
        def epoch_sample_count(self):
            return len(self.samples)

    env = streaming_environment.__wrapped__(monkeypatch)
    owner = _BuildOwner([])
    env.runtime.frozen_host_registration_owner = owner
    output = tmp_path/"metrics.jsonl"
    phase = {key: None for key in core.frozen_host_registration_metrics(env.runtime)}
    loop.run_streaming_training_loop(runtime=env.runtime, steps=2, text_pair_cycler=ProgressCycler([0, 0], [2, 2]),
        metrics_jsonl_path=output, metrics_phase=phase)
    metric = records(output)[-1]["metrics"]
    assert metric["frozen_host_registered_payload_bytes"] == owner.registered_payload_bytes
    assert metric["frozen_host_registered_page_bytes"] == owner.page_covered_bytes
    assert metric["frozen_host_registered_bucket_count"] == 1
    assert metric["frozen_host_registration_accounting"] == "external_registered_pages_not_in_torch_host_allocator"
    assert "frozen_host_registered_payload_bytes" not in metric.get("cuda_host_allocator", {})
    assert not registration._ACTIVE_HOST_REGISTRATIONS
