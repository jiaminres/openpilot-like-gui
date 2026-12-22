"""Resident model-gradient lifecycle/orchestration; fake CUDA metadata only."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from guipilot.training import qwen_lora_resident_training as core
from guipilot.training import qwen_streaming_loop as loop
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.resident_gradient_arena import ResidentGradientArena
from guipilot.training.schedule import TrainingScheduleConfig
from tests.test_qwen_lora_resident_training import (
    FakeBackboneParameterRoot,
    FakeGuiVLAForResidentCheckpoint,
    patch_fake_lora_attachment,
)
from tests.test_qwen_streaming_loop import Cycler, records
from tests.test_qwen_streaming_loop import environment as streaming_environment


class FakeArena:
    allocated_bytes = 1024
    logical_bytes = 680
    parameter_count = 3
    storage_count = 2

    def __init__(self, events):
        self.events, self.closed = events, False
        self.fail_close_once = False

    def close(self):
        self.events.append("arena.close")
        self.closed = True
        if self.fail_close_once:
            self.fail_close_once = False
            raise RuntimeError("arena drain failed")

    def quarantine(self):
        self.events.append("arena.quarantine")
        self.closed = True


@pytest.mark.parametrize(("value", "expected"), [(None, True), ("0", False), ("1", True)])
def test_process_override_is_strict_and_default_on(value, expected):
    env = {} if value is None else {"GUIPILOT_RESIDENT_GRAD_ARENA": value}
    assert core.resident_parameter_gradient_arena_requested(env) is expected


@pytest.mark.parametrize("value", ["", "true", "yes", "2", " 1", "1 "])
def test_invalid_opt_in_fails_before_model_or_device_initialization(monkeypatch, value):
    monkeypatch.setenv("GUIPILOT_RESIDENT_GRAD_ARENA", value)
    monkeypatch.setattr(core.ModelSpec, "from_model_path", lambda *_: pytest.fail("model read"))
    monkeypatch.setattr(core, "resolve_device", lambda *_: pytest.fail("device resolution"))
    with pytest.raises(ValueError, match="must be exactly 0 or 1"):
        core.build_qwen_lora_resident_training_runtime(
            model_path="does-not-exist", requested_schedule=TrainingScheduleConfig(),
            device="cuda", dtype=torch.bfloat16, learning_rate=1e-4,
            qat_routed_experts=False, max_context_tokens=32, lora_rank=4)


@pytest.mark.parametrize(("device", "requested"), [("cuda:0", False), ("cpu", False), ("cpu", True)])
def test_cpu_and_disabled_gate_do_not_inspect_model_or_touch_cuda(monkeypatch, device, requested):
    model = SimpleNamespace(named_parameters=lambda: pytest.fail("model scan"))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: pytest.fail("CUDA action"))
    monkeypatch.setattr(ResidentGradientArena, "from_model", lambda *_a, **_k: pytest.fail("factory"))
    assert core.build_resident_parameter_gradient_arena(
        model, device=torch.device(device), requested=requested) is None


def metadata_model(*devices, frozen_meta=True):
    parameters = [(str(i), SimpleNamespace(requires_grad=True, device=torch.device(d)))
                  for i, d in enumerate(devices)]
    if frozen_meta:
        parameters.append(("frozen", SimpleNamespace(requires_grad=False, device=torch.device("meta"))))
    return SimpleNamespace(named_parameters=lambda: iter(parameters))


def test_materialized_cuda_gate_passes_concrete_device_without_current_device(monkeypatch):
    arena, calls = FakeArena([]), []
    model = metadata_model("cuda:2", "cuda:2")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: pytest.fail("CUDA action"))
    monkeypatch.setattr(ResidentGradientArena, "from_model", classmethod(
        lambda cls, owner, *, device, persistent: calls.append((owner, device, persistent)) or arena))
    assert core.build_resident_parameter_gradient_arena(model, device=torch.device("cuda"), requested=True) is arena
    assert calls == [(model, torch.device("cuda:2"), True)]


@pytest.mark.parametrize("devices", [(), ("cpu",), ("meta",), ("cuda:0", "cpu"),
                                     ("cuda:0", "meta"), ("cuda:0", "cuda:1"), ("cuda:1",)])
def test_explicit_request_rejects_unmaterialized_mixed_or_wrong_device(monkeypatch, devices):
    monkeypatch.setattr(ResidentGradientArena, "from_model", lambda *_a, **_k: pytest.fail("factory"))
    with pytest.raises(ValueError, match="同一CUDA设备"):
        core.build_resident_parameter_gradient_arena(metadata_model(*devices),
                                                   device=torch.device("cuda:0"), requested=True)


@pytest.mark.parametrize("failure", ["none", "unsupported"])
def test_explicit_request_cannot_silently_ignore_factory_failure(monkeypatch, failure):
    def factory(*_args, **_kwargs):
        if failure == "unsupported":
            raise ValueError("unsupported gradient layout")
        return None
    monkeypatch.setattr(ResidentGradientArena, "from_model", factory)
    with pytest.raises((ValueError, RuntimeError), match="unsupported|没有可用"):
        core.build_resident_parameter_gradient_arena(metadata_model("cuda:0"),
                                                   device=torch.device("cuda:0"), requested=True)


@pytest.fixture
def runtime_builder(monkeypatch):
    """Construct the real runtime with tiny CPU model and lifecycle-only fakes."""
    monkeypatch.setenv("GUIPILOT_RESIDENT_GRAD_ARENA", "1")
    events, failures = [], set()
    model = FakeGuiVLAForResidentCheckpoint()
    before_names = tuple(model.state_dict())
    before_parameter_names = tuple(name for name, _ in model.named_parameters())
    arena = FakeArena(events)

    def cleanup(stage):
        events.append(stage)
        if stage in failures:
            failures.remove(stage)
            raise RuntimeError(f"{stage} cleanup failed")

    store = SimpleNamespace(names=("resident.weight",),
                            evict_from_model=lambda *_: cleanup("resident"))
    optimizer = SimpleNamespace(gradient_bucket_storages={}, reload_staging_bucket_storages={},
        close=lambda: cleanup("optimizer"), load_checkpoint_from_model_dir=lambda *_: None)
    manager = SimpleNamespace(close=lambda: cleanup("manager"))
    pool = SimpleNamespace(close=lambda: cleanup("pool"))
    cache = SimpleNamespace(close=lambda: cleanup("cache"), checkpoint_activation_storage="cpu",
        arena=SimpleNamespace(layout=SimpleNamespace(arena_bytes=64)))
    backbone = CpuMasterParameterStore.from_model(
        FakeBackboneParameterRoot(), dtype=torch.float32, bucket_by_layer=True)
    monkeypatch.setattr(core.GuiVLAModel, "from_config_on_meta", staticmethod(lambda **_: model))
    patch_fake_lora_attachment(monkeypatch)
    monkeypatch.setattr(core, "set_trainability_for_lora_resident_training", lambda owner, **_: SimpleNamespace(model=owner))

    def materialize(*_args, **_kwargs):
        events.append("materialize")
        return SimpleNamespace(store=store, stats=SimpleNamespace(), source_manifest=object())

    def attach(owner, **kwargs):
        assert owner is model and events == ["materialize"]
        assert kwargs["requested"] is True
        events.append("attach")
        return arena

    def prepare(*_args, **_kwargs):
        assert events == ["materialize", "attach"]
        events.append("prepare")
        if "prepare" in failures:
            raise RuntimeError("prepare failed")
        return torch.nn.ModuleDict(), optimizer

    monkeypatch.setattr(core, "load_qwen_resident_parameters", materialize)
    monkeypatch.setattr(core, "build_resident_parameter_gradient_arena", attach)
    monkeypatch.setattr(core, "prepare_resident_training", prepare)
    monkeypatch.setattr(core, "load_frozen_backbone_store_from_source",
                        lambda **_: (backbone, None, SimpleNamespace()))
    monkeypatch.setattr(core, "derive_layer_resident_schedule", lambda requested_schedule, **_: requested_schedule)
    monkeypatch.setattr(core, "build_shared_parameter_transfer_pool", lambda *_a, **_k: pool)
    monkeypatch.setattr(core, "build_qwen_parameter_bucket_resident_manager", lambda *_a, **_k: manager)
    from guipilot.training.qwen_streaming_cache import StreamingCacheRuntime
    monkeypatch.setattr(StreamingCacheRuntime, "for_runtime", lambda *_a, **_k: cache)

    def build(*, dtype=torch.float32):
        return core.build_qwen_lora_resident_training_runtime(
            model_path="fake-model", requested_schedule=TrainingScheduleConfig(
                num_layers=2, max_resident_layers=1, layer_types=("full_attention", "linear_attention")),
            device="cpu", dtype=dtype, learning_rate=1e-4,
            qat_routed_experts=False, max_context_tokens=32, lora_rank=4)

    return SimpleNamespace(build=build, model=model, arena=arena, events=events, failures=failures,
        optimizer=optimizer, cache=cache, before_names=before_names, before_parameter_names=before_parameter_names)


def test_runtime_attaches_after_materialization_before_optimizer_without_model_schema_change(runtime_builder):
    env = runtime_builder
    runtime = env.build()
    assert runtime.resident_gradient_arena is env.arena
    assert env.events == ["materialize", "attach", "prepare"]
    assert tuple(runtime.model.state_dict()) == env.before_names
    assert tuple(name for name, _ in runtime.model.named_parameters()) == env.before_parameter_names
    assert not any("arena" in name for name in runtime.model.state_dict())
    runtime.close()
    assert env.events[-6:] == ["manager", "pool", "cache", "optimizer", "arena.close", "resident"]
    runtime.close()
    assert env.events.count("arena.close") == 1


def test_arena_defaults_none_for_legacy_runtime_constructor(runtime_builder):
    runtime = runtime_builder.build()
    old_style = replace(runtime, resident_gradient_arena=None)
    assert old_style.resident_gradient_arena is None
    old_style.close()
    assert "arena.close" not in runtime_builder.events
    runtime.close()


@pytest.mark.parametrize("producer", ["manager", "pool", "cache", "optimizer", "sync"])
def test_runtime_producer_failure_quarantines_and_retry_drains_before_free(runtime_builder, monkeypatch, producer):
    env = runtime_builder
    runtime = env.build()
    if producer == "sync":
        runtime.resolved_device = torch.device("cuda:0")
        remaining = [True]

        def sync(_device):
            env.events.append("sync")
            if remaining.pop() if remaining else False:
                raise RuntimeError("sync cleanup failed")
        monkeypatch.setattr(torch.cuda, "synchronize", sync)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    else:
        env.failures.add(producer)
    with pytest.raises(RuntimeError, match="cleanup failed"):
        runtime.close()
    assert runtime._closed is False and runtime.resident_gradient_arena is env.arena
    assert env.arena.closed is True
    assert env.events.count("arena.quarantine") == 1 and "arena.close" not in env.events
    runtime.close()
    assert runtime._closed is True
    assert env.events.index("optimizer", env.events.index("arena.quarantine")) < env.events.index("arena.close")


def test_runtime_retries_arena_close_even_if_logically_closed_after_failure(runtime_builder):
    env = runtime_builder
    runtime = env.build()
    env.arena.fail_close_once = True
    with pytest.raises(RuntimeError, match="resident_gradient_arena"):
        runtime.close()
    assert env.arena.closed and not runtime._closed
    runtime.close()
    assert runtime._closed and env.events.count("arena.close") == 2


@pytest.mark.parametrize("producer_fails", [False, True])
def test_build_failure_drains_before_arena_or_quarantines_without_masking(runtime_builder, monkeypatch, producer_fails):
    env = runtime_builder
    if producer_fails:
        env.failures.add("pool")
    monkeypatch.setattr(core, "qwen_layer_types", lambda *_: (_ for _ in ()).throw(RuntimeError("original init failure")))
    with pytest.raises(RuntimeError, match="original init failure"):
        env.build()
    arena_event = "arena.quarantine" if producer_fails else "arena.close"
    assert env.events[-5:] == ["manager", "pool", "optimizer", arena_event, "resident"]


def test_cuda_build_failure_quarantines_if_public_drain_fails(runtime_builder, monkeypatch):
    env = runtime_builder
    # This CPU-only cleanup fixture emulates a CUDA device, not a real model or SM.
    monkeypatch.setattr("guipilot.training.frozen_compute.validate_backend", lambda *_: None)
    monkeypatch.setattr(core, "resolve_device", lambda *_: torch.device("cuda:0"))
    monkeypatch.setattr(core, "require_training_operator_stack", lambda **_: None)
    monkeypatch.setattr(core, "resolve_pinned_host_parameter_budget", lambda *_a, **_k: 0)
    monkeypatch.setattr(core, "apply_pinned_host_parameter_plan", lambda *_a, **_k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *_: None)

    def sync(_device):
        env.events.append("sync")
        raise RuntimeError("drain failed")

    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    monkeypatch.setattr(core, "qwen_layer_types", lambda *_: (_ for _ in ()).throw(RuntimeError("original init failure")))
    with pytest.raises(RuntimeError, match="original init failure"):
        env.build(dtype=torch.bfloat16)
    assert env.events[-6:] == ["manager", "pool", "sync", "optimizer", "arena.quarantine", "resident"]


def test_optimizer_construction_failure_still_releases_arena(runtime_builder):
    env = runtime_builder
    env.failures.add("prepare")
    with pytest.raises(RuntimeError, match="prepare failed"):
        env.build()
    assert env.events == ["materialize", "attach", "prepare", "arena.close", "resident"]


def test_factory_failure_does_not_start_optimizer_and_evicts_materialized_parameters(runtime_builder, monkeypatch):
    env = runtime_builder
    monkeypatch.setattr(core, "build_resident_parameter_gradient_arena",
                        lambda *_a, **_k: (_ for _ in ()).throw(ValueError("unsupported")))
    with pytest.raises(ValueError, match="unsupported"):
        env.build()
    assert env.events == ["materialize", "resident"]


def test_physical_metrics_distinguish_model_grads_from_cache_and_old_runtimes():
    off = core.resident_parameter_gradient_arena_metrics(SimpleNamespace())
    assert off == {
        "resident_parameter_gradient_arena_enabled": False,
        "resident_parameter_gradient_arena_bytes": 0,
        "resident_parameter_gradient_arena_logical_bytes": 0,
        "resident_parameter_gradient_arena_storage_count": 0,
        "resident_parameter_gradient_arena_parameter_count": 0,
        "resident_parameter_gradient_arena_persistent": False,
        "resident_parameter_gradient_arena_touched_parameter_count": 0,
    }
    on = core.resident_parameter_gradient_arena_metrics(SimpleNamespace(resident_gradient_arena=FakeArena([])))
    assert on == dict(zip(off, (True, 1024, 680, 2, 3, False, 0)))
    assert "cache_gpu_gradient_arena_bytes" not in on


def test_reuse_fence_cpu_and_disabled_no_cuda_closed_rejected(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_: pytest.fail("CUDA action"))
    core.wait_for_resident_parameter_gradient_arena_reuse(SimpleNamespace())
    arena = FakeArena([])
    runtime = SimpleNamespace(resident_gradient_arena=arena, resolved_device=torch.device("cpu"))
    core.wait_for_resident_parameter_gradient_arena_reuse(runtime)
    arena.closed = True
    with pytest.raises(RuntimeError, match="已关闭"):
        core.wait_for_resident_parameter_gradient_arena_reuse(runtime)
    with pytest.raises(RuntimeError, match="已关闭"):
        core.resident_parameter_gradient_arena_metrics(runtime)


@pytest.fixture
def streaming_env(monkeypatch):
    return streaming_environment.__wrapped__(monkeypatch)


@pytest.mark.parametrize(("segments", "counts", "starts"), [
    ([0]*8, [2]*8, [0, 4]),
    ([0, 0]+[1]*6, [2]*8, [0, 2, 6]),
    ([0]*8, [0]*8, [0, 4]),
])
def test_window_fence_drains_pending_read_before_any_prefill_or_new_gradient(
        streaming_env, monkeypatch, tmp_path, segments, counts, starts):
    env, events, pending, exported = streaming_env, [], [], []
    env.runtime.resident_gradient_arena = FakeArena([])
    env.runtime.resolved_device = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    slot = {"value": -1}

    def sync(device):
        assert device == torch.device("cuda:0")
        events.append(("fence", len(env.calls)))
        while pending:
            expected = pending.pop()
            assert slot["value"] == expected  # no overwrite before DMA reads
            exported.append(expected)

    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    begin, prefill, train = env.engine.begin_window, env.engine.prefill, env.core.qwen_train_step_once

    def begin_window(version):
        assert not pending and events[-1] == ("fence", version)
        begin(version)

    def new_prefill(*args):
        assert not pending
        return prefill(*args)

    def new_train(**kwargs):
        assert not pending
        result = train(**kwargs)
        slot["value"] = len(env.calls)
        if kwargs["apply_resident_optimizer"]:
            pending.append(slot["value"])  # simulate another stream retaining the old view
        return result

    env.engine.begin_window, env.engine.prefill = begin_window, new_prefill
    env.core.qwen_train_step_once = new_train
    output = tmp_path / "metrics.jsonl"
    loop.run_streaming_training_loop(runtime=env.runtime, steps=8,
        text_pair_cycler=Cycler(segments, counts), metrics_jsonl_path=output)
    assert events == [("fence", i) for i in starts]
    assert env.engine.windows == starts
    assert len(exported) == len(starts)-1
    sync(torch.device("cuda:0"))  # test teardown drains the final fake reader
    row = records(output)[0]["metrics"]
    assert row["resident_parameter_gradient_arena_bytes"] == 1024
    assert row["cache_gpu_gradient_arena_bytes"] == 64


def test_failed_fence_stops_before_second_window_prefill_or_slot_overwrite(streaming_env, monkeypatch, tmp_path):
    env, fences = streaming_env, []
    env.runtime.resident_gradient_arena = FakeArena([])
    env.runtime.resolved_device = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)

    def sync(_device):
        fences.append(len(env.calls))
        if len(fences) == 2:
            raise RuntimeError("pending DMA drain failed")

    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    output = tmp_path / "metrics.jsonl"
    with pytest.raises(RuntimeError, match="pending DMA drain failed"):
        loop.run_streaming_training_loop(runtime=env.runtime, steps=8,
            text_pair_cycler=Cycler([0]*8, [2]*8), metrics_jsonl_path=output)
    assert fences == [0, 4] and len(env.calls) == 4
    assert env.engine.windows == [0] and len(records(output)) == 4
    assert env.engine.aborts == 1


def test_disabled_loop_does_not_introduce_device_sync(streaming_env, monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_: pytest.fail("CUDA action"))
    loop.run_streaming_training_loop(runtime=streaming_env.runtime, steps=2,
        text_pair_cycler=Cycler([0, 0], [2, 2]), metrics_jsonl_path=tmp_path / "metrics.jsonl")


def test_measured_gradient_arena_metrics_override_stale_phase_metadata(streaming_env, tmp_path):
    class ProgressCycler(Cycler):
        sample_fingerprint = "toy-exact-samples"

        @property
        def sample_cursor(self):
            return self._cursor

        @property
        def epoch_sample_count(self):
            return len(self.samples)

    env = streaming_env
    env.runtime.resident_gradient_arena = FakeArena([])
    output = tmp_path / "metrics.jsonl"
    phase = {key: None for key in core.resident_parameter_gradient_arena_metrics(env.runtime)}
    loop.run_streaming_training_loop(runtime=env.runtime, steps=2,
        text_pair_cycler=ProgressCycler([0, 0], [2, 2]), metrics_jsonl_path=output, metrics_phase=phase)
    metrics = records(output)[-1]["metrics"]
    assert metrics["sample_cursor"] == 4
    assert metrics["resident_parameter_gradient_arena_enabled"] is True
    assert metrics["resident_parameter_gradient_arena_bytes"] == 1024
    assert metrics["resident_parameter_gradient_arena_logical_bytes"] == 680
    assert metrics["resident_parameter_gradient_arena_storage_count"] == 2
    assert metrics["resident_parameter_gradient_arena_parameter_count"] == 3


def test_real_optimizer_d2h_event_drains_before_cpu_adam_and_next_window_reuse(monkeypatch):
    """Exercise actual step/copy methods; only the CUDA transfer surface is fake."""
    events, pending = [], []
    arena_slot = {"value": 7.0}
    cpu_buffer = {"value": None}

    class Gradient:
        device = torch.device("cuda:0")

        def detach(self):
            return self

    def foreach_copy(targets, sources, *, non_blocking):
        assert non_blocking and targets == [cpu_buffer] and len(sources) == 1
        events.append("D2H.enqueue")
        pending.append(lambda: cpu_buffer.update(value=arena_slot["value"]))

    class Event:
        def record(self, stream):
            assert stream == "fake-stream"
            events.append("D2H.record")

        def synchronize(self):
            events.append("D2H.synchronize")
            while pending:
                pending.pop(0)()

    def apply(gradients, **kwargs):
        assert not pending and gradients == {"used": cpu_buffer}
        assert cpu_buffer["value"] == 7.0 and kwargs["gradients_prevalidated"]
        events.append("Adam")
        return SimpleNamespace(updated_params=1)

    optimizer = object.__new__(core.CpuResidentOptimizer)
    optimizer.resident_gradient_arena = None
    optimizer.parameters_by_store_name = {"used": SimpleNamespace(grad=Gradient()),
                                         "unused": SimpleNamespace(grad=None)}
    optimizer.gradient_buffers = {"used": cpu_buffer}
    optimizer.gradient_bucket_storages = {}
    optimizer.cpu_optimizer = SimpleNamespace(apply_bucketed_gradients_parallel=apply)
    optimizer.load_updated_parameters_to_module = lambda names: events.append(("reload", tuple(names)))
    monkeypatch.setattr(torch, "_foreach_copy_", foreach_copy)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: "fake-stream")
    optimizer.step(gradients_prevalidated=True)
    assert not pending
    arena_slot["value"] = 99.0  # next window may safely overwrite the same GPU storage
    assert cpu_buffer["value"] == 7.0
    assert events == ["D2H.enqueue", "D2H.record", "D2H.synchronize", "Adam", ("reload", ("used",))]


def test_real_train_step_persistent_touched_finite_check_d2h_zero_gradient_and_no_loss(monkeypatch):
    from guipilot.data import GuiTextPairBatch
    from tests.test_resident_gradient_arena import _TinyModel, _optimizer

    model = _TinyModel()
    model.qwen = SimpleNamespace(
        lm_head=torch.nn.Linear(1, 32, bias=False),
        model=SimpleNamespace(language_model=SimpleNamespace()),
    )
    arena = ResidentGradientArena.from_model(model, device=torch.device("cpu"), persistent=True)
    optimizer = _optimizer(model, arena=arena)
    original_roots = {name: parameter.grad for name, parameter in model.named_parameters()}
    hidden = torch.ones((1, 2, 1), requires_grad=True)
    monkeypatch.setattr(core, "prepare_qwen_training_inputs", lambda *a, **k: (hidden, None))
    positions = torch.arange(2).unsqueeze(0)
    monkeypatch.setattr(core, "split_qwen_text_and_rope_position_ids", lambda **k: (positions, positions))
    monkeypatch.setattr(core, "qwen_rotary_position_embeddings", lambda *a: (None, None))
    monkeypatch.setattr(core, "run_qwen_checkpointed_chunks", lambda **k: k["hidden_states"])
    monkeypatch.setattr(core, "qwen_final_norm", lambda _m, states: states)
    monkeypatch.setattr(core, "masked_causal_lm_loss_from_hidden", lambda states, *a, **k: states.sum() * 0 + model.main.sum() * 0)
    original_norm, checked = torch.nn.utils.get_total_norm, []

    def norm(gradients, **kwargs):
        assert len(gradients) == 1 and gradients[0] is model.main.grad
        checked.append(1)
        return original_norm(gradients, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "get_total_norm", norm)

    def train(supervised):
        batch = GuiTextPairBatch(
            input_ids=torch.tensor([[10, 11]]),
            labels=torch.tensor([[-100, 11 if supervised else -100]]),
            attention_mask=torch.ones((1, 2), dtype=torch.long),
            context_lengths=(1,), target_lengths=(int(supervised),), target_chunk_starts=(0,),
        )
        return core.qwen_train_step_once(
            model=model, manager=SimpleNamespace(reset_execution_state=lambda: None),
            schedule=TrainingScheduleConfig(num_layers=1, resident_bucket_slots=1,
                checkpoint_recompute_layers=1, layer_types=("full_attention",)),
            checkpoint_recompute_layers=1, device=torch.device("cpu"), batch=batch,
            resident_optimizer=optimizer, all_layer_types=("full_attention",),
            profiler=core._TrainStepProfiler(enabled=False, device=torch.device("cpu")),
            gradient_accumulation_supervised_tokens=int(supervised),
        )

    try:
        first = train(True)
        assert first.resident_optimizer_step_applied and first.resident_update_params == model.main.numel()
        assert checked == [1] and optimizer.checkpoint_step == 1
        assert arena.has_gradient(model.main) and not arena.has_gradient(model.never)
        # Step completion retains the same objects and actual participation;
        # next window reset, not optimizer completion, clears the fixed region.
        assert all(parameter.grad is original_roots[name] for name, parameter in model.named_parameters())
        second = train(False)
        assert second.loss_skipped and not second.resident_optimizer_step_applied
        assert checked == [1] and optimizer.checkpoint_step == 1
        assert arena.touched_parameter_count == 0
        assert all(parameter.grad is original_roots[name] for name, parameter in model.named_parameters())
    finally:
        optimizer.close()
        arena.close()
