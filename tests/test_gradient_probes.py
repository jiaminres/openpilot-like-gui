from types import SimpleNamespace

import pytest
import torch
from torch import nn

import guipilot.training.gradient_probes as probes


def test_device_allocator_diagnostic_never_initializes_or_changes_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda *_a: pytest.fail("unexpected CUDA read"))
    assert probes.cuda_device_allocator_stats(enabled=False, device=torch.device("cuda")) is None
    assert probes.cuda_device_allocator_stats(enabled=True, device=torch.device("cpu")) is None
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    assert probes.cuda_device_allocator_stats(enabled=True, device=torch.device("cuda")) == {
        "status": "not_initialized"}


def test_device_allocator_diagnostic_reports_split_bytes_and_retries(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda *_a: {
        "allocated_bytes.all.current": 12, "reserved_bytes.all.current": 30,
        "inactive_split_bytes.all.current": 4, "num_alloc_retries": 2, "num_ooms": 0,
        "max_split_size": 128 * 1024**2,
    })
    result = probes.cuda_device_allocator_stats(enabled=True, device=torch.device("cuda"))
    assert result["status"] == "ok"
    assert result["stats"]["inactive_split_bytes.all.current"] == 4
    assert result["stats"]["num_alloc_retries"] == 2
    assert result["stats"]["max_split_size"] == 128 * 1024**2


def make_model():
    text = nn.Module()
    text.register_parameter("frozen_weight", nn.Parameter(torch.ones(4), requires_grad=False))
    text.register_parameter("lora_a", nn.Parameter(torch.ones(4)))
    text.register_parameter("lora_b", nn.Parameter(torch.ones(4)))
    return SimpleNamespace(
        memory_encoder=nn.Linear(4, 4), memory_bridge=nn.Linear(4, 4),
        qwen=SimpleNamespace(model=SimpleNamespace(visual=nn.Linear(4, 4), language_model=text)),
    )


def test_disabled_probe_does_not_inspect_model_or_copy(monkeypatch):
    class Inaccessible:
        def __getattribute__(self, _name):
            raise AssertionError("disabled probe inspected model")

    monkeypatch.setattr(probes, "_sample_gradient", lambda _target: pytest.fail("unexpected copy"))
    assert probes.make_gradient_probe(Inaccessible(), enabled=False) is None


def test_probe_reports_missing_to_nonzero_and_does_not_modify_gradients():
    model = make_model()
    probe = probes.make_gradient_probe(model, enabled=True)
    before = probe.capture()
    originals = []
    for target in probe.targets:
        target.parameter.grad = torch.ones_like(target.parameter)
        originals.append((target.parameter.grad, target.parameter.grad.clone()))
    result = probe.compare(before, probe.capture())
    assert result["zero_sample_is_inconclusive"] is True
    assert result["snapshot_value_bytes_upper_bound"] <= 1024
    for role in result["roles"].values():
        assert role["before"]["grad_presence_count"] == 0
        assert role["after"]["grad_presence_count"] > 0
        assert role["sampled_delta_nonzero"] is True
        assert role["delta_norm"] > 0
    for target, (original, values) in zip(probe.targets, originals, strict=True):
        assert target.parameter.grad is original
        torch.testing.assert_close(original, values)
        assert all(sample.values.grad_fn is None for sample in before)


def test_direct_gradients_and_deferred_delta_are_distinct():
    model = make_model()
    probe = probes.make_gradient_probe(model, enabled=True)
    for target in probe.targets:
        target.parameter.grad = torch.ones_like(target.parameter)
    before = probe.capture()
    for target in probe.targets:
        if target.role in ("history_encoder", "history_bridge", "text_lora"):
            target.parameter.grad.add_(2)
    result = probe.compare(before, probe.capture())["roles"]
    assert result["history_encoder"]["before"]["sampled_nonzero"] is True
    assert result["history_encoder"]["sampled_delta_nonzero"] is True
    assert result["native_vision"]["after"]["sampled_nonzero"] is True
    assert result["native_vision"]["sampled_delta_nonzero"] is False
    assert result["native_vision"]["delta_norm"] == 0


def test_noncontiguous_gradient_and_dtype_change_remain_bounded():
    model = make_model()
    parameter = model.memory_encoder.weight
    parameter.grad = torch.arange(16, dtype=parameter.dtype).view(4, 4).T
    assert not parameter.grad.is_contiguous()
    probe = probes.make_gradient_probe(model, enabled=True)
    before = probe.capture()
    parameter.data = parameter.data.double()
    parameter.grad = torch.ones(4, 4, dtype=torch.float64).T
    after = probe.capture()
    rows = probe.compare(before, after)["roles"]["history_encoder"]["parameters"]
    weight = next(row for row in rows if row["parameter"] == "weight")
    assert weight["before"]["dtype"] == "torch.float32"
    assert weight["after"]["dtype"] == "torch.float64"
    assert len(weight["flat_indices"]) == 8
    assert weight["delta_norm"] > 0
    assert not parameter.grad.is_contiguous()


def test_selection_is_deterministic_and_excludes_non_lora_text_parameters():
    model = make_model()
    model.qwen.model.language_model.extra_trainable = nn.Parameter(torch.ones(100))
    one = probes.make_gradient_probe(model, enabled=True)
    two = probes.make_gradient_probe(model, enabled=True)
    assert [(x.role, x.name, x.indices) for x in one.targets] == [
        (x.role, x.name, x.indices) for x in two.targets
    ]
    assert {x.name for x in one.targets if x.role == "text_lora"} == {"lora_a", "lora_b"}
    assert one.compare(one.capture(), one.capture())["roles"]["history_encoder"]["delta_norm"] == 0


def test_sampling_zero_does_not_assert_complete_gradient_absence():
    model = make_model()
    model.memory_encoder = nn.Linear(100, 1, bias=False)
    parameter = model.memory_encoder.weight
    parameter.grad = torch.zeros_like(parameter)
    parameter.grad[0, 1] = 3  # intentionally outside the eight selected indices
    probe = probes.make_gradient_probe(model, enabled=True)
    result = probe.compare(probe.capture(), probe.capture())
    assert result["roles"]["history_encoder"]["after"]["sampled_nonzero"] is False
    assert result["zero_sample_is_inconclusive"] is True
    assert torch.count_nonzero(parameter.grad) == 1


def test_persistent_prebound_zero_is_missing_until_true_touched_even_if_gradient_zero():
    from guipilot.training.resident_gradient_arena import ResidentGradientArena

    model = make_model()
    modules = nn.ModuleList([
        model.memory_encoder, model.memory_bridge,
        model.qwen.model.visual, model.qwen.model.language_model,
    ])
    arena = ResidentGradientArena.from_model(modules, device=torch.device("cpu"), persistent=True)
    probe = probes.make_gradient_probe(model, enabled=True, gradient_present=arena.has_gradient)
    try:
        assert all(target.parameter.grad is not None for target in probe.targets)
        before = probe.capture()
        # Numerical zero still represents real participation, not unused None.
        (model.memory_encoder.weight.sum() * 0).backward()
        after = probe.capture()
        result = probe.compare(before, after)["roles"]
        assert result["history_encoder"]["before"]["grad_presence_count"] == 0
        assert result["history_encoder"]["after"]["grad_presence_count"] == 1
        assert result["history_encoder"]["after"]["sampled_nonzero"] is False
        assert result["native_vision"]["after"]["grad_presence_count"] == 0
        arena.begin_window()
        assert all(not sample.grad_present for sample in probe.capture())
    finally:
        arena.close()


def test_missing_modules_and_snapshot_mismatch():
    probe = probes.make_gradient_probe(SimpleNamespace(), enabled=True)
    result = probe.compare((), ())
    assert all(not role["module_found"] for role in result["roles"].values())
    with pytest.raises(ValueError, match="snapshot"):
        probe.compare((None,), ())


def test_scalar_and_many_parameter_selection_stay_within_budget():
    model = make_model()
    model.memory_encoder = nn.ParameterList([nn.Parameter(torch.ones(())) for _ in range(20)])
    probe = probes.make_gradient_probe(model, enabled=True)
    names = [target.name for target in probe.targets if target.role == "history_encoder"]
    assert names == ["0", "1", "18", "19"]
    result = probe.compare(probe.capture(), probe.capture())
    assert result["snapshot_value_bytes_upper_bound"] <= 1024


@pytest.mark.parametrize("enabled,device", [(False, "cuda"), (True, "cpu")])
def test_host_allocator_disabled_or_cpu_does_not_call_api(monkeypatch, enabled, device):
    monkeypatch.setattr(torch.cuda.memory, "host_memory_stats", lambda: pytest.fail("unexpected CUDA API"))
    assert probes.cuda_host_allocator_stats(enabled=enabled, device=torch.device(device)) is None


def test_host_allocator_reads_present_finite_fields_only(monkeypatch):
    monkeypatch.setattr(torch.cuda.memory, "host_memory_stats", lambda: {
        "allocated_bytes.current": 2**30, "active_bytes.current": 123,
        "num_host_alloc": 3, "host_alloc_time.total": 1.25,
        "host_free_time.avg": float("inf"), "active_bytes.peak": float("nan"),
        "irrelevant": 99, "num_host_free": True,
    })
    result = probes.cuda_host_allocator_stats(enabled=True, device=torch.device("cuda"))
    assert result["status"] == "ok"
    assert result["stats"] == {"allocated_bytes.current": 2**30, "active_bytes.current": 123,
                               "num_host_alloc": 3, "host_alloc_time.total": 1.25}
    assert result["timing_unit"] == "microseconds"


def test_host_allocator_missing_or_failure_is_nonfatal(monkeypatch):
    monkeypatch.setattr(torch.cuda.memory, "host_memory_stats", None)
    assert probes.cuda_host_allocator_stats(enabled=True, device=torch.device("cuda"))["status"] == "unsupported"

    def fail():
        raise RuntimeError("diagnostic API failure")

    monkeypatch.setattr(torch.cuda.memory, "host_memory_stats", fail)
    result = probes.cuda_host_allocator_stats(enabled=True, device=torch.device("cuda"))
    assert result == {"status": "error", "error_type": "RuntimeError"}


def test_train_step_samples_before_and_after_prefix_vjp_before_optimizer(monkeypatch):
    import guipilot.training.qwen_lora_resident_training as training
    from guipilot.data import GuiTextPairBatch
    from guipilot.training.schedule import TrainingScheduleConfig

    model = make_model()
    model.qwen.lm_head = nn.Linear(1, 32, bias=False)
    for parameter in model.memory_encoder.parameters():
        parameter.grad = torch.ones_like(parameter)  # direct gradients from earlier microsteps
    for parameter in model.qwen.model.visual.parameters():
        parameter.grad = torch.full_like(parameter, 7)  # must survive unchanged during history replay
    hidden = torch.ones((1, 2, 1), requires_grad=True)
    batch = GuiTextPairBatch(
        input_ids=torch.tensor([[10, 11]]), labels=torch.tensor([[-100, 11]]),
        attention_mask=torch.ones((1, 2), dtype=torch.long), context_lengths=(1,),
        target_lengths=(1,), target_chunk_starts=(0,),
    )
    parameters = [*model.memory_encoder.parameters(), *model.qwen.model.visual.parameters(),
                  model.qwen.model.language_model.lora_a, model.qwen.model.language_model.lora_b]
    events = []

    class Optimizer:
        param_groups = [{"params": parameters}]
        last_update = SimpleNamespace(updated_params=1)
        state_tensor_count = 0
        state_numel = 0

        def step(self, **_kwargs):
            events.append("optimizer")
            torch.testing.assert_close(model.memory_encoder.weight.grad,
                                       torch.full_like(model.memory_encoder.weight, 3))

        def zero_grad(self, **_kwargs):
            for parameter in parameters:
                parameter.grad = None

    monkeypatch.setattr(training, "prepare_qwen_training_inputs", lambda *args, **kwargs: (hidden, None))
    positions = torch.arange(2).unsqueeze(0)
    monkeypatch.setattr(training, "split_qwen_text_and_rope_position_ids", lambda **kwargs: (positions, positions))
    monkeypatch.setattr(training, "qwen_rotary_position_embeddings", lambda *args: (None, None))
    monkeypatch.setattr(training, "run_qwen_checkpointed_chunks", lambda **kwargs: kwargs["hidden_states"])
    monkeypatch.setattr(training, "qwen_final_norm", lambda _model, states: states)
    monkeypatch.setattr(training, "masked_causal_lm_loss_from_hidden", lambda states, *args, **kwargs: states.sum())

    def replay():
        events.append("prefix_vjp")
        (model.memory_encoder.weight.sum() * 2 + model.qwen.model.language_model.lora_b.sum() * 5).backward()

    result = training.qwen_train_step_once(
        model=model, manager=SimpleNamespace(reset_execution_state=lambda: None),
        schedule=TrainingScheduleConfig(num_layers=1, resident_bucket_slots=1,
            checkpoint_recompute_layers=1, layer_types=("full_attention",)),
        checkpoint_recompute_layers=1, device=torch.device("cpu"), batch=batch,
        resident_optimizer=Optimizer(), all_layer_types=("full_attention",),
        profiler=training._TrainStepProfiler(enabled=True, device=torch.device("cpu")),
        reset_resident_gradients=False, gradient_accumulation_supervised_tokens=1,
        before_resident_optimizer_step=replay,
    )
    assert events == ["prefix_vjp", "optimizer"]
    roles = result.gradient_probes["roles"]
    assert roles["history_encoder"]["before"]["sampled_nonzero"] is True
    assert roles["history_encoder"]["sampled_delta_nonzero"] is True
    assert roles["native_vision"]["sampled_delta_nonzero"] is False
    assert roles["text_lora"]["sampled_delta_nonzero"] is True
    assert all(parameter.grad is None for parameter in parameters)
