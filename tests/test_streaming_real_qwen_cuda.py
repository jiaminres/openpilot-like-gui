"""Tiny *actual* Qwen Flash/FLA integration, without vision/checkpoint files.

This is intentionally separate from the algebra-only TinyLayer oracles. All
decoder math uses the project's real dense text model and installed kernels.
Only multimodal input preparation is reduced to its real text embedding.
"""
import copy
import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from guipilot.models import qwen3_5_moe_local as local
from guipilot.training import qwen_lora_resident_training as core
from guipilot.training.cpu_cache_bank import CacheBoundaryId
from guipilot.training.layer_residency_layout import plan_layer_residency
from guipilot.training.layers import parameter_layer_index
from guipilot.training.parameter_residency import ParameterBucketResidentManager
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.qwen_streaming_cache import StreamingCacheRuntime
from guipilot.training.schedule import TrainingScheduleConfig
from guipilot.training.resident_gradient_arena import ResidentGradientArena


class TextOnlyQwen(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = local.GuiPilotQwen3_5MoeTextModel(config)

    def get_input_embeddings(self):
        return self.model.language_model.embed_tokens


class TextOnlyRoot(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.qwen = TextOnlyQwen(config)


def tiny_config():
    return local.LocalQwen3_5MoeTextConfig({
        "model_type": "qwen3_5_text", "dtype": "bfloat16", "vocab_size": 64,
        "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 32,
        "linear_value_head_dim": 32, "linear_num_key_heads": 1,
        "linear_num_value_heads": 2, "max_position_embeddings": 128,
        "layer_types": ["linear_attention", "full_attention"],
        "attention_dropout": 0.0, "attention_bias": False,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0,
                            "partial_rotary_factor": 1.0, "mrope_section": [6, 5, 5]},
    })


def history_batch(start, end):
    ids = torch.tensor([list(range(start, end))], dtype=torch.long)
    return SimpleNamespace(input_ids=ids, attention_mask=torch.ones_like(ids))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="real Flash/FLA requires CUDA")
@pytest.mark.parametrize("flat_parameter_gradients", [False, True])
@pytest.mark.parametrize("shared_history", [
    False, True, pytest.param("packed", marks=pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
        reason="MXFP8 packed cache requires SM120")),
])
@pytest.mark.parametrize("resident_layers", [1, 2])
@pytest.mark.parametrize("force_private_phase_trim", [False, True])
@pytest.mark.parametrize("weighted_loss", [pytest.param(False, id="uniform-mass"),
                                          pytest.param(True, id="inverse-mass")])
def test_actual_qwen_flash_fla_nonempty_prefix_flush_matches_connected_bf16(
    monkeypatch, record_property, flat_parameter_gradients, shared_history, resident_layers, force_private_phase_trim,
    weighted_loss,
):
    assert local.flash_attn_func is not None and local.chunk_gated_delta_rule is not None
    assert local.causal_conv1d_fn is not None
    torch.manual_seed(83)
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    calls = {"flash": 0, "flash_varlen": 0, "fla_chunk": 0,
             "fla_initial_state_backward": 0, "causal_conv": 0}
    for symbol, label in (("flash_attn_func", "flash"), ("flash_attn_varlen_func", "flash_varlen"),
                          ("causal_conv1d_fn", "causal_conv")):
        original = getattr(local, symbol)
        def counted(*args, original=original, label=label, **kwargs):
            calls[label] += 1
            return original(*args, **kwargs)
        monkeypatch.setattr(local, symbol, counted)
    original_chunk = local.chunk_gated_delta_rule
    def counted_chunk(*args, **kwargs):
        calls["fla_chunk"] += 1
        initial = kwargs.get("initial_state")
        if torch.is_grad_enabled() and initial is not None and initial.requires_grad:
            calls["fla_initial_state_backward"] += 1
        return original_chunk(*args, **kwargs)
    monkeypatch.setattr(local, "chunk_gated_delta_rule", counted_chunk)

    config = tiny_config()
    reference = TextOnlyRoot(config).to(dtype=torch.bfloat16)
    # Keep a measurable, stable recurrent path instead of a random near-zero
    # decay from a large A_log. These remain frozen real model parameters.
    with torch.no_grad():
        linear = reference.qwen.model.language_model.layers[0].linear_attn
        linear.A_log.fill_(-2)
        linear.dt_bias.zero_()
    reference.requires_grad_(False)
    reference.qwen.get_input_embeddings().weight.requires_grad_(True)
    target = copy.deepcopy(reference)
    names = tuple(name for name, _param in reference.named_parameters() if parameter_layer_index(name) is not None)
    store = CpuMasterParameterStore.from_model(reference, names=names, dtype=torch.bfloat16, bucket_by_layer=True)
    schedule = core.derive_layer_resident_schedule(TrainingScheduleConfig(
        num_layers=2, max_resident_layers=resident_layers, gradient_accumulation_steps=2,
        layer_types=config.layer_types), store)
    parameter_layout = plan_layer_residency(store, resident_layers)
    reference.to("cuda")
    target.to("cuda")
    store.evict_from_model(target, store.names)
    pool = core.build_shared_parameter_transfer_pool(target, store, resolved_schedule=schedule, target_device=torch.device("cuda"))
    manager = ParameterBucketResidentManager(target, schedule, store, device="cuda", parameter_transfer_pool=pool)
    engine = StreamingCacheRuntime.for_runtime(
        target, manager, schedule, parameter_layout, max_tokens=32,
        device="cuda", dtype=torch.bfloat16, packed_kv=shared_history == "packed")
    engine.shared_prefix_attention_enabled = bool(shared_history)
    private_trims = []
    if force_private_phase_trim:
        def forced_private_trim(stage):
            private_trims.append(stage)
            core.release_idle_training_phase_cache(torch.device("cuda"), minimum_idle_bytes=1)
        monkeypatch.setattr(engine, "_trim_private_checkpoint_scratch", forced_private_trim)
    parameter_grad_arena = (ResidentGradientArena.from_model(target, device=torch.device("cuda"), persistent=True)
                            if flat_parameter_gradients else None)
    gradient_pointers = ({} if parameter_grad_arena is None else {
        name: slot.root.data_ptr() for name, slot in parameter_grad_arena._slots.items()})
    # This removes ONLY multimodal input plumbing, not decoder/kernel math.
    monkeypatch.setattr(core, "prepare_qwen_training_inputs", lambda model, batch, *, input_ids, **_kwargs: (
        model.qwen.get_input_embeddings()(input_ids), None))
    arena_pointers = (engine.arena.value_arena.data_ptr(), engine.arena.grad_arena.data_ptr())
    feedback = []
    original_add = engine.bank.add_layer_grads
    def add_feedback(boundary, layer, mapping):
        feedback.append((layer, {name: float(value.float().norm()) for name, value in mapping.items()}))
        return original_add(boundary, layer, mapping)
    monkeypatch.setattr(engine.bank, "add_layer_grads", add_feedback)
    readout = torch.linspace(-.2, .3, config.hidden_size, device="cuda")/math.sqrt(config.hidden_size)
    reference_losses = []
    actual_losses = []
    forward_errors = []
    target_weights = (.001, 1.504, .02, 2.0) if weighted_loss else (1., 1., 1., 1.)
    target_mass = math.fsum(target_weights)
    try:
        engine.begin_window(0)
        first = CacheBoundaryId(0, 4, 4, 0)
        engine.prefill(history_batch(0, 4), first)
        if shared_history == "packed":
            root = engine.bank.read_layer(first, 1)
            assert root["full_key"].dtype == root["full_value"].dtype == torch.float8_e4m3fn
            assert root["full_key_scale"].shape == root["full_value_scale"].shape == (4, 1)
            assert root["full_key_scale"].dtype == root["full_value_scale"].dtype == torch.float32
        for step, rows in enumerate(((4, 5), (6, 7))):
            base = engine.base
            branches = [list(range(base.token_count, row))+[32+row] for row in rows]
            width = max(map(len, branches))
            ids = torch.zeros((2, width), dtype=torch.long, device="cuda")
            mask = torch.zeros_like(ids)
            for index, values in enumerate(branches):
                ids[index, :len(values)] = torch.tensor(values, device="cuda")
                mask[index, :len(values)] = 1
            new = CacheBoundaryId(0, 5, 5, 0) if step == 0 else None
            transaction = engine.bank.begin(new, base) if new is not None else None
            embeddings = target.qwen.get_input_embeddings()(ids)
            text_positions, rope_positions = core.split_qwen_text_and_rope_position_ids(
                position_ids=None, batch_size=2, seq_len=width, device=torch.device("cuda"),
                position_offset=base.token_count)
            rope = core.qwen_rotary_position_embeddings(target.qwen.model.language_model, embeddings, rope_positions)
            hidden, _seed = engine.run_layers(
                embeddings, base=base, attention_mask=mask, position_ids=text_positions,
                position_embeddings=rope, transaction=transaction, commit_row=1)
            hidden = target.qwen.model.language_model.norm(hidden)
            row_losses = []
            for index, row in enumerate(rows):
                full_ids = torch.tensor([list(range(row))+[32+row]], device="cuda")
                expected = reference.qwen.model.language_model(
                    input_ids=full_ids, attention_mask=torch.ones_like(full_ids), use_cache=False).last_hidden_state[0, -1]
                actual = hidden[index, len(branches[index])-1]
                error = float((actual.detach().float()-expected.detach().float()).abs().max())
                forward_errors.append(error)
                # BF16 split cached vs connected recurrence is not bitwise.
                if shared_history == "packed":
                    assert (actual.float()-expected.float()).norm()/expected.float().norm() < .10
                else:
                    torch.testing.assert_close(actual.float(), expected.float(), rtol=.035, atol=.035)
                goal = .15*math.sin(row)
                coefficient = target_weights[2 * step + index] / target_mass
                row_losses.append(((actual.float()*readout).sum()-goal).square() * coefficient)
                reference_losses.append(((expected.float()*readout).sum()-goal).square() * coefficient)
            loss = sum(row_losses)
            assert torch.isfinite(loss)
            actual_losses.append(float(loss.detach()))
            loss.backward()
            if transaction is not None:
                transaction.publish()
                engine.transitions[new] = (base, history_batch(base.token_count, new.token_count))
                engine.base = new
            assert (engine.arena.value_arena.data_ptr(), engine.arena.grad_arena.data_ptr()) == arena_pointers
        engine.flush()
        if force_private_phase_trim:
            assert "forward" in private_trims and "backward" in private_trims
        if parameter_grad_arena is not None:
            assert parameter_grad_arena.parameter_count == 1
            assert parameter_grad_arena.storage_count == 1
            assert {name: slot.root.data_ptr() for name, slot in parameter_grad_arena._slots.items()} == gradient_pointers
            gradient_slot = next(iter(parameter_grad_arena._slots.values())).root
            assert target.qwen.get_input_embeddings().weight.grad.data_ptr() == gradient_slot.data_ptr()
        sum(reference_losses).backward()
        actual_gradient = target.qwen.get_input_embeddings().weight.grad.float()
        expected_gradient = reference.qwen.get_input_embeddings().weight.grad.float()
        assert torch.isfinite(actual_gradient).all() and actual_gradient.abs().sum() > 0
        assert all(torch.isfinite(torch.tensor(value)) for _, mapping in feedback for value in mapping.values())
        linear_feedback = [mapping for layer, mapping in feedback if layer == 0]
        assert any(mapping["linear_conv"] > 0 for mapping in linear_feedback)
        assert any(mapping["linear_recurrent"] > 0 for mapping in linear_feedback)
        # Prefix-only metrics make a broken historical gradient visible even
        # when current-token embedding gradients dominate the full table.
        relative = float((actual_gradient-expected_gradient).norm()/expected_gradient.norm())
        prefix_actual, prefix_expected = actual_gradient[:7].flatten(), expected_gradient[:7].flatten()
        prefix_relative = float((prefix_actual-prefix_expected).norm()/prefix_expected.norm())
        cosine = float(F.cosine_similarity(actual_gradient.flatten(), expected_gradient.flatten(), dim=0))
        prefix_cosine = float(F.cosine_similarity(prefix_actual, prefix_expected, dim=0))
        assert prefix_expected.norm() > 1e-7
        assert relative < .10 and cosine > .99
        assert prefix_relative < .15 and prefix_cosine > .98
        assert calls["flash"]+calls["flash_varlen"] > 0
        assert calls["fla_chunk"] > 0 and calls["fla_initial_state_backward"] > 0
        assert calls["causal_conv"] > 0
        if shared_history:
            assert engine.shared_prefix_attention_calls > 0
            assert engine.dynamic_linear_norm_calls > 0
            assert engine.dynamic_norm_gate_calls > 0
        else:
            assert engine.dynamic_linear_norm_calls == 0
            assert engine.dynamic_norm_gate_calls == 0
        assert engine.root_replay_memory["entry"]["count"] == 1
        assert "forward" not in engine.root_replay_memory
        assert engine.root_replay_memory["backward"]["count"] == math.ceil(2/resident_layers)
        assert engine.history_stats["rebuild_tokens"] == 0
        assert engine.history_stats["segment_vjps"] == 2 * math.ceil(2/resident_layers)
        assert not engine._history_inputs
        peak = torch.cuda.max_memory_allocated()-baseline
        assert peak < 1024**3
        for name, value in {**calls, "relative_gradient_l2": relative,
                            "prefix_relative_gradient_l2": prefix_relative,
                            "gradient_cosine": cosine, "prefix_gradient_cosine": prefix_cosine,
                            "maximum_forward_abs_error": max(forward_errors),
                            "loss": sum(actual_losses), "peak_torch_allocated_delta_bytes": peak,
                            "resident_parameter_gradient_arena": flat_parameter_gradients,
                            "shared_prefix_attention": shared_history,
                            "dynamic_linear_norm_calls": engine.dynamic_linear_norm_calls,
                            "dynamic_norm_gate_calls": engine.dynamic_norm_gate_calls,
                            "resident_layers": resident_layers,
                            "cache_arena_bytes": engine.arena.allocated_bytes}.items():
            record_property(name, value)
    finally:
        engine.close()
        manager.close()
        pool.close()
        if parameter_grad_arena is not None:
            parameter_grad_arena.close()
