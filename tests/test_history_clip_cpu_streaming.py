"""CPU-authoritative pixels and owned replay slices; CUDA cases run separately."""
import copy
import gc
from types import SimpleNamespace
import weakref

import pytest
import torch
import torch.nn.functional as F

from guipilot.data.text_pair import GuiTextPairBatch, build_continuous_prefix_replay_batch
from guipilot.models import openpilot_like_vision as vision
from guipilot.models.openpilot_like_vision import (
    OpenpilotLikeVisionConfig, OpenpilotLikeVisionEncoder,
    VisualMemoryBridge, VisualMemoryBridgeConfig,
)
from guipilot.training import qwen_lora_resident_training as core


def small_config(chunk=2):
    return OpenpilotLikeVisionConfig(image_height=32, image_width=64,
        stem_channels=4, stage0_blocks=1, stage1_channels=8, stage1_blocks=1,
        stage2_channels=8, stage2_blocks=1, stage2_heads=2,
        stage3_channels=8, stage3_blocks=1, stage3_heads=2,
        output_hidden_dim=16, encoder_mlp_dim=32, training_clip_chunk_size=chunk)


def bridge():
    return VisualMemoryBridge(VisualMemoryBridgeConfig(
        memory_hidden_dim=16, qwen_hidden_dim=8, bridge_hidden_dim=12))


def batch_fixture():
    ids = torch.tensor([[11, 12, 13, 21, 22, 23, 24, 31],
                        [11, 12, 13, 21, 25, 26, 27, 32]])
    labels = torch.full_like(ids, -100)
    labels[:, -1] = ids[:, -1]
    return GuiTextPairBatch(input_ids=ids, labels=labels, attention_mask=torch.ones_like(ids),
        context_lengths=(7, 7), target_lengths=(1, 1), target_chunk_starts=(0, 0),
        history_clips=torch.arange(2*4*6*2*2, dtype=torch.int64).to(torch.uint8).reshape(2, 4, 6, 2, 2),
        frame_indices=torch.arange(8).reshape(2, 4), mm_token_type_ids=torch.zeros_like(ids, dtype=torch.int32),
        continuous_prefix_lengths=(3, 3), continuous_suffix_lengths=(5, 5),
        current_context_suffix_lengths=(4, 4), continuous_prefix_history_lengths=(3, 3),
        continuous_suffix_history_lengths=(0, 1), continuous_safe_commit_lengths=(3, 5),
        continuous_safe_commit_history_lengths=(3, 4), loaded_history_start_lengths=(0, 0),
        continuous_segment_ids=(0, 0))


def owner(tensor):
    return tensor if tensor._base is None else tensor._base


def test_prefix_and_delta_own_minimal_storage_and_release_parent_without_gc():
    def create():
        original = batch_fixture()
        references = [weakref.ref(owner(tensor)) for tensor in
                      (original.history_clips, original.input_ids, original.frame_indices)]
        # Both requested views are already contiguous; contiguous() would be
        # a no-op and keep the B2 owner alive.
        assert original.history_clips[0:1, :3].is_contiguous()
        assert original.history_clips[1:2, 3:4].is_contiguous()
        prefix = build_continuous_prefix_replay_batch(original)
        delta = core.build_qwen_safe_commit_delta_replay_batch(original,
            boundary=SimpleNamespace(sample_index=1, total_token_count=5, suffix_token_count=2,
                history_count=4, suffix_history_count=1),
            base_identity=SimpleNamespace(token_count=3, history_count=3, segment_id=0, parameter_version=0))
        torch.testing.assert_close(prefix.history_clips, original.history_clips[0:1, :3])
        torch.testing.assert_close(delta.history_clips, original.history_clips[1:2, 3:4])
        assert delta.input_ids.tolist() == [[21, 25]]
        for result in (prefix, delta):
            for tensor in (result.history_clips, result.frame_indices, result.input_ids,
                           result.attention_mask, result.mm_token_type_ids):
                assert tensor.untyped_storage().nbytes() == tensor.numel()*tensor.element_size()
                assert tensor.storage_offset() == 0
                assert tensor.untyped_storage().data_ptr() != original.history_clips.untyped_storage().data_ptr()
        original.history_clips.zero_()
        assert torch.count_nonzero(prefix.history_clips) and torch.count_nonzero(delta.history_clips)
        return prefix, delta, references
    enabled = gc.isenabled()
    gc.disable()
    try:
        prefix, delta, references = create()
        assert all(reference() is None for reference in references)
        assert prefix.history_clips.shape == (1, 3, 6, 2, 2)
        assert delta.history_clips.shape == (1, 1, 6, 2, 2)
    finally:
        if enabled:
            gc.enable()


def test_prepare_inputs_does_not_upload_complete_history_before_encoder(monkeypatch):
    batch = batch_fixture()
    embedding = torch.nn.Embedding(64, 2)
    model = SimpleNamespace(qwen=SimpleNamespace(get_input_embeddings=lambda: embedding))
    captured = {}
    def prepared(_model, **kwargs):
        captured.update(kwargs)
        return torch.zeros((2, 8, 2)), None
    monkeypatch.setattr(core, "prepare_gui_vla_inputs_embeds", prepared)
    core.prepare_qwen_training_inputs(model, batch, input_ids=batch.input_ids,
        attention_mask=batch.attention_mask, device=torch.device("meta"), cache_params=None, position_offset=0)
    assert captured["history_clips"] is batch.history_clips
    assert captured["history_clips"].device.type == "cpu"
    assert captured["history_clips"].dtype == torch.uint8
    assert captured["frame_indices"].device.type == "meta"


@pytest.mark.parametrize("floating", [False, True])
def test_cpu_chunk_upload_matches_full_encoder_bridge_and_all_gradients(floating):
    torch.manual_seed(21)
    current = OpenpilotLikeVisionEncoder(small_config()).double()
    reference = OpenpilotLikeVisionEncoder(small_config(chunk=0)).double()
    reference.load_state_dict(current.state_dict())
    current_bridge, reference_bridge = bridge().double(), bridge().double()
    reference_bridge.load_state_dict(current_bridge.state_dict())
    history = torch.randint(0, 256, (2, 3, 6, 32, 64), dtype=torch.uint8)
    if floating:
        history = history.double().div(127.5).sub(1).requires_grad_()
    reference_history = history.detach().clone().requires_grad_(floating)
    indices = torch.arange(6).reshape(2, 3)
    actual = current_bridge(current(history), indices)
    expected = reference_bridge(reference(reference_history), indices)
    torch.testing.assert_close(actual, expected, rtol=1e-7, atol=1e-8)
    probe = torch.linspace(-1, 1, 8, dtype=torch.float64)
    (actual*probe).sum().backward()
    (expected*probe).sum().backward()
    for actual_model, expected_model in ((current, reference), (current_bridge, reference_bridge)):
        for (name, actual_param), (_, expected_param) in zip(actual_model.named_parameters(), expected_model.named_parameters(), strict=True):
            assert actual_param.grad is not None and expected_param.grad is not None, name
            torch.testing.assert_close(actual_param.grad, expected_param.grad, rtol=2e-6, atol=1e-8)
    if floating:
        torch.testing.assert_close(history.grad, reference_history.grad, rtol=2e-6, atol=1e-8)


def test_history_checkpoint_saves_cpu_chunks_and_zero_length_device_anchor(monkeypatch):
    encoder = OpenpilotLikeVisionEncoder(small_config(chunk=2))
    original = vision.checkpoint
    observed = []
    def checkpoint(function, chunk, anchor, **kwargs):
        observed.append((tuple(chunk.shape), chunk.device, chunk.dtype, anchor.device, anchor.numel()))
        assert kwargs["use_reentrant"] is False
        return original(function, chunk, anchor, **kwargs)
    monkeypatch.setattr(vision, "checkpoint", checkpoint)
    pixels = torch.randint(0, 256, (1, 5, 6, 32, 64), dtype=torch.uint8)
    encoder(pixels).sum().backward()
    assert [shape[0] for shape, *_rest in observed] == [2, 2, 1]
    assert all(device.type == "cpu" and dtype == torch.uint8 and count == 0
               for _shape, device, dtype, _anchor_device, count in observed)


def add_dropout(encoder):
    original = encoder._forward_flat
    def dropout(chunk, *, compute_dtype):
        return F.dropout(original(chunk, compute_dtype=compute_dtype), p=.25, training=True)
    encoder._forward_flat = dropout


def test_cpu_checkpoint_preserves_dropout_rng_and_parameter_gradients():
    torch.manual_seed(31)
    current = OpenpilotLikeVisionEncoder(small_config(chunk=2))
    reference = copy.deepcopy(current)
    add_dropout(current)
    add_dropout(reference)
    # Same chunk partition, but a connected reference with no activation
    # checkpoint recomputation. Advancing global RNG must not alter replay.
    reference._forward_flat_checkpointed = lambda value, *, compute_dtype: reference._forward_flat(value, compute_dtype=compute_dtype)
    pixels = torch.randint(0, 256, (1, 5, 6, 32, 64), dtype=torch.uint8)
    torch.manual_seed(127)
    actual = current(pixels)
    torch.manual_seed(127)
    expected = reference(pixels)
    torch.testing.assert_close(actual, expected)
    torch.rand(73)
    probe = torch.linspace(-1, 1, 16)
    (actual*probe).sum().backward()
    (expected*probe).sum().backward()
    for (_, actual_param), (_, expected_param) in zip(current.named_parameters(), reference.named_parameters(), strict=True):
        torch.testing.assert_close(actual_param.grad, expected_param.grad, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="run only after production worker has stopped")
@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize("model_dtype", [torch.float32, torch.bfloat16])
def test_cuda_cpu_source_vs_gpu_source_encoder_bridge_forward_and_gradients(floating, model_dtype):
    torch.manual_seed(23)
    current = OpenpilotLikeVisionEncoder(small_config(chunk=2)).to(device="cuda", dtype=model_dtype)
    reference = copy.deepcopy(current)
    current_bridge = bridge().to(device="cuda", dtype=model_dtype)
    reference_bridge = copy.deepcopy(current_bridge)
    history_cpu = torch.randint(0, 256, (2, 3, 6, 32, 64), dtype=torch.uint8)
    if floating:
        history_cpu = history_cpu.float().div(127.5).sub(1).requires_grad_()
    history_gpu = history_cpu.detach().cuda().requires_grad_(floating)
    indices = torch.arange(6, device="cuda").reshape(2, 3)
    saved_metadata = []
    def pack(tensor):
        saved_metadata.append((tensor.device.type, tuple(tensor.shape), tensor.dtype))
        return tensor.detach()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        actual = current_bridge(current(history_cpu), indices)
    expected = reference_bridge(reference(history_gpu), indices)
    tolerance = ({"rtol": .03, "atol": .003} if model_dtype == torch.bfloat16
                 else {"rtol": 2e-4, "atol": 2e-5})
    torch.testing.assert_close(actual, expected, **tolerance)
    probe = torch.linspace(-1, 1, 8, device="cuda")
    (actual*probe).sum().backward()
    (expected*probe).sum().backward()
    pixels = tuple(history_cpu.shape[-3:])
    assert pixels == (6, 32, 64)
    assert not any(device == "cuda" and len(shape) == 4 and shape[1:] == pixels
                   for device, shape, _dtype in saved_metadata)
    saved = [(shape, dtype) for device, shape, dtype in saved_metadata
             if device == "cpu" and len(shape) == 4 and shape[1:] == pixels]
    assert saved == [((2, *pixels), history_cpu.dtype)] * 3
    for actual_model, expected_model in ((current, reference), (current_bridge, reference_bridge)):
        for (_, actual_param), (_, expected_param) in zip(actual_model.named_parameters(), expected_model.named_parameters(), strict=True):
            torch.testing.assert_close(actual_param.grad, expected_param.grad, **tolerance)
    if floating:
        torch.testing.assert_close(history_cpu.grad, history_gpu.grad.cpu(), **tolerance)
        assert F.cosine_similarity(history_cpu.grad.flatten(), history_gpu.grad.cpu().flatten(), dim=0) > .999


@pytest.mark.skipif(not torch.cuda.is_available(), reason="run only after production worker has stopped")
def test_cuda_cpu_source_checkpoint_preserves_dropout_rng_with_device_anchor():
    torch.manual_seed(29)
    current = OpenpilotLikeVisionEncoder(small_config(chunk=2)).cuda()
    reference = copy.deepcopy(current)
    add_dropout(current)
    add_dropout(reference)
    history_cpu = torch.randint(0, 256, (1, 5, 6, 32, 64), dtype=torch.uint8)
    history_gpu = history_cpu.cuda()
    torch.cuda.manual_seed(125)
    actual = current(history_cpu)
    torch.cuda.manual_seed(125)
    expected = reference(history_gpu)
    torch.testing.assert_close(actual, expected)
    torch.rand(71, device="cuda")  # Recompute must use each chunk's saved RNG.
    probe = torch.linspace(-1, 1, 16, device="cuda")
    (actual*probe).sum().backward()
    torch.rand(83, device="cuda")
    (expected*probe).sum().backward()
    for (_, actual_param), (_, expected_param) in zip(current.named_parameters(), reference.named_parameters(), strict=True):
        torch.testing.assert_close(actual_param.grad, expected_param.grad, rtol=1e-3, atol=1e-4)
