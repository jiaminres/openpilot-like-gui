"""Bounded eval history encoding without changing mode, order, or gradients."""
from contextlib import nullcontext
from dataclasses import replace

import pytest
import torch

from guipilot.models import openpilot_like_vision as vision_module
from guipilot.models.openpilot_like_vision import (
    OpenpilotLikeVisionConfig,
    OpenpilotLikeVisionEncoder,
)


@pytest.fixture(autouse=True)
def _small_cpu_thread_pool():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _config(chunk_size):
    return OpenpilotLikeVisionConfig(
        image_height=32, image_width=64,
        stem_channels=2, stage0_blocks=1,
        stage1_channels=4, stage1_blocks=1,
        stage2_channels=4, stage2_blocks=1, stage2_heads=1,
        stage3_channels=4, stage3_blocks=1, stage3_heads=1,
        output_hidden_dim=8, encoder_mlp_dim=12,
        training_clip_chunk_size=chunk_size,
    )


def _record_stem_rows(encoder, target):
    def record(module, arguments):
        values, = arguments
        assert not encoder.training and not module.training
        assert values.device == module.weight.device
        assert values.dtype == module.weight.dtype
        target.append(int(values.shape[0]))
    return encoder.stem.register_forward_pre_hook(record)


@pytest.mark.parametrize("mode", ["no_grad", "inference_mode"])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
@pytest.mark.parametrize("noncontiguous", [False, True])
def test_eval_bounds_each_chunk_and_preserves_full_batch_values(mode, dtype, noncontiguous, monkeypatch):
    torch.manual_seed(431)
    chunked = OpenpilotLikeVisionEncoder(_config(2)).eval()
    unchunked = OpenpilotLikeVisionEncoder(replace(chunked.config, training_clip_chunk_size=0)).eval()
    unchunked.load_state_dict(chunked.state_dict())
    if dtype == torch.uint8:
        history = torch.randint(0, 256, (2, 3, 6, 32, 128 if noncontiguous else 64), dtype=dtype)
    else:
        history = torch.randn(2, 3, 6, 32, 128 if noncontiguous else 64)
    if noncontiguous:
        history = history[..., ::2]
        assert not history.is_contiguous()
    previous = history.clone()
    shapes, full_shapes = [], []
    hook = _record_stem_rows(chunked, shapes)
    full_hook = _record_stem_rows(unchunked, full_shapes)
    monkeypatch.setattr(vision_module, "checkpoint", lambda *args, **kwargs: pytest.fail("eval enabled checkpointing"))
    manager = torch.no_grad if mode == "no_grad" else torch.inference_mode
    with manager():
        actual, expected = chunked(history), unchunked(history)
    hook.remove()
    full_hook.remove()
    assert shapes == [2, 2, 2] and full_shapes == [6]
    assert actual.shape == (2, 3, 8) and not actual.requires_grad
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(history, previous, rtol=0, atol=0)
    assert not chunked.training and not unchunked.training
    assert all(not module.training for module in chunked.modules())
    assert all(parameter.grad is None for parameter in chunked.parameters())
    assert chunked.state_dict().keys() == unchunked.state_dict().keys()
    for name, tensor in chunked.state_dict().items():
        torch.testing.assert_close(tensor, unchunked.state_dict()[name], rtol=0, atol=0)


@pytest.mark.parametrize("shape,expected_shape", [
    ((1, 6, 32, 64), (1, 8)), ((1, 1, 6, 32, 64), (1, 1, 8)),
    ((0, 6, 32, 64), (0, 8)), ((1, 0, 6, 32, 64), (1, 0, 8)),
    ((0, 2, 6, 32, 64), (0, 2, 8)),
])
@pytest.mark.parametrize("chunk_size", [0, 1, 4])
def test_eval_single_and_empty_history_remain_supported(shape, expected_shape, chunk_size):
    encoder = OpenpilotLikeVisionEncoder(_config(chunk_size)).eval()
    seen = []
    hook = _record_stem_rows(encoder, seen)
    with torch.inference_mode():
        result = encoder(torch.zeros(shape))
    hook.remove()
    assert result.shape == expected_shape
    assert seen == [shape[0] if len(shape) == 4 else shape[0] * shape[1]]
    assert not encoder.training


def test_eval_gradient_enabled_chunking_preserves_input_and_all_parameter_gradients():
    torch.manual_seed(432)
    chunked = OpenpilotLikeVisionEncoder(_config(2)).double().eval()
    whole = OpenpilotLikeVisionEncoder(replace(chunked.config, training_clip_chunk_size=0)).double().eval()
    whole.load_state_dict(chunked.state_dict())
    a = torch.randn(2, 3, 6, 32, 64, dtype=torch.float64, requires_grad=True)
    b = a.detach().clone().requires_grad_()
    shapes = []
    hook = _record_stem_rows(chunked, shapes)
    y, expected = chunked(a), whole(b)
    seed = torch.randn_like(y)
    actual_grads = torch.autograd.grad(y, (a, *chunked.parameters()), seed)
    expected_grads = torch.autograd.grad(expected, (b, *whole.parameters()), seed)
    hook.remove()
    assert shapes == [2, 2, 2]
    torch.testing.assert_close(y, expected, rtol=1e-10, atol=1e-11)
    for actual, reference in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, reference, rtol=1e-9, atol=1e-10)
    assert not chunked.training


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("grad_enabled", [False, True])
def test_zero_preserves_whole_batch_and_positive_cap_preserves_clip_order(training, grad_enabled, monkeypatch):
    # An explicit lightweight flat encoder records ordering before any device
    # conversion. Only the chunk scheduling is under test; no large images.
    encoder = OpenpilotLikeVisionEncoder(_config(2))
    encoder.train(training)
    history = torch.arange(5, dtype=torch.float32).view(1, 5, 1, 1, 1).expand(1, 5, 6, 32, 64)
    seen = []

    def flat(values, *, compute_dtype):
        assert values.device.type == "cpu"
        seen.append(values[:, 0, 0, 0].tolist())
        return values[:, 0, 0, 0, None].expand(-1, 8).to(compute_dtype)

    monkeypatch.setattr(encoder, "_forward_flat_checkpointed", flat)
    with nullcontext() if grad_enabled else torch.no_grad():
        result = encoder(history)
    assert seen == [[0., 1.], [2., 3.], [4.]]
    torch.testing.assert_close(result[0, :, 0], torch.arange(5, dtype=result.dtype))
    assert encoder.training == training
    seen.clear()
    encoder.config = replace(encoder.config, training_clip_chunk_size=0)
    encoder(history)
    assert seen == [[0., 1., 2., 3., 4.]]


def test_negative_chunk_size_still_fails_before_any_encoding(monkeypatch):
    encoder = OpenpilotLikeVisionEncoder(_config(-1)).eval()
    monkeypatch.setattr(encoder, "_forward_flat_checkpointed", lambda *args, **kwargs: pytest.fail("invalid config encoded clips"))
    with pytest.raises(ValueError, match="non-negative"):
        encoder(torch.zeros(1, 6, 32, 64))
