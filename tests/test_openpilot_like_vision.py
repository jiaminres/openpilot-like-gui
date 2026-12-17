from dataclasses import replace

import pytest
import torch

from guipilot.models.openpilot_like_vision import (
  NonOverlappingPatchConv2d,
  OpenpilotLikeVisionConfig,
  OpenpilotLikeVisionEncoder,
)


def _small_vision_config() -> OpenpilotLikeVisionConfig:
  return OpenpilotLikeVisionConfig(
    image_height=32,
    image_width=64,
    stem_channels=4,
    stage0_blocks=1,
    stage1_channels=8,
    stage1_blocks=1,
    stage2_channels=8,
    stage2_blocks=1,
    stage2_heads=2,
    stage3_channels=8,
    stage3_blocks=1,
    stage3_heads=2,
    output_hidden_dim=16,
    encoder_mlp_dim=32,
  )


def test_non_overlapping_patch_conv2d_matches_stride_conv2d():
  torch.manual_seed(0)
  optimized = NonOverlappingPatchConv2d(3, 5, kernel_size=2)
  reference = torch.nn.Conv2d(3, 5, kernel_size=2, stride=2)
  reference.load_state_dict(optimized.state_dict())
  x_optimized = torch.randn(2, 3, 8, 10, requires_grad=True)
  x_reference = x_optimized.detach().clone().requires_grad_(True)

  optimized_output = optimized(x_optimized)
  reference_output = reference(x_reference)
  torch.testing.assert_close(optimized_output, reference_output)

  optimized_output.square().mean().backward()
  reference_output.square().mean().backward()
  torch.testing.assert_close(x_optimized.grad, x_reference.grad)
  torch.testing.assert_close(optimized.weight.grad, reference.weight.grad)
  torch.testing.assert_close(optimized.bias.grad, reference.bias.grad)


def test_default_history_encoder_is_single_image_six_channel_and_rejects_old_pairs():
  assert OpenpilotLikeVisionConfig().input_channels == 6
  encoder = OpenpilotLikeVisionEncoder(_small_vision_config())
  with pytest.raises(ValueError, match="Expected 6 channels, got 12"):
    encoder(torch.zeros((1,1,12,32,64),dtype=torch.uint8))


def test_training_clip_chunked_forward_matches_full_batch_and_keeps_gradients():
  torch.manual_seed(0)
  chunked = OpenpilotLikeVisionEncoder(replace(_small_vision_config(), training_clip_chunk_size=1))
  full = OpenpilotLikeVisionEncoder(replace(_small_vision_config(), training_clip_chunk_size=8))
  full.load_state_dict(chunked.state_dict())
  chunked.train()
  full.train()

  history = torch.randint(0, 256, (2, 2, 6, 32, 64), dtype=torch.uint8)
  chunked_output = chunked(history)
  full_output = full(history)

  assert tuple(chunked_output.shape) == (2, 2, 16)
  torch.testing.assert_close(chunked_output, full_output, rtol=1e-4, atol=1e-4)

  chunked_output.sum().backward()
  assert chunked.stem.weight.grad is not None
