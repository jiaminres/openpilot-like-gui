import pytest

from guipilot.training import (
  DEFAULT_QWEN36_LAYER_TYPES,
  TrainingScheduleConfig,
  estimate_h2d_staging_slot_layers,
  estimate_resident_parameter_slot_layers,
)


def test_default_training_windows_match_confirmed_plan():
  config = TrainingScheduleConfig()
  windows = config.windows()

  assert [window.layer_indices for window in windows] == [(index,) for index in range(40)]
  assert all(window.steps == 100 for window in windows)
  assert config.gpu_resident_chunk_layers == 1
  assert config.checkpoint_recompute_layers == 4
  assert config.h2d_prefetch_distance_layers == 1
  assert config.backbone_prefetch_layers == 1
  assert estimate_resident_parameter_slot_layers(config) == 1


def test_qwen36_layer_type_pattern():
  full_attention = [index for index, layer_type in enumerate(DEFAULT_QWEN36_LAYER_TYPES) if layer_type == "full_attention"]
  linear_attention = [
    index for index, layer_type in enumerate(DEFAULT_QWEN36_LAYER_TYPES) if layer_type == "linear_attention"
  ]

  assert full_attention == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
  assert len(linear_attention) == 30


def test_schedule_rejects_non_multiple_gradient_bucket():
  with pytest.raises(ValueError):
    TrainingScheduleConfig(gradient_bucket_layers=6).validate()


def test_schedule_splits_residency_and_checkpoint_recompute_layers():
  config = TrainingScheduleConfig(gpu_resident_chunk_layers=1, checkpoint_recompute_layers=4)

  config.validate()

  assert config.gpu_resident_chunk_layers == 1
  assert config.checkpoint_recompute_layers == 4
  assert config.backbone_prefetch_layers == 1
  assert estimate_resident_parameter_slot_layers(config) == 1


def test_schedule_resident_and_h2d_stage_capacity_follow_resident_chunk_only():
  config = TrainingScheduleConfig(
    train_layer_window_size=6,
    gpu_resident_chunk_layers=3,
    checkpoint_recompute_layers=4,
    h2d_prefetch_distance_layers=5,
  )

  config.validate()

  assert estimate_resident_parameter_slot_layers(config) == 3
  assert estimate_h2d_staging_slot_layers(config) == 3


def test_schedule_legacy_backbone_prefetch_alias_fills_both_chunk_sizes():
  config = TrainingScheduleConfig(backbone_prefetch_layers=2)

  config.validate()

  assert config.gpu_resident_chunk_layers == 2
  assert config.checkpoint_recompute_layers == 2
  assert config.backbone_prefetch_layers == 2


def test_schedule_rejects_combining_legacy_alias_with_new_chunk_args():
  with pytest.raises(ValueError, match="deprecated alias"):
    TrainingScheduleConfig(
      gpu_resident_chunk_layers=3,
      checkpoint_recompute_layers=4,
      backbone_prefetch_layers=2,
    )


def test_schedule_rejects_nonpositive_chunk_sizes():
  with pytest.raises(ValueError, match="gpu_resident_chunk_layers"):
    TrainingScheduleConfig(gpu_resident_chunk_layers=0).validate()
  with pytest.raises(ValueError, match="checkpoint_recompute_layers"):
    TrainingScheduleConfig(checkpoint_recompute_layers=0).validate()
  with pytest.raises(ValueError, match="h2d_prefetch_distance_layers"):
    TrainingScheduleConfig(h2d_prefetch_distance_layers=0).validate()
