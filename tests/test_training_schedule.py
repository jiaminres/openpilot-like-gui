import pytest

from guipilot.training import (
  DEFAULT_QWEN36_LAYER_TYPES,
  TrainingScheduleConfig,
  estimate_h2d_staging_slot_layers,
  estimate_resident_parameter_slot_layers,
)


def test_default_schedule_builds_single_layer_resident_chunks():
  config = TrainingScheduleConfig()
  chunks = config.windows()

  assert [chunk.layer_indices for chunk in chunks] == [(index,) for index in range(40)]
  assert config.gpu_resident_chunk_layers == 1
  assert config.checkpoint_recompute_layers == 4
  assert config.h2d_prefetch_distance_layers == 1
  assert estimate_resident_parameter_slot_layers(config) == 2


def test_qwen36_layer_type_pattern():
  full_attention = [index for index, layer_type in enumerate(DEFAULT_QWEN36_LAYER_TYPES) if layer_type == "full_attention"]
  linear_attention = [
    index for index, layer_type in enumerate(DEFAULT_QWEN36_LAYER_TYPES) if layer_type == "linear_attention"
  ]

  assert full_attention == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
  assert len(linear_attention) == 30


def test_schedule_splits_resident_chunks_and_checkpoint_recompute_layers():
  config = TrainingScheduleConfig(gpu_resident_chunk_layers=3, checkpoint_recompute_layers=4)

  config.validate()

  assert [chunk.layer_indices for chunk in config.windows()][:3] == [(0, 1, 2), (3, 4, 5), (6, 7, 8)]
  assert config.gpu_resident_chunk_layers == 3
  assert config.checkpoint_recompute_layers == 4
  assert estimate_resident_parameter_slot_layers(config) == 2


def test_schedule_resident_and_h2d_stage_capacity_include_prefetch_distance():
  config = TrainingScheduleConfig(
    gpu_resident_chunk_layers=3,
    checkpoint_recompute_layers=4,
    h2d_prefetch_distance_layers=5,
  )

  config.validate()

  assert estimate_resident_parameter_slot_layers(config) == 6
  assert estimate_h2d_staging_slot_layers(config) == 6


def test_schedule_rejects_invalid_runtime_chunks():
  with pytest.raises(ValueError, match="gpu_resident_chunk_layers"):
    TrainingScheduleConfig(gpu_resident_chunk_layers=0).validate()
  with pytest.raises(ValueError, match="checkpoint_recompute_layers"):
    TrainingScheduleConfig(checkpoint_recompute_layers=0).validate()
  with pytest.raises(ValueError, match="h2d_prefetch_distance_layers"):
    TrainingScheduleConfig(h2d_prefetch_distance_layers=-1).validate()
