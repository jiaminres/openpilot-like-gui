from dataclasses import asdict, replace

import pytest

from guipilot.config_defaults import TRAINING_DEFAULTS

from guipilot.training import (
  DEFAULT_QWEN36_LAYER_TYPES,
  TrainingScheduleConfig,
  estimate_resident_parameter_bucket_slots,
)


def test_default_schedule_builds_single_layer_resident_chunks():
  config = TrainingScheduleConfig()
  chunks = config.windows()

  assert [chunk.layer_indices for chunk in chunks] == [(index,) for index in range(40)]
  assert config.resident_bucket_slots == 2
  assert config.max_resident_layers == TRAINING_DEFAULTS.max_resident_layers
  assert config.checkpoint_recompute_layers == TRAINING_DEFAULTS.max_resident_layers
  assert estimate_resident_parameter_bucket_slots(config) == 2


def test_qwen36_layer_type_pattern():
  full_attention = [index for index, layer_type in enumerate(DEFAULT_QWEN36_LAYER_TYPES) if layer_type == "full_attention"]
  linear_attention = [
    index for index, layer_type in enumerate(DEFAULT_QWEN36_LAYER_TYPES) if layer_type == "linear_attention"
  ]

  assert full_attention == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
  assert len(linear_attention) == 30


def test_schedule_keeps_single_layer_chunks_and_checkpoint_recompute_layers():
  config = TrainingScheduleConfig(resident_bucket_slots=3, checkpoint_recompute_layers=4)

  config.validate()

  assert [chunk.layer_indices for chunk in config.windows()][:3] == [(0,), (1,), (2,)]
  assert config.resident_bucket_slots == 3
  assert config.checkpoint_recompute_layers == 4
  assert estimate_resident_parameter_bucket_slots(config) == 3


def test_schedule_resident_capacity_uses_resident_bucket_slots():
  config = TrainingScheduleConfig(
    resident_bucket_slots=6,
    checkpoint_recompute_layers=4,
  )

  config.validate()

  assert estimate_resident_parameter_bucket_slots(config) == 6


def test_schedule_rejects_invalid_runtime_chunks():
  with pytest.raises(ValueError, match="resident_bucket_slots"):
    TrainingScheduleConfig(resident_bucket_slots=0).validate()
  with pytest.raises(ValueError, match="checkpoint_recompute_layers"):
    TrainingScheduleConfig(checkpoint_recompute_layers=0).validate()


@pytest.mark.parametrize("resident_layers", [1, 2, 4, 8])
def test_one_resident_layer_setting_also_drives_checkpoint_width(resident_layers):
  config = TrainingScheduleConfig(max_resident_layers=resident_layers)
  config.validate()
  assert config.max_resident_layers == config.checkpoint_recompute_layers == resident_layers
  assert config.resident_bucket_slots == resident_layers
  assert "checkpoint_recompute_layers" not in asdict(config)
  updated = replace(config, max_resident_layers=3, resident_bucket_slots=3)
  assert updated.max_resident_layers == updated.checkpoint_recompute_layers == 3


def test_legacy_internal_checkpoint_keyword_maps_to_the_same_r():
  config = TrainingScheduleConfig(checkpoint_recompute_layers=4)
  assert config.max_resident_layers == 4
  # Legacy replace remains a migration convenience, never a second field.
  updated = replace(config, checkpoint_recompute_layers=2)
  assert updated.max_resident_layers == updated.checkpoint_recompute_layers == 2


@pytest.mark.parametrize("resident_layers", [0, -1, 1.5, True])
def test_resident_layers_must_be_positive_integer(resident_layers):
  with pytest.raises(ValueError, match="max_resident_layers"):
    TrainingScheduleConfig(max_resident_layers=resident_layers).validate()
