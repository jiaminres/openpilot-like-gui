from __future__ import annotations

from dataclasses import dataclass
import re

from torch import nn

from guipilot.training.schedule import LayerWindow


LAYER_PARAM_RE = re.compile(r"(?:^|\.)model\.language_model\.layers\.(\d+)\.")


@dataclass(frozen=True, slots=True)
class TrainabilitySummary:
  total_params: int
  trainable_params: int
  backbone_params: int
  trainable_backbone_params: int
  non_backbone_params: int
  trainable_non_backbone_params: int
  trainable_layer_indices: tuple[int, ...]


def parameter_layer_index(name: str) -> int | None:
  match = LAYER_PARAM_RE.search(name)
  if match is None:
    return None
  return int(match.group(1))


def is_main_backbone_parameter(name: str) -> bool:
  return parameter_layer_index(name) is not None


def set_trainability_for_layer_window(
  model: nn.Module,
  window: LayerWindow,
  *,
  train_non_backbone: bool = True,
) -> TrainabilitySummary:
  trainable_layers = set(window.layer_indices)

  total_params = 0
  trainable_params = 0
  backbone_params = 0
  trainable_backbone_params = 0
  non_backbone_params = 0
  trainable_non_backbone_params = 0

  for name, parameter in model.named_parameters():
    count = parameter.numel()
    total_params += count
    layer_index = parameter_layer_index(name)
    if layer_index is None:
      parameter.requires_grad = train_non_backbone
      non_backbone_params += count
      if parameter.requires_grad:
        trainable_non_backbone_params += count
        trainable_params += count
      continue

    is_trainable = layer_index in trainable_layers
    parameter.requires_grad = is_trainable
    backbone_params += count
    if is_trainable:
      trainable_backbone_params += count
      trainable_params += count

  return TrainabilitySummary(
    total_params=total_params,
    trainable_params=trainable_params,
    backbone_params=backbone_params,
    trainable_backbone_params=trainable_backbone_params,
    non_backbone_params=non_backbone_params,
    trainable_non_backbone_params=trainable_non_backbone_params,
    trainable_layer_indices=window.layer_indices,
  )
