from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from guipilot.training.layers import TrainabilitySummary, set_trainability_for_layer_window
from guipilot.training.schedule import LayerWindow


@dataclass(frozen=True, slots=True)
class WindowOptimizerBundle:
  optimizer: torch.optim.Optimizer
  trainability: TrainabilitySummary
  parameter_names: tuple[str, ...]
  parameter_count: int


def build_adamw_for_layer_window(
  model: nn.Module,
  window: LayerWindow,
  *,
  lr: float = 1e-4,
  weight_decay: float = 0.0,
  train_non_backbone: bool = True,
) -> WindowOptimizerBundle:
  if lr <= 0:
    raise ValueError("lr must be positive")
  if weight_decay < 0:
    raise ValueError("weight_decay cannot be negative")

  trainability = set_trainability_for_layer_window(model, window, train_non_backbone=train_non_backbone)
  named_trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
  if not named_trainable:
    raise ValueError("No trainable parameters for selected layer window")

  optimizer = torch.optim.AdamW((parameter for _, parameter in named_trainable), lr=lr, weight_decay=weight_decay)
  return WindowOptimizerBundle(
    optimizer=optimizer,
    trainability=trainability,
    parameter_names=tuple(name for name, _ in named_trainable),
    parameter_count=sum(parameter.numel() for _, parameter in named_trainable),
  )


def release_optimizer_references(optimizer: torch.optim.Optimizer) -> None:
  """Drop parameter references held by a window-local optimizer."""

  optimizer.state.clear()
  for group in optimizer.param_groups:
    group["params"].clear()
  optimizer.param_groups.clear()
