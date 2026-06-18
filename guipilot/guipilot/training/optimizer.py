from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from guipilot.training.layers import TrainabilitySummary, set_trainability_for_layer_window
from guipilot.training.schedule import LayerWindow


@dataclass(frozen=True, slots=True)
class WindowOptimizerBundle:
  # optimizer 是当前窗口内实际执行参数更新的 AdamW 实例。
  optimizer: torch.optim.Optimizer
  # trainability 记录本次窗口打开了哪些参数，供日志和测试验证覆盖范围。
  trainability: TrainabilitySummary
  # parameter_names 保存 requires_grad=True 的参数名，便于调试窗口是否选对层。
  parameter_names: tuple[str, ...]
  # parameter_count 是当前 optimizer 管理的参数元素总数，用于内存和吞吐估算。
  parameter_count: int


def build_adamw_for_layer_window(
  model: nn.Module,
  window: LayerWindow,
  *,
  lr: float = 1e-4,
  weight_decay: float = 0.0,
  train_non_backbone: bool = True,
) -> WindowOptimizerBundle:
  # 学习率必须为正，否则 AdamW 更新方向没有有效步长。
  if lr <= 0:
    # 非正学习率通常来自配置错误，训练入口应立即失败。
    raise ValueError("lr must be positive")
  # weight_decay 可以为 0，但不能为负，否则正则化语义反转。
  if weight_decay < 0:
    # 负衰减不是当前训练规范允许的优化器配置。
    raise ValueError("weight_decay cannot be negative")

  # 先根据窗口更新 requires_grad，使 optimizer 只接管当前可训练参数。
  trainability = set_trainability_for_layer_window(model, window, train_non_backbone=train_non_backbone)
  # named_trainable 固定参数名和对象，后续同时用于构造 optimizer 与返回调试信息。
  named_trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
  # 如果窗口没有任何可训练参数，继续构造 optimizer 会得到无意义的训练 step。
  if not named_trainable:
    # 直接失败能帮助定位 layer 命名不匹配或窗口配置错误。
    raise ValueError("No trainable parameters for selected layer window")

  # AdamW 只接收当前窗口参数，避免冻结层意外创建 optimizer state。
  optimizer = torch.optim.AdamW((parameter for _, parameter in named_trainable), lr=lr, weight_decay=weight_decay)
  # 返回 optimizer 与窗口统计信息，调用方可记录参数数量和实际训练层。
  return WindowOptimizerBundle(
    optimizer=optimizer,
    trainability=trainability,
    parameter_names=tuple(name for name, _ in named_trainable),
    parameter_count=sum(parameter.numel() for _, parameter in named_trainable),
  )


def release_optimizer_references(optimizer: torch.optim.Optimizer) -> None:
  """释放窗口局部 optimizer 持有的参数引用。"""
  # 清空 AdamW state，释放 m/v 等状态张量引用。
  optimizer.state.clear()
  # 每个 param_group 都可能持有参数列表，先逐组清空内部 params。
  for group in optimizer.param_groups:
    # 清空 params 可以让窗口切换后旧参数尽快被释放或迁移。
    group["params"].clear()
  # 最后清空 param_groups 列表，彻底断开 optimizer 到旧窗口参数的引用。
  optimizer.param_groups.clear()
