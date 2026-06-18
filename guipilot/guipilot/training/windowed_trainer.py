from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn

from guipilot.training.gradient_bucket import LayerGradientBucket
from guipilot.training.optimizer import build_adamw_for_layer_window
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.schedule import TrainingScheduleConfig
from guipilot.training.trainer import BatchFactory, default_tiny_batch_factory, save_training_checkpoint


@dataclass(frozen=True, slots=True)
class WindowedTrainerConfig:
  # learning_rate 是窗口局部 AdamW 的学习率。
  learning_rate: float = 1e-3
  # max_steps 限制窗口轮转测试训练的全局 step 数。
  max_steps: int = 4
  # seed 固定随机性，保证窗口训练测试可复现。
  seed: int = 7
  # device 是模型运行设备，cuda 不可用时由 _resolve_device 降级。
  device: str = "cuda"
  # output_dir 保存窗口训练最终 checkpoint。
  output_dir: Path = Path("outputs") / "windowed-tiny-train"
  # master_dtype 是 CPU master 参数副本的 dtype。
  master_dtype: torch.dtype = torch.float32
  # train_non_backbone 控制非主干参数是否和当前窗口一起训练。
  train_non_backbone: bool = True

  def validate(self) -> None:
    # 学习率必须为正，保证 optimizer step 有有效步长。
    if self.learning_rate <= 0:
      # 非正学习率属于配置错误，训练前直接失败。
      raise ValueError("learning_rate must be positive")
    # max_steps 必须为正，保证训练循环至少执行一个 step。
    if self.max_steps <= 0:
      # 非正 step 数无法生成有意义的 checkpoint 状态。
      raise ValueError("max_steps must be positive")


@dataclass(slots=True)
class WindowedTrainerState:
  # global_step 是跨所有窗口累计完成的训练 step。
  global_step: int = 0
  # losses 保存每个 step 的 loss 序列。
  losses: list[float] = field(default_factory=list)
  # visited_windows 记录每个 step 使用的窗口序号。
  visited_windows: list[int] = field(default_factory=list)
  # gradient_bucket_events 保存每次捕获的 layer/tensor/numel 统计。
  gradient_bucket_events: list[tuple[int, int, int]] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class WindowedTrainingResult:
  # state 是窗口训练结束时的进度和统计。
  state: WindowedTrainerState
  # checkpoint_path 指向最终保存的 checkpoint。
  checkpoint_path: Path
  # cpu_store 保存训练后同步过的 CPU master 参数副本。
  cpu_store: CpuMasterParameterStore


def train_windowed_supervised(
  model: nn.Module,
  schedule: TrainingScheduleConfig,
  config: WindowedTrainerConfig = WindowedTrainerConfig(),
  *,
  batch_factory: BatchFactory | None = None,
) -> WindowedTrainingResult:
  # 校验训练配置，避免无效学习率或 step 数进入训练循环。
  config.validate()
  # 校验窗口调度，保证 layer window 和梯度桶参数合法。
  schedule.validate()
  # 解析运行设备，tiny 窗口路径允许在无 CUDA 时跑 CPU 测试。
  device = _resolve_device(config.device)
  # 固定随机种子，保持测试训练可复现。
  torch.manual_seed(config.seed)
  # 将模型迁移到目标设备。
  model.to(device)
  # 切换训练模式，保证模型按训练语义运行。
  model.train()

  # CPU master store 持有模型参数副本，模拟生产路径的 host 参数管理。
  cpu_store = CpuMasterParameterStore.from_model(model, dtype=config.master_dtype)
  # 梯度桶按 schedule 容量保存每层 CPU 梯度镜像。
  bucket = LayerGradientBucket(schedule.gradient_bucket_layers)
  # 没有外部 batch_factory 时使用固定 tiny GUI 样本。
  batch_factory = batch_factory or default_tiny_batch_factory()
  # 初始化窗口训练状态。
  state = WindowedTrainerState()
  # 创建 checkpoint 输出目录。
  config.output_dir.mkdir(parents=True, exist_ok=True)

  # 按 schedule 的窗口顺序轮转训练。
  for window in schedule.windows():
    # 达到全局 max_steps 后停止后续窗口。
    if state.global_step >= config.max_steps:
      # 退出窗口循环，准备保存最终 checkpoint。
      break

    # window_names 是当前窗口对应的 CPU master 参数名集合。
    window_names = cpu_store.names_for_layers(window.layer_indices)
    # 将当前窗口参数从 CPU master 加载到模型设备，模拟 H2D materialize。
    cpu_store.load_to_model(model, window_names, device=device)
    # 构造只覆盖当前窗口参数的 AdamW bundle。
    bundle = build_adamw_for_layer_window(
      model,
      window,
      lr=config.learning_rate,
      weight_decay=0.0,
      train_non_backbone=config.train_non_backbone,
    )

    # 当前窗口连续训练 window.steps 次，除非先达到 max_steps。
    for _ in range(window.steps):
      # 达到全局 max_steps 后停止当前窗口内部循环。
      if state.global_step >= config.max_steps:
        # 跳出当前窗口，外层也会因为 global_step 达标而结束。
        break

      # batch 张量已经按目标设备生成。
      batch = batch_factory(state.global_step, device)
      # 清空当前窗口 optimizer 的梯度。
      bundle.optimizer.zero_grad(set_to_none=True)
      # 模型 forward 返回 loss，用于窗口监督训练。
      outputs = model(**batch)
      # 当前训练路径要求 forward 必须返回 loss。
      if outputs.loss is None:
        # 没有 loss 说明 batch labels 或模型 forward 契约错误。
        raise RuntimeError("model did not return a loss")
      # 对 loss 做反向，填充当前窗口参数梯度。
      outputs.loss.backward()

      # 遍历窗口内每层，把该层梯度写入 CPU 梯度桶并立即释放。
      for layer_index, layer_type in zip(window.layer_indices, window.layer_types, strict=True):
        # slot 保存当前 layer 的 CPU 梯度副本和统计信息。
        slot = bucket.acquire_from_model(model, layer_index=layer_index, layer_type=layer_type)
        # 记录梯度桶事件，测试可验证每层梯度确实被捕获。
        state.gradient_bucket_events.append((slot.layer_index, slot.tensor_count, slot.numel))
        # tiny 路径立即释放 slot，生产路径会由 CPU optimizer 消费后释放。
        bucket.release(slot.slot_id)

      # 用窗口局部 optimizer 更新当前可训练参数。
      bundle.optimizer.step()
      # 将更新后的窗口参数同步回 CPU master store。
      cpu_store.sync_from_model(model, window_names)
      # 完成一个全局 step 后递增进度。
      state.global_step += 1
      # loss 转成 Python float，避免 state 持有计算图。
      state.losses.append(float(outputs.loss.detach().cpu()))
      # 记录当前 step 使用的窗口序号。
      state.visited_windows.append(window.index)

  # 最终 checkpoint 写入固定文件名。
  checkpoint_path = config.output_dir / "checkpoint-final.pt"
  # 这里构造临时 optimizer，只为复用通用 checkpoint payload 结构。
  optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=0.0)
  # 保存模型、紧凑 trainer state 和窗口训练扩展信息。
  save_training_checkpoint(
    checkpoint_path,
    model,
    optimizer,
    state=_as_trainer_state(state),
    extra={
      "windowed": True,
      "visited_windows": list(state.visited_windows),
      "gradient_bucket_events": list(state.gradient_bucket_events),
      "cpu_master": cpu_store.state_dict(),
    },
  )
  # 返回窗口训练状态、checkpoint 路径和 CPU master 副本。
  return WindowedTrainingResult(state=state, checkpoint_path=checkpoint_path, cpu_store=cpu_store)


def _as_trainer_state(state: WindowedTrainerState):
  # 延迟导入避免 trainer.py 在模块加载阶段和 windowed_trainer 形成不必要循环。
  from guipilot.training.trainer import TrainerState

  # 把窗口训练状态压缩成通用 TrainerState，便于复用 checkpoint 保存函数。
  return TrainerState(
    step=state.global_step,
    last_loss=state.losses[-1] if state.losses else None,
    losses=list(state.losses),
  )


def _resolve_device(device: str) -> torch.device:
  # tiny 路径允许 CUDA 不可用时降级到 CPU，保证单测可运行。
  if device == "cuda" and not torch.cuda.is_available():
    # 返回 CPU device，避免后续 model.to("cuda") 报错。
    return torch.device("cpu")
  # CUDA 可用或用户选择其他设备时，按原始字符串解析。
  return torch.device(device)
