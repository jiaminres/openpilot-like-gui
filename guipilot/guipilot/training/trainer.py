from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn

from guipilot.data import GuiTextPairBatch, GuiTextPairSample, SequencePackingConfig, build_text_pair_batch
from guipilot.models.gui_tokens import GUI_FRAME_MEMORY_PAD_ID, gui_token_id


@dataclass(frozen=True, slots=True)
class SupervisedTrainerConfig:
  # learning_rate 是普通 Adam/AdamW 训练路径的基础学习率。
  learning_rate: float = 1e-3
  # max_steps 限制测试训练最多执行多少个 optimizer step。
  max_steps: int = 10
  # checkpoint_interval 为 0 时只保存 final；非 0 时按 step 间隔额外保存。
  checkpoint_interval: int = 0
  # seed 固定随机性，保证 tiny 测试训练结果可重复。
  seed: int = 7
  # device 是目标运行设备，cuda 不可用时由 _resolve_device 降级到 cpu。
  device: str = "cuda"
  # output_dir 保存 tiny 训练 checkpoint，生产训练会使用更专门的 checkpoint 路径。
  output_dir: Path = Path("outputs") / "tiny-train"

  def validate(self) -> None:
    # 学习率必须为正，避免 optimizer step 没有有效更新方向。
    if self.learning_rate <= 0:
      # 非正学习率属于配置错误，训练启动前直接失败。
      raise ValueError("learning_rate must be positive")
    # max_steps 必须为正，保证训练循环至少有一个可执行 step。
    if self.max_steps <= 0:
      # 非正 step 数会让训练结果和 checkpoint 语义不明确。
      raise ValueError("max_steps must be positive")
    # checkpoint_interval 可以为 0 表示关闭中间保存，但不能为负数。
    if self.checkpoint_interval < 0:
      # 负间隔无法映射到合法保存周期。
      raise ValueError("checkpoint_interval cannot be negative")


@dataclass(slots=True)
class TrainerState:
  # step 记录已经完成的 optimizer step 数。
  step: int = 0
  # last_loss 保存最近一次 step 的 loss，便于 checkpoint 恢复后展示。
  last_loss: float | None = None
  # losses 保存完整 loss 序列，用于测试判断训练是否可运行。
  losses: list[float] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class TrainingResult:
  # state 是训练结束时的进度和 loss 状态。
  state: TrainerState
  # checkpoint_path 指向最终保存的 checkpoint 文件。
  checkpoint_path: Path


BatchFactory = Callable[[int, torch.device], dict[str, torch.Tensor]]


def batch_factory_from_cycler(cycler) -> BatchFactory:
  # make_batch 适配 cycler.batch_for_step 输出，使训练循环只依赖统一 BatchFactory。
  def make_batch(step: int, device: torch.device) -> dict[str, torch.Tensor]:
    # cycler 根据 step 返回当前训练样本批次。
    batch = cycler.batch_for_step(step)
    # GuiTextPairBatch 转换成模型 forward 接收的 kwargs，并迁移到目标设备。
    return batch_to_model_kwargs(batch, device=device)

  # 返回闭包，让调用方可以把 cycler 作为普通 batch_factory 使用。
  return make_batch


def batch_to_model_kwargs(batch: GuiTextPairBatch, *, device: torch.device) -> dict[str, torch.Tensor]:
  # input_ids/attention_mask/labels: [B, T]，是文本监督训练的基础输入。
  output = {
    "input_ids": batch.input_ids.to(device=device),
    "attention_mask": batch.attention_mask.to(device=device),
    "labels": batch.labels.to(device=device),
  }
  # history_clips: [B, M, C, H, W] 或同等历史视觉压缩输入，存在时迁移到 device。
  if batch.history_clips is not None:
    # 历史视觉张量必须和文本 token 在同一设备参与模型 forward。
    output["history_clips"] = batch.history_clips.to(device=device)
  # frame_indices: [B, M]，表示历史 memory token 对应的帧序号。
  if batch.frame_indices is not None:
    # 帧序号跟随 batch 迁移，供视觉 memory/位置逻辑使用。
    output["frame_indices"] = batch.frame_indices.to(device=device)
  # dt_buckets: [B, M]，表示历史帧之间的时间间隔分桶。
  if batch.dt_buckets is not None:
    # 时间分桶进入模型侧，帮助历史视觉 token 表达时间距离。
    output["dt_buckets"] = batch.dt_buckets.to(device=device)
  # pixel_values: Qwen 原生图像输入，通常形状由 processor 决定。
  if batch.pixel_values is not None:
    # 当前高保真帧需要迁移到 device，供 Qwen 原生视觉塔编码。
    output["pixel_values"] = batch.pixel_values.to(device=device)
  # pixel_values_videos: Qwen 原生视频输入，通常形状由 processor 决定。
  if batch.pixel_values_videos is not None:
    # 视频输入存在时同样迁移，保持 forward kwargs 设备一致。
    output["pixel_values_videos"] = batch.pixel_values_videos.to(device=device)
  # image_grid_thw: [N, 3]，描述 Qwen 图像 patch 的 t/h/w 网格。
  if batch.image_grid_thw is not None:
    # Qwen 视觉位置编码需要 image_grid_thw 与 pixel_values 同设备。
    output["image_grid_thw"] = batch.image_grid_thw.to(device=device)
  # video_grid_thw: [N, 3]，描述 Qwen 视频 patch 的 t/h/w 网格。
  if batch.video_grid_thw is not None:
    # 视频网格元数据随 batch 进入模型 forward。
    output["video_grid_thw"] = batch.video_grid_thw.to(device=device)
  # mm_token_type_ids: [B, T] 或 processor 输出形状，用于区分多模态 token 类型。
  if batch.mm_token_type_ids is not None:
    # 多模态 token 类型必须和 input_ids 对齐到同一设备。
    output["mm_token_type_ids"] = batch.mm_token_type_ids.to(device=device)
  # 返回模型可直接解包的 kwargs。
  return output


def default_tiny_batch_factory(sequence: SequencePackingConfig | None = None) -> BatchFactory:
  # 没有传 sequence 时使用短上下文配置，保证 tiny 训练占用很小。
  sequence = sequence or SequencePackingConfig(max_context_tokens=64, max_target_loss_tokens=8)
  # 构造固定 GUI token 样本，作为无真实录制数据时的测试输入。
  sample = GuiTextPairSample.from_sequences(
    context_ids=[
      248_044,
      gui_token_id(4),
      gui_token_id(6),
      GUI_FRAME_MEMORY_PAD_ID,
      gui_token_id(30),
      gui_token_id(6),
      GUI_FRAME_MEMORY_PAD_ID,
      gui_token_id(30),
      gui_token_id(6),
      GUI_FRAME_MEMORY_PAD_ID,
      gui_token_id(5),
      gui_token_id(11),
    ],
    target_ids=[
      gui_token_id(27),
      gui_token_id(4399),
      gui_token_id(34),
      gui_token_id(2217 + 512),
      gui_token_id(3241 + 512),
      gui_token_id(21),
      gui_token_id(28),
      gui_token_id(12),
    ],
  )

  # make_batch 每个 step 生成同一个文本监督样本和随 step 变化的历史帧。
  def make_batch(step: int, device: torch.device) -> dict[str, torch.Tensor]:
    # batch.input_ids/labels: [1, T]，target_chunk_start=0 表示监督目标从开头取。
    batch = build_text_pair_batch([sample], sequence, target_chunk_start=0)
    # history: [1, 3, 12, 32, 64] uint8，随 step 变化用于触发视觉历史路径。
    history = _deterministic_history(step=step).to(device=device)
    # 返回 tiny 模型 forward 需要的最小字段集合。
    return {
      "input_ids": batch.input_ids.to(device=device),
      "attention_mask": batch.attention_mask.to(device=device),
      "labels": batch.labels.to(device=device),
      "history_clips": history,
      "frame_indices": torch.tensor([[0, 1, 2]], dtype=torch.long, device=device),
      "dt_buckets": torch.tensor([[0, 4, 6]], dtype=torch.long, device=device),
    }

  # 返回闭包，训练循环按 step 调用生成 batch。
  return make_batch


def _deterministic_history(step: int) -> torch.Tensor:
  # values: [1, 3, 12, 32, 64]，模拟 3 个历史视觉片段的 uint8 像素/特征块。
  values = torch.arange(1 * 3 * 12 * 32 * 64, dtype=torch.int64).reshape(1, 3, 12, 32, 64)
  # 加上 step 后取模，让每个训练 step 的历史输入不同但仍可复现。
  values = (values + step) % 256
  # 转为 uint8，匹配历史视觉压缩输入的低精度数据形态。
  return values.to(dtype=torch.uint8)


def train_supervised(
  model: nn.Module,
  optimizer: torch.optim.Optimizer,
  config: SupervisedTrainerConfig = SupervisedTrainerConfig(),
  *,
  batch_factory: BatchFactory | None = None,
  initial_state: TrainerState | None = None,
) -> TrainingResult:
  # 校验训练配置，避免进入循环后才暴露无效学习率或 step 数。
  config.validate()
  # 解析运行设备，cuda 不可用时允许 tiny 路径降级到 CPU。
  device = _resolve_device(config.device)
  # 固定随机种子，使 tiny 训练和测试结果稳定。
  torch.manual_seed(config.seed)
  # 将模型参数迁移到目标设备。
  model.to(device)
  # 切换到训练模式，确保 dropout/normalization 等模块按训练语义运行。
  model.train()

  # initial_state 支持从已有状态继续测试训练。
  state = initial_state or TrainerState()
  # batch_factory 默认使用固定 tiny GUI 样本。
  batch_factory = batch_factory or default_tiny_batch_factory()
  # 创建输出目录，保证 checkpoint 保存路径可写。
  config.output_dir.mkdir(parents=True, exist_ok=True)

  # 持续训练直到达到 max_steps。
  while state.step < config.max_steps:
    # batch 内张量已经迁移到 device，可直接传给模型 forward。
    batch = batch_factory(state.step, device)
    # 清空上一轮梯度，set_to_none=True 可减少无意义的零填充。
    optimizer.zero_grad(set_to_none=True)
    # 模型 forward 返回 loss/logits 等对象，loss 用于监督训练。
    outputs = model(**batch)
    # 当前训练路径要求模型必须直接返回 loss。
    if outputs.loss is None:
      # 没有 loss 说明 batch/labels 或模型 forward 不符合监督训练契约。
      raise RuntimeError("model did not return a loss")
    # 对 loss 执行反向，填充各参数的 grad。
    outputs.loss.backward()
    # optimizer 使用当前 grad 更新参数。
    optimizer.step()

    # loss 转成 Python float，避免 state 持有计算图或 GPU 张量。
    loss = float(outputs.loss.detach().cpu())
    # step 在 optimizer 更新后递增，表示一个完整训练 step 已完成。
    state.step += 1
    # 记录最近一次 loss，供 checkpoint 和 GUI 快速读取。
    state.last_loss = loss
    # 保存 loss 序列，便于测试和简单曲线渲染。
    state.losses.append(loss)

    # checkpoint_interval 非 0 时按间隔保存中间 checkpoint。
    if config.checkpoint_interval and state.step % config.checkpoint_interval == 0:
      # 中间 checkpoint 使用 step 编号，便于手动定位训练进度。
      save_training_checkpoint(config.output_dir / f"checkpoint-step-{state.step}.pt", model, optimizer, state)

  # final_path 是训练结束后的最终 checkpoint 文件。
  final_path = config.output_dir / "checkpoint-final.pt"
  # 保存最终模型、optimizer 和训练状态。
  save_training_checkpoint(final_path, model, optimizer, state)
  # 返回最终状态和 checkpoint 路径。
  return TrainingResult(state=state, checkpoint_path=final_path)


def save_training_checkpoint(
  path: Path,
  model: nn.Module,
  optimizer: torch.optim.Optimizer | None,
  state: TrainerState,
  *,
  extra: dict[str, Any] | None = None,
) -> None:
  # 先创建父目录，允许调用方直接传入尚不存在的输出路径。
  path.parent.mkdir(parents=True, exist_ok=True)
  # payload 保存模型权重、optimizer 状态、训练进度和扩展信息。
  payload = {
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict() if optimizer is not None else {},
    "state": {
      "step": state.step,
      "last_loss": state.last_loss,
      "losses": list(state.losses),
    },
    "extra": extra or {},
  }
  # 先写临时文件，避免保存中断时破坏已有 checkpoint。
  tmp_path = path.with_suffix(path.suffix + ".tmp")
  # torch.save 序列化完整 payload 到临时路径。
  torch.save(payload, tmp_path)
  # 原子替换目标路径，保证读取方只看到完整 checkpoint。
  tmp_path.replace(path)


def load_training_checkpoint(
  path: Path,
  model: nn.Module,
  optimizer: torch.optim.Optimizer | None = None,
  *,
  map_location: str | torch.device = "cpu",
) -> TrainerState:
  # 从磁盘读取 checkpoint，map_location 控制加载到 CPU 或指定设备。
  payload = torch.load(path, map_location=map_location)
  # 恢复模型参数，要求 checkpoint 的 model state_dict 与当前模型结构匹配。
  model.load_state_dict(payload["model"])
  # optimizer 可选；推理或只读检查时可以不恢复 optimizer 状态。
  if optimizer is not None:
    # 恢复 optimizer state，使继续训练时动量/二阶矩状态不丢失。
    optimizer.load_state_dict(payload["optimizer"])
  # raw_state 保存训练进度和 loss 序列。
  raw_state = payload["state"]
  # 转换成 TrainerState，确保数值类型稳定为 int/float。
  return TrainerState(
    step=int(raw_state["step"]),
    last_loss=None if raw_state["last_loss"] is None else float(raw_state["last_loss"]),
    losses=[float(loss) for loss in raw_state["losses"]],
  )


def _resolve_device(device: str) -> torch.device:
  # tiny 路径允许 CUDA 不可用时降级到 CPU，方便无显卡环境跑单测。
  if device == "cuda" and not torch.cuda.is_available():
    # 返回 CPU device，避免 torch.device("cuda") 在后续迁移时报错。
    return torch.device("cpu")
  # CUDA 可用或用户显式选择其他设备时，按原始字符串解析。
  return torch.device(device)
