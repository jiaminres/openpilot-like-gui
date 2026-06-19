from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from guipilot.training.cpu_adamw import CpuAdamWConfig, CpuAdamWStateStore
from guipilot.training.gradient_bucket import LayerGradientBucket
from guipilot.training.layers import set_trainability_for_layer_window
from guipilot.training.optimizer import release_optimizer_references
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.schedule import LayerWindow, TrainingScheduleConfig
from guipilot.training.trainer import BatchFactory, default_tiny_batch_factory, save_training_checkpoint


@dataclass(frozen=True, slots=True)
class LayerwiseWindowTrainerConfig:
  # learning_rate 是当前窗口参数更新使用的学习率。
  learning_rate: float = 1e-3
  # max_steps 限制该窗口测试训练执行多少步。
  max_steps: int = 4
  # train_window_index 指定 schedule.windows() 中要训练的窗口序号。
  train_window_index: int = 0
  # seed 固定随机性，保证 layerwise 测试可复现。
  seed: int = 7
  # device 是模型运行设备，cuda 不可用时由 _resolve_device 降级。
  device: str = "cuda"
  # output_dir 保存该窗口训练的最终 checkpoint。
  output_dir: Path = Path("outputs") / "layerwise-window-train"
  # checkpoint_frozen_suffix 控制冻结后缀是否用 checkpoint 降低激活保存量。
  checkpoint_frozen_suffix: bool = True
  # use_cpu_optimizer 控制是否走 CPU AdamW 状态存储和梯度桶路径。
  use_cpu_optimizer: bool = False

  def validate(self) -> None:
    # 学习率必须为正，保证 optimizer 或 CPU Adam 有有效步长。
    if self.learning_rate <= 0:
      # 非正学习率属于配置错误，训练启动前直接失败。
      raise ValueError("learning_rate must be positive")
    # max_steps 必须为正，保证训练循环至少执行一次。
    if self.max_steps <= 0:
      # 非正步数无法产生有意义的 loss 和 checkpoint。
      raise ValueError("max_steps must be positive")
    # 窗口序号不能为负，否则无法索引 schedule.windows()。
    if self.train_window_index < 0:
      # 负窗口序号会和 Python 反向索引语义冲突，因此显式禁止。
      raise ValueError("train_window_index cannot be negative")


@dataclass(slots=True)
class LayerwiseWindowTrainerState:
  # step 是当前窗口已经完成的训练步数。
  step: int = 0
  # losses 保存每个 step 的 loss 序列。
  losses: list[float] = field(default_factory=list)
  # train_window_indices 记录每个 step 使用的训练窗口序号。
  train_window_indices: list[int] = field(default_factory=list)
  # trainable_parameter_names 保存窗口初始化时打开梯度的参数名。
  trainable_parameter_names: tuple[str, ...] = ()
  # gradient_parameter_names 保存最近一次反向实际产生梯度的参数名。
  gradient_parameter_names: tuple[str, ...] = ()
  # cpu_optimizer_updates 记录 CPU Adam 每次更新的 step/tensor/param 统计。
  cpu_optimizer_updates: list[tuple[int, int, int]] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class LayerwiseWindowTrainingResult:
  # state 是训练结束时的窗口进度和统计。
  state: LayerwiseWindowTrainerState
  # checkpoint_path 指向最终保存的 checkpoint 文件。
  checkpoint_path: Path


def train_tiny_layerwise_window_supervised(
  model: nn.Module,
  schedule: TrainingScheduleConfig,
  config: LayerwiseWindowTrainerConfig = LayerwiseWindowTrainerConfig(),
  *,
  batch_factory: BatchFactory | None = None,
) -> LayerwiseWindowTrainingResult:
  # 校验训练配置，避免非法窗口序号或步数进入主循环。
  config.validate()
  # 校验调度配置，保证窗口切分和梯度桶参数合法。
  schedule.validate()
  # windows 是完整 layer 轮转计划。
  windows = schedule.windows()
  # train_window_index 必须落在当前 schedule 生成的窗口范围内。
  if config.train_window_index >= len(windows):
    # 错误信息给出合法右边界，便于用户调整 GUI/CLI 参数。
    raise ValueError(f"train_window_index must be in [0, {len(windows) - 1}]")

  # 固定随机种子，保证 tiny layerwise 训练可复现。
  torch.manual_seed(config.seed)
  # 解析运行设备，cuda 不可用时允许 tiny 路径降级到 CPU。
  device = _resolve_device(config.device)
  # 将模型迁移到目标设备。
  model.to(device)
  # 切换训练模式，保证 dropout/normalization 等模块按训练语义运行。
  model.train()
  # 取出本次只训练的窗口。
  window = windows[config.train_window_index]
  # 按窗口设置 requires_grad，并得到可训练参数统计。
  trainability = set_trainability_for_layer_window(model, window)
  # named_trainable 保存当前窗口所有 requires_grad=True 的参数。
  named_trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
  # 如果没有任何参数可训练，说明窗口选择或参数命名规则有问题。
  if not named_trainable:
    # 直接失败，避免后续 optimizer 构造空参数列表。
    raise ValueError("No trainable parameters for selected layer window")

  # window_names 作为 CPU store / CPU optimizer 更新的参数名集合。
  window_names = tuple(name for name, _ in named_trainable)
  # optimizer 为 GPU AdamW 分支使用；CPU optimizer 分支保持 None。
  optimizer = None
  # cpu_store 保存 CPU master 参数，只有 CPU optimizer 分支需要。
  cpu_store = None
  # cpu_optimizer 保存 CPU AdamW 的 m/v 状态，只有 CPU optimizer 分支需要。
  cpu_optimizer = None
  # gradient_bucket 保存窗口层梯度的 CPU mirror，只有 CPU optimizer 分支需要。
  gradient_bucket = None
  # 根据配置选择 GPU optimizer 或 CPU optimizer 路径。
  if config.use_cpu_optimizer:
    # CPU master 使用 fp32，模拟生产训练把 optimizer state 放在内存。
    cpu_store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
    # CPU AdamW 只接管当前窗口参数，避免全模型 state 膨胀。
    cpu_optimizer = CpuAdamWStateStore(
      cpu_store,
      window_names,
      CpuAdamWConfig(learning_rate=config.learning_rate, weight_decay=0.0),
    )
    # 梯度桶容量至少为 4 层，并兼容 schedule 中配置的 bucket 层数。
    gradient_bucket = LayerGradientBucket(max(4, schedule.gradient_bucket_layers))
  # GPU optimizer 分支直接用当前窗口参数构造 AdamW。
  else:
    # 只把 named_trainable 中的参数传给 AdamW，冻结层不创建 optimizer state。
    optimizer = torch.optim.AdamW((parameter for _, parameter in named_trainable), lr=config.learning_rate, weight_decay=0.0)
  # 没有外部 batch_factory 时使用固定 tiny GUI 样本。
  batch_factory = batch_factory or default_tiny_batch_factory()
  # 初始化训练状态，并记录当前窗口的可训练参数名。
  state = LayerwiseWindowTrainerState(trainable_parameter_names=window_names)
  # 创建 checkpoint 输出目录。
  config.output_dir.mkdir(parents=True, exist_ok=True)

  # 固定训练 config.max_steps 步，不在该函数内轮转到其他窗口。
  for _ in range(config.max_steps):
    # batch 张量已迁移到 device，可直接输入模型。
    batch = batch_factory(state.step, device)
    # GPU optimizer 分支清空 optimizer 管理参数的梯度。
    if optimizer is not None:
      # set_to_none=True 减少无意义清零，并让未产生梯度的参数保持 None。
      optimizer.zero_grad(set_to_none=True)
    # CPU optimizer 分支没有 GPU optimizer，需要清空整个模型梯度。
    else:
      # 清空模型梯度，确保梯度桶只捕获当前 step 的反向结果。
      model.zero_grad(set_to_none=True)
    # 执行 layerwise forward，冻结前缀不保留梯度，窗口层保留梯度。
    outputs = tiny_layerwise_window_forward(
      model,
      batch=batch,
      window=window,
      checkpoint_frozen_suffix=config.checkpoint_frozen_suffix,
    )
    # layerwise forward 必须返回 loss，才能监督当前窗口参数。
    if outputs.loss is None:
      # 没有 loss 说明 labels 或 forward 契约不满足训练路径。
      raise RuntimeError("layerwise window forward did not return a loss")
    # loss 反向填充当前窗口参数梯度。
    outputs.loss.backward()
    # 记录本次反向实际产生梯度的参数名，用于测试窗口边界是否正确。
    state.gradient_parameter_names = tuple(
      name for name, parameter in model.named_parameters() if parameter.grad is not None and parameter.grad.numel() > 0
    )
    # GPU optimizer 分支直接在设备上更新窗口参数。
    if optimizer is not None:
      # AdamW 根据当前 grad 更新参数。
      optimizer.step()
    # CPU optimizer 分支把梯度收集到 CPU 后更新 CPU master。
    else:
      # 类型断言保证 mypy/读者知道 CPU 分支所需对象已经初始化。
      assert cpu_store is not None
      # CPU AdamW 状态必须存在，才能消费梯度并更新 master 参数。
      assert cpu_optimizer is not None
      # 梯度桶必须存在，才能按 layer 捕获 CPU 梯度副本。
      assert gradient_bucket is not None
      # gradients 保存当前 step 所有窗口层参数名到 CPU 梯度张量的映射。
      gradients: dict[str, torch.Tensor] = {}
      # 遍历窗口内每层，把模型梯度移动到 CPU bucket。
      for layer_index, layer_type in zip(window.layer_indices, window.layer_types, strict=True):
        # slot 保存当前 layer 的 CPU 梯度副本，并清空模型侧 grad。
        slot = gradient_bucket.acquire_from_model(
          model,
          layer_index=layer_index,
          layer_type=layer_type,
          clear_model_grads=True,
        )
        # 把该 slot 的梯度合并进本 step 的 CPU Adam 输入。
        gradients.update(gradient_bucket.gradients(slot.slot_id))
        # CPU Adam 输入已接收该 slot 数据，释放 bucket 槽位。
        gradient_bucket.release(slot.slot_id)
      # 非主干参数不属于 layer bucket；它们的梯度仍留在模型参数上，必须单独并入 CPU Adam。
      for name, parameter in model.named_parameters():
        # 只处理当前 optimizer 管理的参数，跳过窗口外主干冻结参数。
        if name not in window_names:
          continue
        # layer bucket 已经清空过的窗口主干参数没有 grad，这里自然跳过。
        if parameter.grad is None:
          continue
        # CPU AdamW 消费 CPU 梯度副本，避免持有 autograd 图或设备梯度引用。
        gradients[name] = parameter.grad.detach().to(device="cpu").clone()
        # 梯度已进入 CPU 输入，清空模型侧 grad。
        parameter.grad = None
      # CPU AdamW 用梯度更新 CPU master 参数，返回更新统计。
      summary = cpu_optimizer.apply_gradients(gradients)
      # 记录 CPU Adam 更新规模，供测试确认 CPU optimizer 路径执行过。
      state.cpu_optimizer_updates.append((summary.step, summary.updated_tensors, summary.updated_params))
      # 把更新后的 CPU master 参数重新加载回模型当前窗口。
      cpu_store.load_to_model(model, window_names, device=device, dtype=next(model.parameters()).dtype)
      # 清空模型梯度，保证下一 step 从干净状态开始。
      model.zero_grad(set_to_none=True)

    # loss 转成 Python float，避免 state 持有计算图和 GPU 张量。
    state.losses.append(float(outputs.loss.detach().cpu()))
    # 记录本 step 使用的窗口序号。
    state.train_window_indices.append(window.index)
    # step 在参数更新完成后递增。
    state.step += 1

  # 最终 checkpoint 路径固定为 checkpoint-final.pt。
  checkpoint_path = config.output_dir / "checkpoint-final.pt"
  # 保存模型、可选 optimizer 和 layerwise 扩展状态。
  save_training_checkpoint(
    checkpoint_path,
    model,
    optimizer,
    state=_as_trainer_state(state),
    extra={
      "layerwise_window": True,
      "train_window_index": window.index,
      "trainability": {
        "trainable_params": trainability.trainable_params,
        "trainable_layer_indices": trainability.trainable_layer_indices,
      },
      "trainable_parameter_names": state.trainable_parameter_names,
      "gradient_parameter_names": state.gradient_parameter_names,
      "cpu_optimizer_updates": state.cpu_optimizer_updates,
      "use_cpu_optimizer": config.use_cpu_optimizer,
    },
  )
  # GPU optimizer 分支训练结束后释放 optimizer 对参数的引用。
  if optimizer is not None:
    # 避免窗口局部 optimizer 在函数返回后继续持有参数和 state。
    release_optimizer_references(optimizer)
  # 返回训练状态和 checkpoint 路径。
  return LayerwiseWindowTrainingResult(state=state, checkpoint_path=checkpoint_path)


def tiny_layerwise_window_forward(
  model: nn.Module,
  *,
  batch: dict[str, torch.Tensor],
  window: LayerWindow,
  checkpoint_frozen_suffix: bool = True,
) -> SimpleNamespace:
  # input_ids: [B, T]，表示当前 batch 的 token 序列。
  input_ids = batch["input_ids"]
  # labels: [B, T] 或 None，存在时用于 shift 后的交叉熵监督。
  labels = batch.get("labels")
  # inputs_embeds: [B, T, hidden]，融合文本 token 与历史视觉输入后的模型嵌入。
  inputs_embeds = model.prepare_inputs_embeds(
    input_ids=input_ids,
    history_clips=batch.get("history_clips"),
    frame_indices=batch.get("frame_indices"),
    dt_buckets=batch.get("dt_buckets"),
  )

  # qwen 是 GUI VLA 模型内部封装的 Qwen 子模型。
  qwen = model.qwen
  # text_model 是 Qwen language_model，包含按 layer 顺序排列的 transformer 层。
  text_model = qwen.model.language_model
  # hidden_states: [B, T, hidden]，从输入嵌入开始逐层推进。
  hidden_states = inputs_embeds
  # 逐层遍历 Qwen 主干，根据窗口位置决定 no_grad、train 或 checkpoint 后缀。
  for layer_index, layer in enumerate(text_model.layers):
    # 窗口之前的前缀层冻结，只提供当前窗口需要的输入 hidden_states。
    if layer_index < window.start:
      # 前缀层不训练，关闭 autograd 以节省激活和梯度。
      with torch.no_grad():
        # hidden_states: [B, T, hidden] -> [B, T, hidden]。
        hidden_states = _tiny_layer_forward(layer, hidden_states)
      # detach 切断前缀计算图，保证梯度不会回传到冻结前缀。
      hidden_states = hidden_states.detach()
      # 前缀层处理完后进入下一层。
      continue

    # 当前 layer 落在训练窗口内，需要保留 autograd 图。
    if layer_index < window.end_exclusive:
      # hidden_states: [B, T, hidden] -> [B, T, hidden]，窗口层参与反向。
      hidden_states = _tiny_layer_forward(layer, hidden_states)
      # 训练窗口层处理完后进入下一层。
      continue

    # 窗口之后的后缀层冻结，但仍影响最终 logits 和 loss。
    if checkpoint_frozen_suffix and hidden_states.requires_grad:
      # checkpoint 对后缀冻结层重算 forward，减少保存的中间激活。
      hidden_states = checkpoint(lambda hidden, frozen_layer=layer: _tiny_layer_forward(frozen_layer, hidden), hidden_states, use_reentrant=False)
    # 不启用 checkpoint 或 hidden_states 不需要梯度时，直接执行后缀层。
    else:
      # hidden_states: [B, T, hidden] -> [B, T, hidden]，后缀参数不训练。
      hidden_states = _tiny_layer_forward(layer, hidden_states)

  # logits: [B, T, vocab]，由最终 hidden_states 投影到词表维度。
  logits = qwen.lm_head(hidden_states)
  # loss 默认为 None，只有 labels 存在时才计算监督损失。
  loss = None
  # labels 存在时，按自回归 shift 规则计算下一个 token 的交叉熵。
  if labels is not None:
    # logits_for_loss: [B, T-1, vocab]，去掉最后一个无目标预测位置。
    logits_for_loss = logits[:, :-1, :]
    # labels_for_loss: [B, T-1]，去掉第一个没有前文预测的位置。
    labels_for_loss = labels[:, 1:]
    # cross_entropy 输入展平成 [(B*(T-1)), vocab] 和 [(B*(T-1))]。
    loss = torch.nn.functional.cross_entropy(
      logits_for_loss.reshape(-1, logits.shape[-1]),
      labels_for_loss.reshape(-1),
      ignore_index=-100,
    )
  # 返回 loss、logits 和最终 hidden_states，保持与模型 forward 风格相近。
  return SimpleNamespace(logits=logits, loss=loss, hidden_states=hidden_states)


def _tiny_layer_forward(layer: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
  # hidden_states: [B, T, hidden]，layer 输出同形状后做残差相加。
  return hidden_states + layer(hidden_states)


def _as_trainer_state(state: LayerwiseWindowTrainerState):
  # 延迟导入避免模块加载阶段形成不必要的循环依赖。
  from guipilot.training.trainer import TrainerState

  # 将 layerwise 状态压缩为通用 TrainerState，复用 checkpoint 保存函数。
  return TrainerState(
    step=state.step,
    last_loss=state.losses[-1] if state.losses else None,
    losses=list(state.losses),
  )


def _resolve_device(device: str) -> torch.device:
  # tiny 路径允许 CUDA 不可用时自动降级到 CPU，方便普通测试环境运行。
  if device == "cuda" and not torch.cuda.is_available():
    # 返回 CPU device，避免后续模型迁移到不可用 CUDA。
    return torch.device("cpu")
  # CUDA 可用或用户显式传入其他设备时，保持原始设备选择。
  return torch.device(device)
