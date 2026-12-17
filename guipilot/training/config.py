from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

from guipilot.data import SequencePackingConfig
from guipilot.models.qwen_gui_vla import DEFAULT_QWEN36_LOCAL_PATH
from guipilot.models.qwen_lora import DEFAULT_QWEN36_QKV_LORA_RANK
from guipilot.training.schedule import TrainingScheduleConfig
from guipilot.config_defaults import TRAINING_DEFAULTS
from guipilot.action_representation import GUI_TOKENS_V1, NATIVE_TEXT_V1, normalize_action_representation
from guipilot.training.context_resume import HISTORY_PREFIX, TOTAL_CONTEXT
from guipilot.model_training_mode import JOINT, normalize_training_mode
from guipilot.supervision_scope import (
  INCLUDE_START_TOKENS, MOUSE_COORDINATES_ONLY, resolve_supervision_scope, train_start_tokens_for_scope,
)


DEFAULT_PINNED_FROZEN_PARAMETER_GB = TRAINING_DEFAULTS.pinned_frozen_parameter_gb


@dataclass(frozen=True, slots=True)
class TrainingRuntimeConfig:
  # model_path 指向受支持基座或带完整训练布局声明的本地产物。
  model_path: Path = DEFAULT_QWEN36_LOCAL_PATH
  # schedule 保存 layer 窗口、梯度桶和 H2D/D2H 驻留粒度等训练调度参数。
  schedule: TrainingScheduleConfig = TrainingScheduleConfig()
  # sequence 保存上下文长度、样本打包和监督 token 序列的构造参数。
  sequence: SequencePackingConfig = SequencePackingConfig()
  # output_dir 是训练指标、checkpoint 和导出权重的默认写入根目录。
  output_dir: Path = TRAINING_DEFAULTS.output_dir
  # device 是训练目标设备，生产演示默认使用 cuda，测试可显式切到 cpu。
  device: str = "cuda"
  frozen_compute: str = "bf16"
  # session_dirs 是生产训练唯一数据源，按传入顺序构造 session cycler。
  session_dirs: tuple[Path, ...] = ()
  action_representation: str = GUI_TOKENS_V1
  prediction_window_ms: int | None = None
  # Fixed assistant/action prefixes stay in the input even when their loss is disabled.
  train_start_tokens: bool = TRAINING_DEFAULTS.train_start_tokens
  supervision_scope: str | None = None
  # Effective target-token objective; inverse_frequency uses a dataset-bound table.
  loss_weighting: str = TRAINING_DEFAULTS.loss_weighting
  training_mode: str = TRAINING_DEFAULTS.training_mode
  training_operation: str = "start"
  inherit_optimizer: bool = TRAINING_DEFAULTS.inherit_optimizer
  optimizer_origin_global_step: int = 0
  optimizer_origin_step: int = 0
  # target_epochs 是本次训练希望累计完成的 session epoch 数。
  target_epochs: int = TRAINING_DEFAULTS.target_epochs
  # max_steps 限制当前进程最多执行多少 step；0 表示按 epoch 计划跑完。
  max_steps: int = TRAINING_DEFAULTS.max_steps
  # learning_rate 是 resident LoRA/非主干 CPU AdamW 的学习率。
  learning_rate: float = TRAINING_DEFAULTS.learning_rate
  # lora_rank 控制注意力主要投影，其余角色使用独立的低秩宽度。
  lora_rank: int = DEFAULT_QWEN36_QKV_LORA_RANK
  shared_mlp_lora_rank: int = TRAINING_DEFAULTS.shared_mlp_lora_rank
  expert_lora_rank: int = TRAINING_DEFAULTS.expert_lora_rank
  dense_mlp_lora_rank: int = TRAINING_DEFAULTS.dense_mlp_lora_rank
  head_lora_rank: int = TRAINING_DEFAULTS.head_lora_rank
  native_vision_checkpointing: bool = TRAINING_DEFAULTS.native_vision_checkpointing
  # The production default is based on effective, closed accumulation windows.
  full_save_interval_steps: int = TRAINING_DEFAULTS.full_save_interval_steps
  full_save_interval_windows: int = 0
  # qat_routed_experts 显式启用 routed expert QAT 后处理。
  qat_routed_experts: bool = False
  # metrics_jsonl 是 step 指标输出文件；None 时使用 output_dir 下的默认路径。
  metrics_jsonl: Path | None = None
  # pinned_frozen_parameter_gb 表示最多把多少冻结主干 CPU 参数转成 pinned host 内存。
  pinned_frozen_parameter_gb: float = DEFAULT_PINNED_FROZEN_PARAMETER_GB
  # dry_run 让入口只验证配置和数据路径，不执行真实反向与权重更新。
  dry_run: bool = False
  # debug_profile 控制日志等级和训练阶段耗时 profile，False 时生产日志保持 INFO 精简输出。
  debug_profile: bool = False
  # profile_steps 限制 debug profile 覆盖的前 N 个训练 step，0 表示不记录 step profile。
  profile_steps: int = 3
  # total_context is reserved for strict decoding of pre-history-budget artifacts.
  context_budget_kind: str = HISTORY_PREFIX
  # One-shot dataset transition: keep model/Adam/global steps, reset only the new dataset cursor.
  start_new_data_phase: bool = TRAINING_DEFAULTS.start_new_data_phase
  # One-shot confirmed Continue restart, bound to the exact latest saved source.
  restart_data_phase: bool = False
  restart_source_checkpoint: Path | None = None
  restart_source_sha256: str | None = None

  def __post_init__(self) -> None:
    if self.supervision_scope is not None:
      scope=resolve_supervision_scope(self.supervision_scope,train_start_tokens=self.train_start_tokens)
      object.__setattr__(self,"train_start_tokens",train_start_tokens_for_scope(scope))

  @property
  def resolved_supervision_scope(self) -> str:
    return resolve_supervision_scope(self.supervision_scope,train_start_tokens=self.train_start_tokens)

  def validate(self) -> None:
    if self.frozen_compute not in ("bf16", "mxfp8"):
      raise ValueError("未知的冻结矩阵计算模式")
    if self.frozen_compute != "bf16" and self.device != "cuda":
      raise ValueError("MXFP8 训练需要 CUDA")
    self.resolved_supervision_scope
    normalize_training_mode(self.training_mode)
    normalize_action_representation(self.action_representation)
    if self.prediction_window_ms is not None:
      from guipilot.window_policy import validate_prediction_window
      validate_prediction_window(self.prediction_window_ms)
      if self.action_representation != NATIVE_TEXT_V1:
        raise ValueError("双词元动作窗口要求原生 Qwen 分词表")
    if self.action_representation == NATIVE_TEXT_V1:
      if self.training_mode != JOINT:
        raise ValueError("原生分词训练固定联合训练主干、原生视觉塔和历史编码器")
      if self.loss_weighting != "uniform":
        raise ValueError("原生分词训练只支持等权交叉熵")
      if self.resolved_supervision_scope not in (INCLUDE_START_TOKENS, MOUSE_COORDINATES_ONLY):
        raise ValueError("原生分词训练只支持全样本或仅坐标，不提供起始标签屏蔽")
    if self.training_operation not in ("start", "continue"):
      raise ValueError("training_operation must be start or continue")
    if type(self.inherit_optimizer) is not bool:
      raise ValueError("inherit_optimizer must be a bool")
    if type(self.train_start_tokens) is not bool:
      raise ValueError("train_start_tokens must be a bool")
    if self.loss_weighting not in ("uniform", "inverse_frequency"):
      raise ValueError("loss_weighting must be 'uniform' or 'inverse_frequency'")
    if type(self.start_new_data_phase) is not bool:
      raise ValueError("start_new_data_phase must be a bool")
    if type(self.restart_data_phase) is not bool:
      raise ValueError("restart_data_phase must be a bool")
    if self.restart_data_phase:
      digest=self.restart_source_sha256
      if (self.training_operation!="continue" or not self.start_new_data_phase
          or self.restart_source_checkpoint is None or not isinstance(digest,str)
          or len(digest)!=64 or any(char not in '0123456789abcdef' for char in digest)):
        raise ValueError("restart-data-phase requires Continue and its exact confirmed checkpoint path/SHA256")
    elif self.restart_source_checkpoint is not None or self.restart_source_sha256 is not None:
      raise ValueError("restart source bindings are only valid with --restart-data-phase")
    if self.start_new_data_phase and self.context_budget_kind != HISTORY_PREFIX:
      raise ValueError("start-new-data-phase requires the history-prefix protocol")
    if self.context_budget_kind not in (HISTORY_PREFIX, TOTAL_CONTEXT):
      raise ValueError("unsupported context budget kind")
    for name in ("learning_rate", "pinned_frozen_parameter_gb"):
      if not math.isfinite(getattr(self, name)):
        raise ValueError(f"{name} must be finite")
    if self.learning_rate <= 0:
      raise ValueError("learning_rate must be positive")
    # 先校验 layer 调度，避免后续构造窗口时生成非法 layer 范围。
    self.schedule.validate()
    # 再校验序列打包，避免训练样本进入模型前出现非法上下文长度。
    self.sequence.validate()
    # 冻结主干 pinned host 参数预算不能为负数；0 表示不 pin 冻结主干参数。
    if self.pinned_frozen_parameter_gb < 0:
      # 负 pinned 预算无法映射到合法 CPU 内存规划。
      raise ValueError("pinned_frozen_parameter_gb cannot be negative")
    # profile_steps 不能为负；0 表示开启 DEBUG 日志但不采集 step 阶段耗时。
    if self.profile_steps < 0:
      # 负数没有可解释的 step profile 范围。
      raise ValueError("profile-steps cannot be negative")
    # 生产训练设备只支持 cuda/cpu 两种入口值。
    if self.device not in {"cuda", "cpu"}:
      # 非法设备应在构造 runtime 前暴露。
      raise ValueError("device must be 'cuda' or 'cpu'")
    # target_epochs 至少为 1，生产训练不能声明 0 轮 epoch。
    if self.target_epochs <= 0:
      # 0 或负数 epoch 没有训练目标语义。
      raise ValueError("target-epochs must be positive")
    # max_steps 允许 0 表示不额外限制，负数没有可解释语义。
    if self.max_steps < 0:
      # 负 step 会破坏剩余步数计算。
      raise ValueError("max-steps cannot be negative")
    # LoRA rank 必须为正，否则 qkv adapter 没有可训练参数。
    if self.lora_rank <= 0:
      # rank<=0 会使 LoRA 路径静默失效。
      raise ValueError("lora-rank must be positive")
    for name in ("shared_mlp_lora_rank", "expert_lora_rank", "dense_mlp_lora_rank", "head_lora_rank"):
      if getattr(self, name) <= 0:
        raise ValueError(f"{name} must be positive")
    for name in ("full_save_interval_steps", "full_save_interval_windows"):
      value = getattr(self, name)
      if type(value) is not int or value < 0:
        raise ValueError(f"{name.replace('_', '-')} must be a nonnegative integer")
    if self.full_save_interval_steps and self.full_save_interval_windows:
      raise ValueError("full-save-interval-windows cannot be combined with full-save-interval-steps")
    # Only the explicit legacy cadence places an extra boundary in the plan.
    if (
            self.full_save_interval_steps > 0
            and self.full_save_interval_steps % self.schedule.gradient_accumulation_steps != 0
    ):
      # 否则保存边界会提前提交一个不完整的 CPU AdamW 更新。
      raise ValueError("full-save-interval-steps must be divisible by gradient-accumulation-steps")
    # 非 dry-run 必须有 session 数据源。
    if not self.dry_run and not self.session_dirs:
      # 没有 session 时无法构造生产训练 batch。
      raise ValueError("production training requires one or more --session-dir")

  @property
  def max_history_prefix_tokens(self) -> int:
    return self.sequence.max_context_tokens

  @property
  def max_resident_layers(self) -> int:
    """The one production residency/checkpoint setting, owned by schedule."""
    return self.schedule.max_resident_layers

  @property
  def lora_recipe(self):
    from guipilot.models.qwen_lora import LoRARecipe
    return LoRARecipe(attention_rank=self.lora_rank, shared_mlp_rank=self.shared_mlp_lora_rank,
                      expert_rank=self.expert_lora_rank, dense_mlp_rank=self.dense_mlp_lora_rank,
                      head_rank=self.head_lora_rank)
