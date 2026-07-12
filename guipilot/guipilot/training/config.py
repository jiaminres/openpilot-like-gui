from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from guipilot.data import SequencePackingConfig, SUPERVISION_POLICIES, SUPERVISION_POLICY_ALL
from guipilot.models.qwen_gui_vla import DEFAULT_QWEN36_LOCAL_PATH
from guipilot.models.qwen_lora import DEFAULT_QWEN36_QKV_LORA_RANK
from guipilot.training.schedule import TrainingScheduleConfig


DEFAULT_PINNED_FROZEN_PARAMETER_GB = 60.0


@dataclass(frozen=True, slots=True)
class TrainingRuntimeConfig:
  # model_path 指向生产训练要加载的 Qwen3.6 基座或本地模型目录。
  model_path: Path = DEFAULT_QWEN36_LOCAL_PATH
  # schedule 保存 layer 窗口、梯度桶和 H2D/D2H 驻留粒度等训练调度参数。
  schedule: TrainingScheduleConfig = TrainingScheduleConfig()
  # sequence 保存上下文长度、样本打包和监督 token 序列的构造参数。
  sequence: SequencePackingConfig = SequencePackingConfig()
  # output_dir 是训练指标、checkpoint 和导出权重的默认写入根目录。
  output_dir: Path = Path("outputs") / "train"
  # device 是训练目标设备，生产演示默认使用 cuda，测试可显式切到 cpu。
  device: str = "cuda"
  # session_dirs 是生产训练唯一数据源，按传入顺序构造 session cycler。
  session_dirs: tuple[Path, ...] = ()
  # supervision_policy 控制 session 中哪些 turn 会产生监督样本。
  supervision_policy: str = SUPERVISION_POLICY_ALL
  # history_turn_sample_ratio 控制非关键 observation/action turn 抽样比例，关键 turn 不受影响。
  history_turn_sample_ratio: float = 1.0
  # target_epochs 是本次训练希望累计完成的 session epoch 数。
  target_epochs: int = 1
  # max_steps 限制当前进程最多执行多少 step；0 表示按 epoch 计划跑完。
  max_steps: int = 10
  # learning_rate 是 resident LoRA/非主干 CPU AdamW 的学习率。
  learning_rate: float = 1e-3
  # lora_rank 控制 Qwen 文本 qkv LoRA adapter 的低秩宽度。
  lora_rank: int = DEFAULT_QWEN36_QKV_LORA_RANK
  # full_save_interval_steps 控制每隔多少 step 保存一次完整可恢复 artifact。
  full_save_interval_steps: int = 100
  # qat_routed_experts 显式启用 routed expert QAT 后处理。
  qat_routed_experts: bool = False
  # continuous_cache_block_size_tokens 是 full attention KV cache 的 block 粒度。
  continuous_cache_block_size_tokens: int = 128
  # metrics_jsonl 是 step 指标输出文件；None 时使用 output_dir 下的默认路径。
  metrics_jsonl: Path | None = None
  # max_resident_parameter_gb 表示 GPU 可同时驻留的冻结主干参数上限；生产训练必须传入正数。
  max_resident_parameter_gb: float = 0.0
  # pinned_frozen_parameter_gb 表示最多把多少冻结主干 CPU 参数转成 pinned host 内存。
  pinned_frozen_parameter_gb: float = DEFAULT_PINNED_FROZEN_PARAMETER_GB
  # dry_run 让入口只验证配置和数据路径，不执行真实反向与权重更新。
  dry_run: bool = False
  # debug_profile 控制日志等级和训练阶段耗时 profile，False 时生产日志保持 INFO 精简输出。
  debug_profile: bool = False
  # profile_steps 限制 debug profile 覆盖的前 N 个训练 step，0 表示不记录 step profile。
  profile_steps: int = 3

  def validate(self) -> None:
    # 先校验 layer 调度，避免后续构造窗口时生成非法 layer 范围。
    self.schedule.validate()
    # 再校验序列打包，避免训练样本进入模型前出现非法上下文长度。
    self.sequence.validate()
    # 最大驻留参数预算不能为负数；生产训练入口会额外要求它为正数。
    if self.max_resident_parameter_gb < 0:
      # 负预算无法映射到合法显存资源约束。
      raise ValueError("max_resident_parameter_gb cannot be negative")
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
    # 监督策略必须来自 session_training.py 的固定集合。
    if self.supervision_policy not in SUPERVISION_POLICIES:
      # 非法策略会导致 session 样本筛选语义不明确。
      raise ValueError(f"unsupported supervision_policy: {self.supervision_policy}")
    # 非关键完整 turn 抽样比例必须在 [0, 1]；0 表示只保留关键历史，1 表示不抽样。
    if not (0.0 <= self.history_turn_sample_ratio <= 1.0):
      # 超出范围无法转换成稳定的历史 turn 保留步长。
      raise ValueError("history-turn-sample-ratio must be in [0, 1]")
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
    # full_save_interval_steps 小于 0 会破坏保存边界计算。
    if self.full_save_interval_steps < 0:
      # 负保存间隔无法映射到 step 边界。
      raise ValueError("full-save-interval-steps cannot be negative")
    # 固定保存会切分 loop segment，边界必须落在完整梯度累积窗口末尾。
    if (
            self.full_save_interval_steps > 0
            and self.full_save_interval_steps % self.schedule.gradient_accumulation_steps != 0
    ):
      # 否则保存边界会提前提交一个不完整的 CPU AdamW 更新。
      raise ValueError("full-save-interval-steps must be divisible by gradient-accumulation-steps")
    # continuous cache block 必须能容纳至少一个 token。
    if self.continuous_cache_block_size_tokens <= 0:
      # 0 token block 无法创建 KV cache。
      raise ValueError("continuous-cache-block-size-tokens must be positive")
    # 非 dry-run 必须有 session 数据源。
    if not self.dry_run and not self.session_dirs:
      # 没有 session 时无法构造生产训练 batch。
      raise ValueError("production training requires one or more --session-dir")
