from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from guipilot.data import SequencePackingConfig
from guipilot.models.qwen_gui_vla import DEFAULT_QWEN36_LOCAL_PATH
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
      raise ValueError("profile_steps cannot be negative")
