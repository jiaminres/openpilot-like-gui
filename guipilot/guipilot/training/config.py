from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from guipilot.data import SequencePackingConfig
from guipilot.models.qwen_gui_vla import DEFAULT_QWEN36_LOCAL_PATH
from guipilot.training.schedule import TrainingScheduleConfig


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
  # pinned_memory_budget_gb 为 0 时走自动预算；非零值表示用户显式限制 pinned 总预算。
  pinned_memory_budget_gb: float = 0.0
  # dry_run 让入口只验证配置和数据路径，不执行真实反向与权重更新。
  dry_run: bool = False

  def validate(self) -> None:
    # 先校验 layer 调度，避免后续构造窗口时生成非法 layer 范围。
    self.schedule.validate()
    # 再校验序列打包，避免训练样本进入模型前出现非法上下文长度。
    self.sequence.validate()
    # pinned 预算不能为负数；0 已被约定为自动预算模式。
    if self.pinned_memory_budget_gb < 0:
      # 负预算无法映射到任何合法 pinned 分配策略，直接阻止训练启动。
      raise ValueError("pinned_memory_budget_gb cannot be negative")
