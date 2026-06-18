from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from guipilot.data import SequencePackingConfig
from guipilot.models.qwen_gui_vla import DEFAULT_QWEN36_LOCAL_PATH
from guipilot.training.schedule import TrainingScheduleConfig


@dataclass(frozen=True, slots=True)
class TrainingRuntimeConfig:
  model_path: Path = DEFAULT_QWEN36_LOCAL_PATH
  schedule: TrainingScheduleConfig = TrainingScheduleConfig()
  sequence: SequencePackingConfig = SequencePackingConfig()
  output_dir: Path = Path("outputs") / "train"
  pinned_memory_budget_gb: float = 0.0
  dry_run: bool = False

  def validate(self) -> None:
    self.schedule.validate()
    self.sequence.validate()
    if self.pinned_memory_budget_gb < 0:
      raise ValueError("pinned_memory_budget_gb cannot be negative")
