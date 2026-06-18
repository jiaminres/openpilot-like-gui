from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from guipilot.actions import GuiActionDecodeConfig, GuiActionTokenController
from guipilot.actions.parser import GUI_ACTION_BEGIN
from guipilot.data import GuiActionJsonlRecord, load_gui_action_jsonl
from guipilot.inference import generate_gui_action_from_prompt


@dataclass(frozen=True, slots=True)
class GuiActionEvalSampleResult:
  line_number: int
  token_exact_match: bool
  control_exact_match: bool
  target_offsets: tuple[int, ...]
  predicted_offsets: tuple[int, ...]
  target_controls: tuple[str, ...]
  predicted_controls: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GuiActionEvalReport:
  sample_count: int
  token_exact_count: int
  control_exact_count: int
  results: tuple[GuiActionEvalSampleResult, ...]

  @property
  def token_exact_accuracy(self) -> float:
    return _ratio(self.token_exact_count, self.sample_count)

  @property
  def control_exact_accuracy(self) -> float:
    return _ratio(self.control_exact_count, self.sample_count)

  def to_json_dict(self) -> dict[str, Any]:
    return {
      "sample_count": self.sample_count,
      "token_exact_count": self.token_exact_count,
      "control_exact_count": self.control_exact_count,
      "token_exact_accuracy": self.token_exact_accuracy,
      "control_exact_accuracy": self.control_exact_accuracy,
      "samples": [
        {
          "line_number": result.line_number,
          "token_exact_match": result.token_exact_match,
          "control_exact_match": result.control_exact_match,
          "target_offsets": list(result.target_offsets),
          "predicted_offsets": list(result.predicted_offsets),
          "target_controls": list(result.target_controls),
          "predicted_controls": list(result.predicted_controls),
        }
        for result in self.results
      ],
    }


def evaluate_gui_action_jsonl(
  model,
  dataset_path: str | Path,
  *,
  device: str | torch.device = "cpu",
  limit: int | None = None,
  decode_config: GuiActionDecodeConfig | None = None,
  controller: GuiActionTokenController | None = None,
) -> GuiActionEvalReport:
  path = Path(dataset_path)
  records = load_gui_action_jsonl(path, limit=limit)
  controller = controller or GuiActionTokenController()
  results = tuple(
    _evaluate_record(
      model,
      record,
      root=path.parent,
      device=device,
      decode_config=decode_config,
      controller=controller,
    )
    for record in records
  )
  return GuiActionEvalReport(
    sample_count=len(results),
    token_exact_count=sum(1 for result in results if result.token_exact_match),
    control_exact_count=sum(1 for result in results if result.control_exact_match),
    results=results,
  )


def _evaluate_record(
  model,
  record: GuiActionJsonlRecord,
  *,
  root: Path,
  device: str | torch.device,
  decode_config: GuiActionDecodeConfig | None,
  controller: GuiActionTokenController,
) -> GuiActionEvalSampleResult:
  sample = record.sample
  history_clips = None
  if sample.visual_memory_paths:
    history_clips = torch.from_numpy(_load_visual_memory_clips(sample.visual_memory_paths, root=root)).unsqueeze(0)
  predicted = generate_gui_action_from_prompt(
    model,
    sample.prompt,
    history_clips=history_clips,
    decode_config=decode_config,
    controller=controller,
    device=device,
  )
  target_plan = controller.plan_tokens(sample.target_action_ids, strict=True, require_commit=True)
  predicted_action_ids = _action_block_ids(predicted.token_ids)
  target_controls = tuple(control.summary() for control in target_plan.controls)
  predicted_controls = tuple(control.summary() for control in predicted.control_plan.controls)
  return GuiActionEvalSampleResult(
    line_number=record.line_number,
    token_exact_match=predicted_action_ids == sample.target_action_ids,
    control_exact_match=predicted_controls == target_controls,
    target_offsets=_offsets(sample.target_action_ids),
    predicted_offsets=_offsets(predicted_action_ids),
    target_controls=target_controls,
    predicted_controls=predicted_controls,
  )


def _offsets(token_ids: tuple[int, ...]) -> tuple[int, ...]:
  from guipilot.models.gui_tokens import GUI_BASE_TOKEN_ID

  return tuple(token_id - GUI_BASE_TOKEN_ID for token_id in token_ids)


def _action_block_ids(token_ids: tuple[int, ...]) -> tuple[int, ...]:
  try:
    start = token_ids.index(GUI_ACTION_BEGIN)
  except ValueError:
    return tuple(token_ids)
  return tuple(token_ids[start:])


def _load_visual_memory_clips(paths: tuple[str, ...], *, root: Path) -> np.ndarray:
  clips: list[np.ndarray] = []
  for relative_path in paths:
    path = root / relative_path
    clip = np.load(path)
    if clip.ndim != 3:
      raise ValueError(f"{path}: expected clip shape C x H x W, got {clip.shape}")
    if clip.shape[0] != 12:
      raise ValueError(f"{path}: expected 12 channels, got {clip.shape[0]}")
    if clip.dtype != np.uint8:
      raise ValueError(f"{path}: expected uint8 clip, got {clip.dtype}")
    clips.append(clip)
  return np.stack(clips, axis=0)


def _ratio(numerator: int, denominator: int) -> float:
  return 0.0 if denominator == 0 else numerator / denominator
