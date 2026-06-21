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
  # line_number 是样本在 jsonl 中的行号。
  line_number: int

  # token_exact_match 表示预测 action token 是否与目标完全一致。
  token_exact_match: bool

  # control_exact_match 表示解码后的 GuiControl 序列是否与目标完全一致。
  control_exact_match: bool

  # target/predicted_offsets 便于报告展示 GUI token offset，而不是完整词表 id。
  target_offsets: tuple[int, ...]
  predicted_offsets: tuple[int, ...]

  # target/predicted_controls 是 control.summary() 的文本形式。
  target_controls: tuple[str, ...]
  predicted_controls: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GuiActionEvalReport:
  # sample_count 是参与评估的样本数。
  sample_count: int

  # token/control exact count 是完全匹配样本数。
  token_exact_count: int
  control_exact_count: int

  # results 保存逐样本评估结果。
  results: tuple[GuiActionEvalSampleResult, ...]

  @property
  def token_exact_accuracy(self) -> float:
    # token 完全匹配率。
    return _ratio(self.token_exact_count, self.sample_count)

  @property
  def control_exact_accuracy(self) -> float:
    # 控制计划完全匹配率。
    return _ratio(self.control_exact_count, self.sample_count)

  def to_json_dict(self) -> dict[str, Any]:
    # 转为评估报告 JSON 结构。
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
  # dataset_path 是 GUI action jsonl 数据集。
  path = Path(dataset_path)

  # load_gui_action_jsonl 会解析 prompt、target action 和视觉 memory 路径。
  records = load_gui_action_jsonl(path, limit=limit)

  # controller 用于把 token 解析成 GuiControl。
  controller = controller or GuiActionTokenController()

  # 逐条样本调用模型并比较 token/control。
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

  # 汇总样本数和 exact match 计数。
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
  # sample 是 jsonl 中的结构化监督样本。
  sample = record.sample

  # 若样本带历史视觉 memory 路径，则加载为 [1, M, 12, H/2, W/2]。
  history_clips = None
  if sample.visual_memory_paths:
    history_clips = torch.from_numpy(_load_visual_memory_clips(sample.visual_memory_paths, root=root)).unsqueeze(0)

  # 使用 prompt 和可选 history_clips 调用模型生成 action。
  predicted = generate_gui_action_from_prompt(
    model,
    sample.prompt,
    history_clips=history_clips,
    decode_config=decode_config,
    controller=controller,
    device=device,
  )

  # 目标 token 用同一个 controller 解析，确保比较的是执行语义。
  target_plan = controller.plan_tokens(sample.target_action_ids, strict=True, require_commit=True)

  # 预测 token 可能包含 prompt prefix，这里只取 action block。
  predicted_action_ids = _action_block_ids(predicted.token_ids)

  # 控制计划用 summary 文本比较，方便报告可读。
  target_controls = tuple(control.summary() for control in target_plan.controls)
  predicted_controls = tuple(control.summary() for control in predicted.control_plan.controls)

  # 返回逐样本评估结果。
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
  # 延迟导入 GUI_BASE_TOKEN_ID，避免 eval 模块导入时加载模型相关依赖。
  from guipilot.models.gui_tokens import GUI_BASE_TOKEN_ID

  # offset 更适合人工检查 GUI token 序列。
  return tuple(token_id - GUI_BASE_TOKEN_ID for token_id in token_ids)


def _action_block_ids(token_ids: tuple[int, ...]) -> tuple[int, ...]:
  try:
    # 找到 GUI_ACTION_BEGIN 后只保留 action block。
    start = token_ids.index(GUI_ACTION_BEGIN)
  except ValueError:
    # 没找到 begin 时返回原 token 序列，让 mismatch 暴露出来。
    return tuple(token_ids)
  return tuple(token_ids[start:])


def _load_visual_memory_clips(paths: tuple[str, ...], *, root: Path) -> np.ndarray:
  # clips 保存每个历史视觉 npy 文件。
  clips: list[np.ndarray] = []
  for relative_path in paths:
    # visual memory 路径相对 jsonl 所在目录解析。
    path = root / relative_path
    clip = np.load(path)

    # clip 必须是 [12, H/2, W/2]。
    if clip.ndim != 3:
      raise ValueError(f"{path}: expected clip shape C x H x W, got {clip.shape}")
    if clip.shape[0] != 12:
      raise ValueError(f"{path}: expected 12 channels, got {clip.shape[0]}")
    if clip.dtype != np.uint8:
      raise ValueError(f"{path}: expected uint8 clip, got {clip.dtype}")
    clips.append(clip)

  # 输出 [M, 12, H/2, W/2]。
  return np.stack(clips, axis=0)


def _ratio(numerator: int, denominator: int) -> float:
  # 空样本报告准确率为 0，避免除零。
  return 0.0 if denominator == 0 else numerator / denominator
