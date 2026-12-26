from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from collections.abc import Sequence

import numpy as np
import torch

from guipilot.actions import GuiActionDecodeConfig, GuiActionTokenController
from guipilot.data import GuiActionJsonlRecord, load_gui_action_jsonl
from guipilot.data.gui_action import _load_native_current_image
from guipilot.inference import generate_gui_action_from_prompt
from guipilot.models.gui_tokens import GUI_ACTION_STEP_BEGIN, QWEN_IM_END_TOKEN_ID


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
  # Window IDs and native BPE IDs belong to a separate, offline-only namespace.
  window: dict[str, Any] | None = None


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
          **(result.window if result.window is not None else {
            "target_offsets": list(result.target_offsets),
            "predicted_offsets": list(result.predicted_offsets),
          }),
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


def evaluate_gui_session_samples(
  model,
  samples: Sequence,
  *,
  tokenizer,
  device: str | torch.device = "cpu",
  max_context_tokens: int = 8192,
  decode_config: GuiActionDecodeConfig | None = None,
  intention_mode: str = "optional",
) -> GuiActionEvalReport:
  """Offline action agreement using the production Qwen/vision input path.

  Recorded history is teacher-forced, not a closed-loop task-success test.
  No current target tokens are supplied to the model, and no input executor is
  constructed. Intention text is generated but action controls are scored.
  """
  from guipilot.data.session_training import build_session_training_batch
  from guipilot.inference.prompt import GuiPrompt
  from guipilot.models.gui_tokens import GUI_FRAME_MEMORY_PAD_ID
  from guipilot.action_representation import GUI_TOKENS_V1, NATIVE_TEXT_V1
  from guipilot.inference.native_action import generate_native_action_from_prompt

  controller = None
  results = []
  for index, sample in enumerate(samples):
    if not sample.turn.loss_enabled:
      continue
    if getattr(sample, "summary_reserve", 0):
      from guipilot.training.intent_summary import resolve_evaluation_sample
      sample = resolve_evaluation_sample(samples, index, model, device)
    batch = build_session_training_batch(
      (sample,), max_context_tokens=max_context_tokens, context_budget_kind="history_prefix",
      shared_prefix_token_count=0, shared_prefix_history_count=0,
      continuous_segment_id=sample.continuous_segment_id,
    )
    context_length = batch.context_lengths[0]
    context = tuple(int(value) for value in batch.input_ids[0, :context_length].tolist())
    representation = getattr(sample, "action_representation", getattr(model, "action_representation", GUI_TOKENS_V1))
    if getattr(model, "action_representation", representation) != representation:
      raise ValueError("Evaluation sample action representation disagrees with the model")
    if representation == NATIVE_TEXT_V1:
      mask = getattr(batch, "history_memory_mask", None)
      if mask is None or mask.dtype != torch.bool or mask.shape != batch.input_ids.shape:
        raise ValueError("Native evaluation requires an explicit bool history memory mask")
      positions = tuple(int(i) for i in mask[0, :context_length].nonzero().flatten().tolist())
    else:
      positions = tuple(i for i, value in enumerate(context) if value == GUI_FRAME_MEMORY_PAD_ID)
    frame_indices = () if batch.frame_indices is None else tuple(int(value) for value in batch.frame_indices[0].tolist())
    if len(positions) != len(frame_indices):
      raise RuntimeError("Evaluation history embeddings and prompt positions disagree")
    prompt = GuiPrompt(context, positions, frame_indices, (0, 0),
                       (len(sample.base_context_ids), len(sample.base_context_ids)+sample.history_token_count),
                       action_representation=representation)
    model_kwargs = {}
    for name in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"):
      value = getattr(batch, name)
      if value is not None:
        model_kwargs[name] = value
    mm_types = None if batch.mm_token_type_ids is None else batch.mm_token_type_ids[:, :context_length]
    window_ms = getattr(sample.turn, "prediction_window_ms", None)
    if window_ms is not None:
      from guipilot.inference.qwen_action import QwenActionLogitsProvider
      from guipilot.inference.window_action import generate_window_unconstrained, compare_window_prediction

      if representation != NATIVE_TEXT_V1 or intention_mode == "required":
        raise ValueError("Window evaluation requires native BPE and free generation; intentions are optional")
      provider = QwenActionLogitsProvider.from_prompt(
        model, prompt, history_clips=batch.history_clips, model_kwargs=model_kwargs,
        mm_token_type_ids=mm_types, device=device, use_incremental_cache=True)
      generated = generate_window_unconstrained(provider, tokenizer, window_ms=window_ms,
                                                assistant_prefix_ids=sample.turn.assistant_prefix_ids,
                                                initial_state=sample.turn.current_input_state)
      del provider  # release the per-sample cache before the next prefill
      if generated["generation_error"]:
        raise RuntimeError(generated["generation_error"]["message"])
      comparison = compare_window_prediction(sample, generated)
      results.append(GuiActionEvalSampleResult(
        line_number=int(sample.turn.source_step)+1,
        token_exact_match=comparison["token_exact_match"], control_exact_match=comparison["control_exact_match"],
        target_offsets=(), predicted_offsets=(),
        target_controls=tuple(comparison["target_controls"]), predicted_controls=tuple(generated["predicted_controls"]),
        window=dict(window_id=comparison["window_id"], prediction_window_ms=window_ms,
                    assistant_prefix_ids=comparison["assistant_prefix_ids"],
                    session_id=sample.turn.session_id,
                    recorded_duration_ms=comparison["recorded_duration_ms"],
                    target_duration_ms=comparison["target_duration_ms"],
                    target_intention_text=comparison["target_intention_text"],
                    predicted_intention_text=generated["intention_text"],
                    intention_exact_match=comparison["intention_exact_match"],
                    predicted_duration_ms=generated["predicted_duration_ms"],
                    target_token_ids=comparison["target_token_ids"], predicted_token_ids=generated["raw_token_ids"],
                    decoded_text=generated["decoded_text"], stop_reason=generated["stop_reason"],
                    strict_parse_ok=generated["strict_parse_ok"], strict_parse_error=generated["strict_parse_error"]),
      ))
      continue
    if controller is None:
      controller = GuiActionTokenController()
    generator = generate_native_action_from_prompt if representation == NATIVE_TEXT_V1 else generate_gui_action_from_prompt
    extras = ({"tokenizer": tokenizer} if representation == NATIVE_TEXT_V1 else
              {"intention_separator_token_ids": tuple(tokenizer.encode("\n", add_special_tokens=False))})
    predicted = generator(
      model, prompt, history_clips=batch.history_clips, model_kwargs=model_kwargs,
      mm_token_type_ids=mm_types, device=device, decode_config=decode_config,
      controller=controller, use_incremental_cache=True, intention_mode=intention_mode,
      **extras,
    )
    target_ids = tuple(sample.turn.action_token_ids)
    target_plan = controller.plan_tokens(target_ids, strict=True)
    predicted_ids = (predicted.semantic_action_token_ids if representation == NATIVE_TEXT_V1 else
                     _action_block_ids(tuple(predicted.token_ids)))
    target_controls = tuple(control.summary() for control in target_plan.controls)
    predicted_controls = tuple(control.summary() for control in predicted.controls)
    results.append(GuiActionEvalSampleResult(
      line_number=int(sample.turn.source_step)+1,
      token_exact_match=predicted_ids == target_ids,
      control_exact_match=predicted_controls == target_controls,
      target_offsets=_offsets(target_ids), predicted_offsets=_offsets(predicted_ids),
      target_controls=target_controls, predicted_controls=predicted_controls,
    ))
  if not results:
    raise ValueError("Selected evaluation samples contain no included supervision")
  return GuiActionEvalReport(
    sample_count=len(results), token_exact_count=sum(r.token_exact_match for r in results),
    control_exact_count=sum(r.control_exact_match for r in results), results=tuple(results),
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

  # Optional single-source history memory, [1, M, 6, H/2, W/2].
  history_clips = None
  if sample.visual_memory_paths:
    history_clips = torch.from_numpy(_load_visual_memory_clips(sample.visual_memory_paths, root=root)).unsqueeze(0)

  model_kwargs = None
  mm_token_type_ids = None
  if sample.native_current_image_path:
    payload = _load_native_current_image(
      root / sample.native_current_image_path,
      image_token_id=int(sample.native_image_token_id),
    )
    model_kwargs = {
      "pixel_values": torch.from_numpy(payload["pixel_values"]),
      "image_grid_thw": torch.from_numpy(payload["image_grid_thw"]).view(1, 3),
    }
    mm_token_type_ids = torch.zeros((1, len(sample.prompt.token_ids)), dtype=torch.int32)
    prompt_ids = torch.tensor(sample.prompt.token_ids, dtype=torch.long)
    mm_token_type_ids[0, prompt_ids == int(sample.native_image_token_id)] = 1

  # 使用 prompt 和可选 history_clips 调用模型生成 action。
  predicted = generate_gui_action_from_prompt(
    model,
    sample.prompt,
    history_clips=history_clips,
    model_kwargs=model_kwargs,
    mm_token_type_ids=mm_token_type_ids,
    decode_config=decode_config,
    controller=controller,
    device=device,
    intention_mode="disabled",
  )

  # 目标 token 用同一个 controller 解析，确保比较的是执行语义。
  target_plan = controller.plan_tokens(sample.target_action_ids, strict=True)

  # 预测 token 可能包含 prompt prefix，这里只取 action block。
  predicted_action_ids = _action_block_ids(predicted.token_ids)

  # 控制计划用 summary 文本比较，方便报告可读。
  target_controls = tuple(control.summary() for control in target_plan.controls)
  predicted_controls = tuple(control.summary() for control in predicted.controls)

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
    # 找到第一个 step_begin 后只保留 action step 序列。
    start = token_ids.index(GUI_ACTION_STEP_BEGIN)
  except ValueError:
    # 没找到 step_begin 时返回原 token 序列，让 mismatch 暴露出来。
    return tuple(token_ids)
  result = tuple(token_ids[start:])
  return result[:-1] if result and result[-1] == QWEN_IM_END_TOKEN_ID else result


def _load_visual_memory_clips(paths: tuple[str, ...], *, root: Path) -> np.ndarray:
  # clips 保存每个历史视觉 npy 文件。
  clips: list[np.ndarray] = []
  for relative_path in paths:
    # visual memory 路径相对 jsonl 所在目录解析。
    path = root / relative_path
    clip = np.load(path)

    # Single-source YUV6 only; do not accept legacy paired pixels.
    if clip.ndim != 3:
      raise ValueError(f"{path}: expected clip shape C x H x W, got {clip.shape}")
    if clip.shape[0] != 6:
      raise ValueError(f"{path}: expected 6 single-source channels, got {clip.shape[0]}")
    if clip.dtype != np.uint8:
      raise ValueError(f"{path}: expected uint8 clip, got {clip.dtype}")
    clips.append(clip)

  # Single-image output [M, 6, H/2, W/2].
  return np.stack(clips, axis=0)


def _ratio(numerator: int, denominator: int) -> float:
  # 空样本报告准确率为 0，避免除零。
  return 0.0 if denominator == 0 else numerator / denominator
