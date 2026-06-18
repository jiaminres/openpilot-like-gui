from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from guipilot.actions import GuiActionDecodeConfig, GuiActionDecodeResult, GuiActionTokenController
from guipilot.capture.preprocess import rgb_frames_to_yuv420_history_clips
from guipilot.inference.prompt import GuiPrompt, GuiVisualMemorySlot, build_gui_prompt
from guipilot.inference.qwen_action import generate_gui_action_from_prompt


@dataclass(frozen=True, slots=True)
class GuiAgentRuntimeConfig:
  task_token_ids: tuple[int, ...]
  visual_memory_slots: int = 2
  dt_ms: int = 50
  max_action_history_tokens: int = 512
  include_current_image_block: bool = True
  device: str | torch.device = "cpu"
  decode_config: GuiActionDecodeConfig | None = None

  @classmethod
  def from_sequences(
    cls,
    *,
    task_token_ids: Sequence[int],
    visual_memory_slots: int = 2,
    dt_ms: int = 50,
    max_action_history_tokens: int = 512,
    include_current_image_block: bool = True,
    device: str | torch.device = "cpu",
    decode_config: GuiActionDecodeConfig | None = None,
  ) -> "GuiAgentRuntimeConfig":
    task = tuple(_validate_non_negative_int(token_id, f"task_token_ids[{index}]") for index, token_id in enumerate(task_token_ids))
    if not task:
      raise ValueError("task_token_ids cannot be empty")
    if visual_memory_slots <= 0:
      raise ValueError("visual_memory_slots must be positive")
    if dt_ms <= 0:
      raise ValueError("dt_ms must be positive")
    if max_action_history_tokens < 0:
      raise ValueError("max_action_history_tokens cannot be negative")
    return cls(
      task_token_ids=task,
      visual_memory_slots=visual_memory_slots,
      dt_ms=dt_ms,
      max_action_history_tokens=max_action_history_tokens,
      include_current_image_block=include_current_image_block,
      device=device,
      decode_config=decode_config,
    )


@dataclass(frozen=True, slots=True)
class GuiAgentStepResult:
  step_index: int
  prompt: GuiPrompt
  history_clips_shape: tuple[int, ...]
  action_result: GuiActionDecodeResult
  events: tuple[str, ...]
  action_history_token_count_before: int
  action_history_token_count_after: int


class GuiVisualMemoryBuffer:
  def __init__(self, slots: int):
    if slots <= 0:
      raise ValueError("slots must be positive")
    self.slots = slots
    self._frames: deque[np.ndarray] = deque(maxlen=slots)
    self._frame_indices: deque[int] = deque(maxlen=slots)

  def append(self, rgb_frame: np.ndarray, *, frame_index: int) -> None:
    frame = _validate_rgb_frame(rgb_frame)
    self._frames.append(frame.copy())
    self._frame_indices.append(frame_index)

  def clips_and_slots(self, *, dt_ms: int) -> tuple[torch.Tensor, tuple[GuiVisualMemorySlot, ...]]:
    if not self._frames:
      raise ValueError("visual memory buffer is empty")
    frames = list(self._frames)
    frame_indices = list(self._frame_indices)
    while len(frames) < self.slots:
      frames.insert(0, frames[0])
      frame_indices.insert(0, frame_indices[0])
    clips = rgb_frames_to_yuv420_history_clips(frames)
    slots = tuple(GuiVisualMemorySlot(dt_ms=dt_ms, frame_index=index) for index in frame_indices)
    return torch.from_numpy(clips).unsqueeze(0), slots


class GuiAgentRuntime:
  def __init__(
    self,
    *,
    model: Any,
    executor: Any,
    controller: GuiActionTokenController | None = None,
    config: GuiAgentRuntimeConfig,
  ):
    self.model = model
    self.executor = executor
    self.controller = controller or GuiActionTokenController()
    self.config = config
    self.visual_memory = GuiVisualMemoryBuffer(config.visual_memory_slots)
    self.action_history_token_ids: list[int] = []
    self.step_index = 0

  def step(self, rgb_frame: np.ndarray) -> GuiAgentStepResult:
    self.visual_memory.append(rgb_frame, frame_index=self.step_index)
    history_clips, visual_slots = self.visual_memory.clips_and_slots(dt_ms=self.config.dt_ms)
    history_before = len(self.action_history_token_ids)
    prompt = build_gui_prompt(
      task_token_ids=self.config.task_token_ids,
      visual_memory_slots=visual_slots,
      action_history_token_ids=tuple(self.action_history_token_ids),
      include_current_image_block=self.config.include_current_image_block,
    )
    action_result = generate_gui_action_from_prompt(
      self.model,
      prompt,
      history_clips=history_clips,
      decode_config=self.config.decode_config,
      controller=self.controller,
      device=self.config.device,
    )
    for control in action_result.control_plan.controls:
      self.executor.execute(control)
    events = tuple(self.executor.drain())
    self._append_action_history(action_result.token_ids)
    result = GuiAgentStepResult(
      step_index=self.step_index,
      prompt=prompt,
      history_clips_shape=tuple(history_clips.shape),
      action_result=action_result,
      events=events,
      action_history_token_count_before=history_before,
      action_history_token_count_after=len(self.action_history_token_ids),
    )
    self.step_index += 1
    return result

  def _append_action_history(self, token_ids: Sequence[int]) -> None:
    if self.config.max_action_history_tokens == 0:
      return
    self.action_history_token_ids.extend(int(token_id) for token_id in token_ids)
    overflow = len(self.action_history_token_ids) - self.config.max_action_history_tokens
    if overflow > 0:
      del self.action_history_token_ids[:overflow]


def _validate_rgb_frame(rgb_frame: np.ndarray) -> np.ndarray:
  frame = np.asarray(rgb_frame)
  if frame.ndim != 3 or frame.shape[2] != 3:
    raise ValueError("rgb_frame must have shape H x W x 3")
  if frame.shape[0] % 2 or frame.shape[1] % 2:
    raise ValueError("rgb_frame height and width must be even")
  return frame


def _validate_non_negative_int(value: int, name: str) -> int:
  if isinstance(value, bool) or not isinstance(value, int):
    raise ValueError(f"{name} must be an integer")
  if value < 0:
    raise ValueError(f"{name} must be non-negative")
  return int(value)
