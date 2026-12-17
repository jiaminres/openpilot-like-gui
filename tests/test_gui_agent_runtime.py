from types import SimpleNamespace

import numpy as np
import torch

from guipilot.actions import GuiActionTokenController
from guipilot.controls.safety import SafetyLimits
from guipilot.executor import DryRunKeyboardMouseExecutor
from guipilot.executor import ControlPlanScheduler
from guipilot.inference import GuiAgentRuntime, GuiAgentRuntimeConfig, GuiVisualMemoryBuffer
from guipilot.models.gui_tokens import FINAL_VOCAB_SIZE, gui_token_id


def test_visual_memory_buffer_pads_until_full():
  buffer = GuiVisualMemoryBuffer(slots=2)
  buffer.append(_frame(0), frame_index=7)

  clips, frame_indices = buffer.clips_and_frame_indices()

  assert clips.shape == (1, 2, 6, 4, 8)
  assert frame_indices == (7, 7)


def test_gui_agent_runtime_runs_two_online_steps_and_updates_action_history():
  model = ScriptedRuntimeModel([4373, 8, 2191 + 520, 3215 + 512, 5] * 2)
  executor = DryRunKeyboardMouseExecutor()
  runtime = GuiAgentRuntime(
    model=model,
    executor=executor,
    controller=GuiActionTokenController(limits=SafetyLimits(max_mouse_delta=4)),
    config=GuiAgentRuntimeConfig.from_sequences(task_token_ids=[101, 102], visual_memory_slots=2, device="cpu"),
  )

  first = runtime.step(_frame(0))
  second = runtime.step(_frame(1))

  assert first.step_index == 0
  assert second.step_index == 1
  assert first.history_clips_shape == (1, 2, 6, 4, 8)
  assert second.history_clips_shape == (1, 2, 6, 4, 8)
  assert first.action_history_token_count_before == 0
  assert first.action_history_token_count_after == 6
  assert second.action_history_token_count_before == 6
  assert second.action_history_token_count_after == 12
  assert first.action_result.token_ids[0] == gui_token_id(4)
  assert first.events == ("MOVE dx=4 dy=0 duration=50ms",)
  assert second.events == ("MOVE dx=4 dy=0 duration=50ms",)
  assert model.last_history_shape == [1, 2, 6, 4, 8]
  assert model.last_frame_indices == [[0, 1]]


def test_gui_agent_runtime_can_disable_action_history():
  model = ScriptedRuntimeModel([4373, 5])
  runtime = GuiAgentRuntime(
    model=model,
    executor=DryRunKeyboardMouseExecutor(),
    config=GuiAgentRuntimeConfig.from_sequences(
      task_token_ids=[101],
      visual_memory_slots=1,
      max_action_history_tokens=0,
      device="cpu",
    ),
  )

  result = runtime.step(_frame(0))

  assert result.action_history_token_count_after == 0
  assert runtime.action_history_token_ids == []


def test_text_runtime_uses_native_current_image_then_compressed_completed_history():
  model = NativeAwareScriptedRuntimeModel([4, 4373, 5] * 3)
  clock = FakeClock()
  runtime = GuiAgentRuntime(
    model=model,
    executor=DryRunKeyboardMouseExecutor(),
    config=GuiAgentRuntimeConfig.from_text(
      tokenizer=TinyTokenizer(),
      system_prompt="system",
      task_text="click the target",
      visual_memory_slots=2,
      device="cpu",
    ),
    scheduler=ControlPlanScheduler(monotonic=clock.monotonic, sleep=clock.sleep),
  )

  first = runtime.step(_frame(0))
  second = runtime.step(_frame(1))
  third = runtime.step(_frame(2))

  assert first.history_clips_shape == ()
  assert second.history_clips_shape == (1, 1, 6, 4, 8)
  assert third.history_clips_shape == (1, 2, 6, 4, 8)
  assert model.pixel_call_count == 9
  assert model.history_call_count == 6
  assert first.prompt.visual_memory_count == 0
  assert second.prompt.visual_memory_count == 1
  assert third.prompt.visual_memory_count == 2
  assert len(runtime.history_turns) == 2
  assert len(runtime.action_history_token_ids) == 6


class ScriptedRuntimeModel:
  def __init__(self, best_offsets):
    self.best_offsets = list(best_offsets)
    self.call_index = 0
    self.last_history_shape = None
    self.last_frame_indices = None

  def __call__(self, *, input_ids, attention_mask, logits_to_keep, history_clips, frame_indices):
    assert logits_to_keep == 1
    assert attention_mask.shape == input_ids.shape
    self.last_history_shape = list(history_clips.shape)
    self.last_frame_indices = frame_indices.detach().cpu().tolist()
    logits = torch.full((1, 1, FINAL_VOCAB_SIZE), -1000.0, dtype=torch.float32)
    logits[0, 0, gui_token_id(self.best_offsets[self.call_index])] = 10.0
    self.call_index += 1
    return SimpleNamespace(logits=logits)


class TinyTokenizer:
  def encode(self, text, add_special_tokens=False):
    del add_special_tokens
    return [1000 + ord(char) for char in str(text)]


class FakeClock:
  def __init__(self):
    self.value = 0.0

  def monotonic(self):
    return self.value

  def sleep(self, seconds):
    self.value += seconds


class NativeAwareScriptedRuntimeModel:
  def __init__(self, best_offsets):
    self.best_offsets = list(best_offsets)
    self.call_index = 0
    self.pixel_call_count = 0
    self.history_call_count = 0

  def __call__(self, *, input_ids, attention_mask, logits_to_keep, **kwargs):
    assert logits_to_keep == 1
    assert kwargs.get("pixel_values") is not None
    assert kwargs.get("image_grid_thw") is not None
    assert kwargs.get("mm_token_type_ids") is not None
    self.pixel_call_count += 1
    if kwargs.get("history_clips") is not None:
      self.history_call_count += 1
    logits = torch.full((1, 1, FINAL_VOCAB_SIZE), -1000.0)
    logits[0, 0, gui_token_id(self.best_offsets[self.call_index])] = 10.0
    self.call_index += 1
    return SimpleNamespace(logits=logits)


def _frame(value: int) -> np.ndarray:
  return np.full((8, 16, 3), value, dtype=np.uint8)
