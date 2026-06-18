from types import SimpleNamespace

import numpy as np
import torch

from guipilot.actions import GuiActionTokenController
from guipilot.controls.safety import SafetyLimits
from guipilot.executor import DryRunKeyboardMouseExecutor
from guipilot.inference import GuiAgentRuntime, GuiAgentRuntimeConfig, GuiVisualMemoryBuffer
from guipilot.models.gui_tokens import FINAL_VOCAB_SIZE, INTENTION_BEGIN_TOKEN_ID, INTENTION_END_TOKEN_ID, gui_token_id


def test_visual_memory_buffer_pads_until_full():
  buffer = GuiVisualMemoryBuffer(slots=2)
  buffer.append(_frame(0), frame_index=7)

  clips, slots = buffer.clips_and_slots(dt_ms=50)

  assert clips.shape == (1, 2, 12, 4, 8)
  assert [slot.frame_index for slot in slots] == [7, 7]
  assert [slot.dt_ms for slot in slots] == [50, 50]


def test_gui_agent_runtime_runs_two_online_steps_and_updates_action_history():
  model = ScriptedRuntimeModel([4399, 34, 15, 18, 2217 + 520, 3241 + 512, 21] * 2)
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
  assert first.history_clips_shape == (1, 2, 12, 4, 8)
  assert second.history_clips_shape == (1, 2, 12, 4, 8)
  assert first.action_history_token_count_before == 0
  assert first.action_history_token_count_after == 13
  assert second.action_history_token_count_before == 13
  assert second.action_history_token_count_after == 26
  assert first.action_result.token_ids[:2] == (INTENTION_BEGIN_TOKEN_ID, INTENTION_END_TOKEN_ID)
  assert first.events == ("MOVE dx=4 dy=0 duration=50ms",)
  assert second.events == ("MOVE dx=4 dy=0 duration=50ms",)
  assert model.last_history_shape == [1, 2, 12, 4, 8]
  assert model.last_frame_indices == [[0, 1]]
  assert model.last_dt_buckets == [[4, 4]]


def test_gui_agent_runtime_can_disable_action_history():
  model = ScriptedRuntimeModel([4399, 19, 21])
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


class ScriptedRuntimeModel:
  def __init__(self, best_offsets):
    self.best_offsets = list(best_offsets)
    self.call_index = 0
    self.last_history_shape = None
    self.last_frame_indices = None
    self.last_dt_buckets = None

  def __call__(self, *, input_ids, attention_mask, logits_to_keep, history_clips, frame_indices, dt_buckets):
    assert logits_to_keep == 1
    assert attention_mask.shape == input_ids.shape
    self.last_history_shape = list(history_clips.shape)
    self.last_frame_indices = frame_indices.detach().cpu().tolist()
    self.last_dt_buckets = dt_buckets.detach().cpu().tolist()
    logits = torch.full((1, 1, FINAL_VOCAB_SIZE), -1000.0, dtype=torch.float32)
    logits[0, 0, gui_token_id(self.best_offsets[self.call_index])] = 10.0
    self.call_index += 1
    return SimpleNamespace(logits=logits)


def _frame(value: int) -> np.ndarray:
  return np.full((8, 16, 3), value, dtype=np.uint8)
