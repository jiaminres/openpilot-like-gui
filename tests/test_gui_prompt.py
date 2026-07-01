import pytest

from guipilot.inference import (
  GuiVisualMemorySlot,
  build_gui_prompt,
  gui_dt_bucket_index_for_ms,
  gui_dt_token_id_for_ms,
)
from guipilot.models.gui_tokens import GUI_BASE_TOKEN_ID, gui_token_id


def test_build_gui_prompt_places_visual_memory_pads_and_side_metadata():
  action_history = [
    gui_token_id(4),
    gui_token_id(4373),
    gui_token_id(5),
  ]
  prompt = build_gui_prompt(
    task_token_ids=[101, 102, 103],
    visual_memory_slots=[
      GuiVisualMemorySlot(frame_index=10),
      GuiVisualMemorySlot(),
    ],
    action_history_token_ids=action_history,
    include_current_image_block=True,
  )

  assert prompt.token_ids[0] == gui_token_id(0)
  assert prompt.token_ids[prompt.task_range[0] : prompt.task_range[1]] == (101, 102, 103)
  assert prompt.visual_memory_count == 2
  assert prompt.visual_memory_pad_positions == (6, 7)
  assert prompt.token_ids[6] == gui_token_id(6)
  assert prompt.token_ids[7] == gui_token_id(6)
  assert prompt.frame_indices == (10, 1)
  assert prompt.token_ids[prompt.action_history_range[0] : prompt.action_history_range[1]] == tuple(action_history)
  assert prompt.token_ids[-1] == gui_token_id(5)


def test_gui_dt_bucket_uses_nearest_supported_step():
  assert gui_dt_bucket_index_for_ms(48) == 4
  assert gui_dt_token_id_for_ms(48) == gui_token_id(4373)
  assert gui_dt_bucket_index_for_ms(490) == 10


def test_build_gui_prompt_rejects_empty_task():
  with pytest.raises(ValueError, match="task_token_ids cannot be empty"):
    build_gui_prompt(task_token_ids=[])


def test_build_gui_prompt_rejects_non_gui_action_history_tokens():
  with pytest.raises(ValueError, match="must be a GUI token id"):
    build_gui_prompt(task_token_ids=[101], action_history_token_ids=[GUI_BASE_TOKEN_ID - 1])


def test_build_gui_prompt_rejects_bad_slot_values():
  with pytest.raises(ValueError, match="frame_index must be non-negative"):
    build_gui_prompt(task_token_ids=[101], visual_memory_slots=[GuiVisualMemorySlot(frame_index=-1)])
