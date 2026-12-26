import pytest

from guipilot.inference import (
  build_gui_prompt,
  gui_dt_bucket_index_for_ms,
  gui_dt_token_id_for_ms,
)
from guipilot.inference.prompt import GuiConversationHistoryTurn, build_qwen_gui_conversation_prompt
from guipilot.models.gui_tokens import GUI_BASE_TOKEN_ID, gui_token_id
from guipilot.models.gui_tokens import (
  GUI_FRAME_MEMORY_PAD_ID,
  QWEN_IM_START_TOKEN_ID,
  QWEN_NATIVE_IMAGE_TOKEN_ID,
)


def test_build_gui_prompt_places_visual_memory_pads_and_side_metadata():
  action_history = [
    gui_token_id(4),
    gui_token_id(4373),
    gui_token_id(5),
  ]
  prompt = build_gui_prompt(
    task_token_ids=[101, 102, 103],
    visual_memory_frame_indices=[10, None],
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
  with pytest.raises(ValueError, match=r"visual_memory_frame_indices\[0\] must be non-negative"):
    build_gui_prompt(task_token_ids=[101], visual_memory_frame_indices=[-1])


class TinyTokenizer:
  def encode(self, text, add_special_tokens=False):
    del add_special_tokens
    return [1000 + ord(char) for char in text]


def test_qwen_conversation_prompt_interleaves_history_and_native_current_image():
  prompt = build_qwen_gui_conversation_prompt(
    tokenizer=TinyTokenizer(),
    system_prompt="system",
    task_text="task",
    history_turns=(
      GuiConversationHistoryTurn(
        frame_index=7,
        assistant_token_ids=(gui_token_id(4), gui_token_id(4373), gui_token_id(5)),
      ),
    ),
    current_image_token_count=3,
  )

  assert prompt.token_ids[0] == QWEN_IM_START_TOKEN_ID
  assert prompt.token_ids.count(GUI_FRAME_MEMORY_PAD_ID) == 1
  assert prompt.frame_indices == (7,)
  assert prompt.token_ids.count(QWEN_NATIVE_IMAGE_TOKEN_ID) == 3
  assert prompt.visual_memory_pad_positions == (
    prompt.token_ids.index(GUI_FRAME_MEMORY_PAD_ID),
  )


def test_native_task_and_observation_keep_only_qwen_envelopes():
  from guipilot.action_representation import NATIVE_HISTORY_PAD_ID, NATIVE_TEXT_V1
  from guipilot.inference import conversation as c

  t = TinyTokenizer()
  goal = "继续主线"
  target = tuple(t.encode("<intention>进图</intention> Right3"))
  prompt = build_qwen_gui_conversation_prompt(
    tokenizer=t, system_prompt="助手", task_text=goal,
    history_turns=(GuiConversationHistoryTurn(7, target),), current_image_token_count=3,
    action_representation=NATIVE_TEXT_V1,
  )
  user = c.message_ids(t, "user", t.encode(goal))
  history = c.message_ids(t, "user", tuple(t.encode("<tool_response>\n")) + (NATIVE_HISTORY_PAD_ID,)
                          + tuple(t.encode("\n</tool_response>"))) + c.message_ids(t, "assistant", target)
  assert prompt.token_ids == (c.system_message_ids(t, "助手") + user + history
                              + c.current_turn_prefix_ids(t, image_token_count=3, action_representation=NATIVE_TEXT_V1))
  assert prompt.token_ids[slice(*prompt.task_range)] == tuple(t.encode(goal))
  assert prompt.token_ids[slice(*prompt.action_history_range)] == history
  assert prompt.visual_memory_pad_positions == (prompt.token_ids.index(NATIVE_HISTORY_PAD_ID),)
  assert prompt.frame_indices == (7,)
