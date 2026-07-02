from guipilot.models.gui_tokens import (
  FINAL_VOCAB_SIZE,
  GUI_BASE_TOKEN_ID,
  GUI_FRAME_MEMORY_PAD_ID,
  GUI_TOKEN_COUNT,
  INTENTION_BEGIN_TOKEN,
  INTENTION_BEGIN_TOKEN_ID,
  INTENTION_END_TOKEN,
  INTENTION_END_TOKEN_ID,
  QWEN_IM_END_TOKEN_ID,
  QWEN_IM_START_TOKEN_ID,
  QWEN_NATIVE_IMAGE_TOKEN_ID,
  QWEN_VISION_END_TOKEN_ID,
  QWEN_VISION_START_TOKEN_ID,
  SEQUENCE_MARKER_NAMES,
  build_gui_added_tokens,
  build_gui_token_specs,
  build_token_id_to_token_map,
  build_token_id_map,
  empty_intention_token_ids,
)


def test_gui_token_table_shape_and_ids():
  tokens = build_gui_added_tokens()
  specs = build_gui_token_specs()
  token_map = build_token_id_map()
  id_to_token = build_token_id_to_token_map()

  assert len(tokens) == GUI_TOKEN_COUNT
  assert len(specs) == GUI_TOKEN_COUNT
  assert len(set(tokens)) == GUI_TOKEN_COUNT
  assert token_map["<|gui_task_begin|>"] == GUI_BASE_TOKEN_ID
  assert token_map["<|gui_frame_memory_pad|>"] == GUI_FRAME_MEMORY_PAD_ID
  assert "<|gui_context_begin|>" not in token_map
  assert "<|gui_frame_hidden|>" not in token_map
  assert "<|gui_action_history_begin|>" not in token_map
  assert "<|gui_action_history_end|>" not in token_map
  assert "<|gui_action_begin|>" not in token_map
  assert "<|gui_exec_commit|>" not in token_map
  assert "<|gui_keys_begin|>" not in token_map
  assert "<|gui_mode_idle|>" not in token_map
  assert token_map[INTENTION_BEGIN_TOKEN] == INTENTION_BEGIN_TOKEN_ID
  assert token_map[INTENTION_END_TOKEN] == INTENTION_END_TOKEN_ID
  assert id_to_token[INTENTION_BEGIN_TOKEN_ID] == INTENTION_BEGIN_TOKEN
  assert id_to_token[INTENTION_END_TOKEN_ID] == INTENTION_END_TOKEN
  assert specs[INTENTION_BEGIN_TOKEN_ID - GUI_BASE_TOKEN_ID].range_name == "intention"
  assert specs[INTENTION_END_TOKEN_ID - GUI_BASE_TOKEN_ID].range_name == "intention"
  assert empty_intention_token_ids() == (INTENTION_BEGIN_TOKEN_ID, INTENTION_END_TOKEN_ID)
  assert token_map["<|gui_reserved_000|>"] == INTENTION_END_TOKEN_ID + 1
  assert token_map["<|gui_reserved_199|>"] == FINAL_VOCAB_SIZE - 1
  assert specs[-1].token == "<|gui_reserved_199|>"
  assert specs[-1].range_name == "reserved"
  assert SEQUENCE_MARKER_NAMES[QWEN_IM_START_TOKEN_ID] == "<|im_start|>"
  assert SEQUENCE_MARKER_NAMES[QWEN_IM_END_TOKEN_ID] == "<|im_end|>"
  assert SEQUENCE_MARKER_NAMES[QWEN_VISION_START_TOKEN_ID] == "<|vision_start|>"
  assert SEQUENCE_MARKER_NAMES[QWEN_VISION_END_TOKEN_ID] == "<|vision_end|>"
  assert SEQUENCE_MARKER_NAMES[QWEN_NATIVE_IMAGE_TOKEN_ID] == "<|image_pad|>"
