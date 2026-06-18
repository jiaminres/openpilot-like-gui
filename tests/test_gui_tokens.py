from guipilot.models.gui_tokens import (
  FINAL_VOCAB_SIZE,
  GUI_BASE_TOKEN_ID,
  GUI_FRAME_MEMORY_PAD_ID,
  GUI_TOKEN_COUNT,
  INTENTION_BEGIN_TOKEN,
  INTENTION_BEGIN_TOKEN_ID,
  INTENTION_END_TOKEN,
  INTENTION_END_TOKEN_ID,
  build_gui_added_tokens,
  build_token_id_map,
  empty_intention_token_ids,
)


def test_gui_token_table_shape_and_ids():
  tokens = build_gui_added_tokens()
  token_map = build_token_id_map()

  assert len(tokens) == GUI_TOKEN_COUNT
  assert len(set(tokens)) == GUI_TOKEN_COUNT
  assert token_map["<|gui_context_begin|>"] == GUI_BASE_TOKEN_ID
  assert token_map["<|gui_frame_memory_pad|>"] == GUI_FRAME_MEMORY_PAD_ID
  assert token_map[INTENTION_BEGIN_TOKEN] == INTENTION_BEGIN_TOKEN_ID
  assert token_map[INTENTION_END_TOKEN] == INTENTION_END_TOKEN_ID
  assert empty_intention_token_ids() == (INTENTION_BEGIN_TOKEN_ID, INTENTION_END_TOKEN_ID)
  assert token_map["<|gui_reserved_199|>"] == FINAL_VOCAB_SIZE - 1
