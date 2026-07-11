from guipilot.models.gui_tokens import (
  ABSOLUTE_POINTER_MODE,
  ABS_X_END,
  ABS_X_START,
  ABS_Y_END,
  ABS_Y_START,
  DT_BUCKETS_MS,
  DT_MS_BY_ID,
  DX_END,
  DX_START,
  DY_END,
  DY_START,
  FINAL_VOCAB_SIZE,
  GUI_ACTION_STEP_BEGIN,
  GUI_ACTION_STEP_END,
  GUI_BASE_TOKEN_ID,
  GUI_FRAME_MEMORY_PAD_ID,
  GUI_TOKEN_COUNT,
  INTENTION_BEGIN_TOKEN,
  INTENTION_BEGIN_TOKEN_ID,
  INTENTION_END_TOKEN,
  INTENTION_END_TOKEN_ID,
  KEY_END,
  KEY_START,
  MODE_BY_ID,
  MOUSE_BUTTON_BY_ID,
  RELATIVE_MOUSE_MODE,
  QWEN_IM_END_TOKEN_ID,
  QWEN_IM_START_TOKEN_ID,
  QWEN_NATIVE_IMAGE_TOKEN_ID,
  QWEN_VISION_END_TOKEN_ID,
  QWEN_VISION_START_TOKEN_ID,
  SEQUENCE_MARKER_NAMES,
  WHEEL_MODE,
  WHEEL_X_END,
  WHEEL_X_START,
  WHEEL_Y_END,
  WHEEL_Y_START,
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


def test_gui_action_token_protocol_ids_and_text_ranges():
  id_to_token = build_token_id_to_token_map()

  # 固定 step/mode ID 必须与人工协议表完全一致。
  assert GUI_ACTION_STEP_BEGIN == 248_324
  assert id_to_token[GUI_ACTION_STEP_BEGIN] == "<|gui_action_step_begin|>"
  assert GUI_ACTION_STEP_END == 248_325
  assert id_to_token[GUI_ACTION_STEP_END] == "<|gui_action_step_end|>"
  assert MODE_BY_ID == {
    ABSOLUTE_POINTER_MODE: "absolute_pointer",
    RELATIVE_MOUSE_MODE: "relative_mouse",
    WHEEL_MODE: "wheel",
  }
  assert id_to_token[ABSOLUTE_POINTER_MODE] == "<|gui_mode_abs_pointer|>"
  assert id_to_token[RELATIVE_MOUSE_MODE] == "<|gui_mode_rel_mouse|>"
  assert id_to_token[WHEEL_MODE] == "<|gui_mode_wheel|>"

  # 键盘和鼠标按钮的起止 ID、文字必须连续对应。
  assert (KEY_START, KEY_END) == (248_330, 248_457)
  assert id_to_token[KEY_START] == "<|gui_key_000|>"
  assert id_to_token[KEY_END] == "<|gui_key_127|>"
  assert tuple(MOUSE_BUTTON_BY_ID.values()) == ("left", "right", "middle", "x1", "x2")
  assert id_to_token[min(MOUSE_BUTTON_BY_ID)] == "<|gui_mb_left|>"
  assert id_to_token[max(MOUSE_BUTTON_BY_ID)] == "<|gui_mb_x2|>"

  # 绝对坐标和相对位移均使用 1024 个闭区间 bucket。
  assert (ABS_X_START, ABS_X_END) == (248_463, 249_486)
  assert id_to_token[ABS_X_START] == "<|gui_abs_x_0000|>"
  assert id_to_token[ABS_X_END] == "<|gui_abs_x_1023|>"
  assert (ABS_Y_START, ABS_Y_END) == (249_487, 250_510)
  assert id_to_token[ABS_Y_START] == "<|gui_abs_y_0000|>"
  assert id_to_token[ABS_Y_END] == "<|gui_abs_y_1023|>"
  assert (DX_START, DX_END) == (250_511, 251_534)
  assert id_to_token[DX_START] == "<|gui_dx_0000|>"
  assert id_to_token[DX_END] == "<|gui_dx_1023|>"
  assert (DY_START, DY_END) == (251_535, 252_558)
  assert id_to_token[DY_START] == "<|gui_dy_0000|>"
  assert id_to_token[DY_END] == "<|gui_dy_1023|>"

  # 滚轮后缀直接表示 -32..32，dt 表则保持毫秒升序。
  assert (WHEEL_X_START, WHEEL_X_END) == (252_559, 252_623)
  assert id_to_token[WHEEL_X_START] == "<|gui_wheel_x_-32|>"
  assert id_to_token[WHEEL_X_END] == "<|gui_wheel_x_+32|>"
  assert (WHEEL_Y_START, WHEEL_Y_END) == (252_624, 252_688)
  assert id_to_token[WHEEL_Y_START] == "<|gui_wheel_y_-32|>"
  assert id_to_token[WHEEL_Y_END] == "<|gui_wheel_y_+32|>"
  assert tuple(DT_MS_BY_ID) == tuple(range(252_689, 252_706))
  assert tuple(DT_MS_BY_ID.values()) == DT_BUCKETS_MS
  assert id_to_token[252_689] == "<|gui_dt_008ms|>"
  assert id_to_token[252_699] == "<|gui_dt_500ms|>"
  assert id_to_token[252_705] == "<|gui_dt_3000ms|>"
  assert INTENTION_BEGIN_TOKEN_ID == 252_706
  assert INTENTION_END_TOKEN_ID == 252_707
