import json

import scripts.generate_gui_action_smoke as smoke
from guipilot.models.gui_tokens import INTENTION_BEGIN_TOKEN_ID, INTENTION_END_TOKEN_ID, gui_token_id


def test_generate_gui_action_smoke_json(capsys):
  result = smoke.main(["--json", "--max-mouse-delta", "4"])

  payload = json.loads(capsys.readouterr().out)
  assert result == 0
  assert payload["ok"] is True
  assert payload["token_offsets"] == [4406, 4407, 11, 27, 4399, 34, 15, 18, 2737, 3753, 21, 28, 12]
  assert payload["events"] == ["MOVE dx=4 dy=0 duration=50ms"]
  assert payload["prompt_token_count"] == 18
  assert payload["visual_memory_pad_positions"] == [10]
  assert payload["frame_indices"] == [0]
  assert payload["dt_bucket_indices"] == [4]
  assert payload["model_call_count"] == 7
  assert payload["first_input_ids"][:2] == [gui_token_id(0), gui_token_id(2)]
  assert payload["first_input_ids"][2:5] == [101, 102, 103]
  assert payload["first_input_ids"][10] == gui_token_id(29)
  assert payload["first_input_ids"][-4:] == [
    INTENTION_BEGIN_TOKEN_ID,
    INTENTION_END_TOKEN_ID,
    gui_token_id(11),
    gui_token_id(27),
  ]
  assert len(payload["last_input_ids"]) == len(payload["first_input_ids"]) + 6


def test_generate_gui_action_smoke_text(capsys):
  result = smoke.main([])

  output = capsys.readouterr().out
  assert result == 0
  assert "GUI action provider smoke" in output
  assert "prompt_token_count=18" in output
  assert "visual_memory_pad_positions=[10]" in output
  assert "model_call_count=7" in output
  assert "event=MOVE dx=8 dy=0 duration=50ms" in output
  assert "gui_action_provider_smoke=ok" in output
