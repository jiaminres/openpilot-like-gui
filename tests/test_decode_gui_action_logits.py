import json

from guipilot.actions import decode_cli as decode_script


def test_decode_gui_action_logits_script_offsets_json(tmp_path, capsys):
  logits_path = tmp_path / "logits.json"
  logits_path.write_text(
    json.dumps(
      [
        {"4373": 1.0},
        {"7": 1.0, "999": 100.0},
        {str(143 + 540): 1.0},
        {str(1167 + 512): 1.0},
        {str(10 + 7): 1.0},
        {"138": 1.0},
        {"5": 1.0},
      ]
    ),
    encoding="utf-8",
  )

  result = decode_script.main(
    [
      "--logits-json",
      str(logits_path),
      "--scores-are-offsets",
      "--json",
    ]
  )

  payload = json.loads(capsys.readouterr().out)
  assert result == 0
  assert payload["ok"] is True
  assert payload["token_offsets"] == [4, 4373, 7, 143 + 540, 1167 + 512, 10 + 7, 138, 5]
  assert payload["controls"][0]["abs_x_norm"] == .54
  assert payload["controls"][0]["keys_down"] == ["gui_key_007"]
  assert payload["events"] == [
    "MOVE_ABS x=0.54 y=0.512 duration=50ms",
    "KEY_DOWN gui_key_007",
    "MOUSE_DOWN left",
    "KEY_UP gui_key_007",
    "MOUSE_UP left",
    "RELEASE_ALL",
  ]


def test_decode_gui_action_logits_script_text_output(tmp_path, capsys):
  logits_path = tmp_path / "logits.json"
  logits_path.write_text(json.dumps([{"4373": 1.0}, {"5": 1.0}]), encoding="utf-8")

  result = decode_script.main(["--logits-json", str(logits_path), "--scores-are-offsets"])

  output = capsys.readouterr().out
  assert result == 0
  assert "token_offsets=[4, 4373, 5]" in output
  assert "gui_action_decode=ok" in output
