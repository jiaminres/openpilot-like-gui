import json

import scripts.decode_gui_action_logits as decode_script


def test_decode_gui_action_logits_script_offsets_json(tmp_path, capsys):
  logits_path = tmp_path / "logits.json"
  logits_path.write_text(
    json.dumps(
      [
        {"4399": 1.0},
        {"34": 1.0, "999": 100.0},
        {"13": 1.0},
        {str(36 + 7): 1.0},
        {"14": 1.0},
        {"16": 1.0},
        {"164": 1.0},
        {"17": 1.0},
        {str(2217 + 540): 1.0},
        {str(3241 + 512): 1.0},
        {"21": 1.0},
      ]
    ),
    encoding="utf-8",
  )

  result = decode_script.main(
    [
      "--logits-json",
      str(logits_path),
      "--scores-are-offsets",
      "--max-mouse-delta",
      "20",
      "--json",
    ]
  )

  payload = json.loads(capsys.readouterr().out)
  assert result == 0
  assert payload["ok"] is True
  assert payload["token_offsets"] == [11, 27, 4399, 34, 13, 43, 14, 16, 164, 17, 2757, 3753, 21, 28, 12]
  assert payload["controls"][0]["mouse_dx"] == 20
  assert payload["controls"][0]["keys_down"] == ["gui_key_007"]
  assert payload["events"] == [
    "MOVE dx=20 dy=0 duration=50ms",
    "KEY_DOWN gui_key_007",
    "MOUSE_DOWN left",
  ]


def test_decode_gui_action_logits_script_text_output(tmp_path, capsys):
  logits_path = tmp_path / "logits.json"
  logits_path.write_text(json.dumps([{"4399": 1.0}, {"20": 1.0}, {"21": 1.0}]), encoding="utf-8")

  result = decode_script.main(["--logits-json", str(logits_path), "--scores-are-offsets"])

  output = capsys.readouterr().out
  assert result == 0
  assert "token_offsets=[11, 27, 4399, 20, 21, 28, 12]" in output
  assert "event=RELEASE_ALL" in output
  assert "gui_action_decode=ok" in output
