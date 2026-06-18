import json

import pytest

import scripts.replay_gui_action_tokens as replay


def test_replay_gui_action_tokens_from_offsets_json(capsys):
  result = replay.main(
    [
      "--json",
      "--max-mouse-delta",
      "20",
      "--token-offset",
      "11",
      "--token-offset",
      "27",
      "--token-offset",
      "4399",
      "--token-offset",
      "34",
      "--token-offset",
      "13",
      "--token-offset",
      str(36 + 7),
      "--token-offset",
      "14",
      "--token-offset",
      "16",
      "--token-offset",
      "164",
      "--token-offset",
      "17",
      "--token-offset",
      str(2217 + 540),
      "--token-offset",
      str(3241 + 512),
      "--token-offset",
      "21",
      "--token-offset",
      "28",
      "--token-offset",
      "12",
    ]
  )

  payload = json.loads(capsys.readouterr().out)
  assert result == 0
  assert payload["ok"] is True
  assert payload["control_count"] == 1
  assert payload["controls"][0]["mouse_dx"] == 20
  assert payload["controls"][0]["keys_down"] == ["gui_key_007"]
  assert payload["events"] == [
    "MOVE dx=20 dy=0 duration=50ms",
    "KEY_DOWN gui_key_007",
    "MOUSE_DOWN left",
  ]


def test_replay_gui_action_tokens_from_file_text(tmp_path, capsys):
  token_file = tmp_path / "tokens.txt"
  token_file.write_text("248331,248347,252719,248341,248348,248332", encoding="utf-8")

  result = replay.main(["--token-file", str(token_file)])

  output = capsys.readouterr().out
  assert result == 0
  assert "control_count=1" in output
  assert "control[0]=" in output
  assert "gui_action_replay=ok" in output


def test_replay_gui_action_tokens_native_executor_requires_arming():
  with pytest.raises(RuntimeError, match="explicit real-input arming"):
    replay.main(
      [
        "--executor",
        "native",
        "--token-offset",
        "11",
        "--token-offset",
        "27",
        "--token-offset",
        "4399",
        "--token-offset",
        "19",
        "--token-offset",
        "21",
        "--token-offset",
        "28",
        "--token-offset",
        "12",
      ]
    )
