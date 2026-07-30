import json

import pytest

from guipilot.actions import replay_cli as replay


def test_replay_gui_action_tokens_from_offsets_json(capsys):
  result = replay.main(
    [
      "--json",
      "--max-mouse-delta",
      "20",
      "--token-offset",
      "4",
      "--token-offset",
      "4373",
      "--token-offset",
      "8",
      "--token-offset",
      str(2191 + 540),
      "--token-offset",
      str(3215 + 512),
      "--token-offset",
      str(10 + 7),
      "--token-offset",
      "138",
      "--token-offset",
      "5",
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
  token_file.write_text("248324,252693,248325", encoding="utf-8")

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
        "4",
        "--token-offset",
        "4373",
        "--token-offset",
        "5",
      ]
    )
