import pytest

from guipilot.inference import build_runtime_model


def test_build_runtime_model_scripted_records_calls():
  handle = build_runtime_model("scripted", steps=1)

  assert handle.name == "scripted"
  assert handle.device == "cpu"
  assert handle.model.call_count == 0
  assert handle.expected_rgb_width is None


def test_build_runtime_model_rejects_unknown_name():
  with pytest.raises(ValueError, match="Unsupported runtime model"):
    build_runtime_model("missing", steps=1)


def test_build_runtime_model_rejects_checkpoint_for_scripted(tmp_path):
  with pytest.raises(ValueError, match="checkpoint_path is not supported by production runtime models"):
    build_runtime_model("scripted", steps=1, checkpoint_path=tmp_path / "checkpoint.pt")
