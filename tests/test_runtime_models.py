import pytest
import torch
from types import SimpleNamespace

import guipilot.inference.runtime_models as runtime_models
from guipilot.inference import build_runtime_model
from guipilot.models.gui_tokens import FINAL_VOCAB_SIZE, GUI_FRAME_MEMORY_PAD_ID
from tests.tiny_vla import build_tiny_gui_vla_model


def test_build_runtime_model_scripted_records_calls():
  handle = build_runtime_model("scripted", steps=1)

  assert handle.name == "scripted"
  assert handle.device == "cpu"
  assert handle.call_count == 0
  assert handle.expected_rgb_width is None


def test_build_runtime_model_qwen_layerwise_uses_resident_layerwise_forward(monkeypatch):
  fake_manager = RecordingResidentManager()

  monkeypatch.setattr(
    runtime_models.GuiVLAModel,
    "from_config_on_meta",
    staticmethod(lambda **kwargs: build_tiny_gui_vla_model()),
  )
  monkeypatch.setattr(
    runtime_models,
    "load_qwen_non_backbone_resident",
    lambda *args, **kwargs: SimpleNamespace(
      names=(),
      store=SimpleNamespace(evict_from_model=lambda *args, **kwargs: None),
      stats=SimpleNamespace(tensor_count=0),
    ),
  )
  monkeypatch.setattr(runtime_models, "build_qwen_safetensors_resident_manager", lambda *args, **kwargs: fake_manager)

  handle = build_runtime_model("qwen-layerwise", steps=1, device="cpu", qwen_window_size=1)
  input_ids = torch.tensor([[GUI_FRAME_MEMORY_PAD_ID, 11, 12]], dtype=torch.long)
  attention_mask = torch.ones_like(input_ids)
  history_clips = torch.randint(0, 255, (1, 1, 12, 32, 64), dtype=torch.uint8)

  with torch.inference_mode():
    outputs = handle.model(
      input_ids=input_ids,
      attention_mask=attention_mask,
      logits_to_keep=1,
      history_clips=history_clips,
      frame_indices=torch.tensor([[0]], dtype=torch.long),
      dt_buckets=torch.tensor([[4]], dtype=torch.long),
    )

  assert handle.name == "qwen-layerwise"
  assert handle.expected_rgb_width == 1344
  assert handle.expected_rgb_height == 768
  assert outputs.logits.shape == (1, 1, FINAL_VOCAB_SIZE)
  assert handle.call_count == 1
  assert handle.last_history_shape == [1, 1, 12, 32, 64]
  assert fake_manager.layer_indices == [0, 1, 2, 3]
  handle.close()
  assert fake_manager.closed is True


def test_build_runtime_model_rejects_unknown_name():
  with pytest.raises(ValueError, match="Unsupported runtime model"):
    build_runtime_model("missing", steps=1)


def test_build_runtime_model_rejects_checkpoint_for_scripted(tmp_path):
  with pytest.raises(ValueError, match="checkpoint_path is not supported by production runtime models"):
    build_runtime_model("scripted", steps=1, checkpoint_path=tmp_path / "checkpoint.pt")


class RecordingResidentManager:
  def __init__(self):
    self.layer_indices = []
    self.closed = False

  def ensure_layer_resident(self, layer_index):
    self.layer_indices.append(layer_index)

  def close(self):
    self.closed = True
