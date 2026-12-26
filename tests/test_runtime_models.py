import pytest
import json

from guipilot.inference import build_runtime_model
from guipilot.inference import runtime_models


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


def test_raw_inference_does_not_expand_adapters_with_new_training_defaults(monkeypatch, tmp_path):
  def check_recipe(model, *, recipe, **kwargs):
    assert recipe.attention_rank == recipe.dense_mlp_rank == 32

  monkeypatch.setattr("guipilot.models.qwen_lora.configure_gui_training_modules", check_recipe)
  runtime_models._configure_runtime_training_modules(object(), tmp_path)


def test_runtime_restores_saved_lora_recipe_before_loading_weights(monkeypatch, tmp_path):
  (tmp_path / "guipilot_production_manifest.json").write_text(
    json.dumps(
      {
        "training_state": {
          "lora_recipe": {
            "attention_rank": 7,
            "shared_mlp_rank": 5,
            "expert_rank": 3,
            "dense_mlp_rank": 11,
            "head_rank": 13,
            "version": 1,
          }
        }
      }
    ),
    encoding="utf-8",
  )
  captured = {}

  def fake_configure(model, recipe, base_vocab_size=None, output_head_kind=None):
    captured["model"] = model
    captured["recipe"] = recipe
    captured["base_vocab_size"] = base_vocab_size
    captured["output_head_kind"] = output_head_kind

  monkeypatch.setattr("guipilot.models.qwen_lora.configure_gui_training_modules", fake_configure)
  model = object()
  runtime_models._configure_runtime_training_modules(model, tmp_path)

  assert captured["model"] is model
  assert captured["recipe"].attention_rank == 7
  assert captured["recipe"].expert_rank == 3
  assert captured["recipe"].head_rank == 13
  assert captured["output_head_kind"] == "lora"


def test_runtime_prefers_self_describing_training_config(monkeypatch, tmp_path):
  (tmp_path / "config.json").write_text(
    json.dumps(
      {
        "guipilot_training": {
          "version": 1,
          "lora_recipe": {
            "attention_rank": 9,
            "shared_mlp_rank": 5,
            "expert_rank": 3,
            "dense_mlp_rank": 7,
            "head_rank": 11,
            "version": 1,
          },
          "input_embedding": {"kind": "partitioned", "base_vocab_size": 248320},
        }
      }
    ),
    encoding="utf-8",
  )
  captured = {}

  def fake_configure(model, recipe, base_vocab_size=None, output_head_kind=None):
    captured.update(model=model, recipe=recipe, base_vocab_size=base_vocab_size,
                    output_head_kind=output_head_kind)

  monkeypatch.setattr("guipilot.models.qwen_lora.configure_gui_training_modules", fake_configure)
  model = object()
  runtime_models._configure_runtime_training_modules(model, tmp_path)

  assert captured["recipe"].attention_rank == 9
  assert captured["base_vocab_size"] == 248320
  assert captured["output_head_kind"] == "lora"
