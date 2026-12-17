"""A small C6 history seed augments a base, never a main-training resume."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from guipilot.models.openpilot_like_vision import (
    OpenpilotLikeVisionConfig, OpenpilotLikeVisionEncoder, VisualMemoryBridge, VisualMemoryBridgeConfig,
)
from guipilot.models.qwen_gui_vla import GuiVLAModelConfig
from guipilot.training import history_initialization as seed
from guipilot.training.non_backbone import load_resident_parameters_from_manifest
from guipilot.training.safetensors_manifest import build_safetensors_manifest


@pytest.fixture
def example(tmp_path, monkeypatch):
    monkeypatch.setattr(seed, "BASE_PARENT", tmp_path)
    source, output = tmp_path / seed.SOURCE_NAME, tmp_path / seed.OUTPUT_NAME
    source.mkdir()
    native = source / "model-00001-of-00001.safetensors"
    values = {"model.language_model.norm.weight": torch.arange(8, dtype=torch.float32)}
    save_file(values, str(native))
    config = {"model_type": "qwen3_5", "text_config": {"hidden_size": 8,
        "num_hidden_layers": 0, "vocab_size": 248320, "num_attention_heads": 1,
        "num_key_value_heads": 1, "intermediate_size": 16, "layer_types": []},
        "vision_config": {"out_hidden_size": 8}}
    (source / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (source / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 0},
        "weight_map": {name: native.name for name in values}}), encoding="utf-8")
    (source / "tokenizer.json").write_text('{"test": true}', encoding="utf-8")
    vision = OpenpilotLikeVisionConfig(input_channels=6, image_height=32, image_width=32,
        stem_channels=4, stage0_blocks=0, stage1_channels=4, stage1_blocks=0,
        stage2_channels=4, stage2_blocks=0, stage2_heads=1, stage3_channels=4,
        stage3_blocks=0, stage3_heads=1, output_hidden_dim=8, encoder_mlp_dim=8)
    bridge_config = VisualMemoryBridgeConfig(memory_hidden_dim=8, qwen_hidden_dim=8, bridge_hidden_dim=8)
    encoder, bridge = OpenpilotLikeVisionEncoder(vision), VisualMemoryBridge(bridge_config)
    with torch.no_grad():
        for index, tensor in enumerate((*encoder.parameters(), *bridge.parameters())):
            tensor.fill_(index / 100)
    return SimpleNamespace(source=source, output=output, native=native, config=config,
        vision=vision, bridge_config=bridge_config, encoder=encoder, bridge=bridge,
        gui={"vision": asdict(vision), "bridge": asdict(bridge_config)})


def publish(example, **overrides):
    options = dict(encoder_state=example.encoder.state_dict(), bridge_state=example.bridge.state_dict(),
        gui_config=example.gui, receipt={"status": "complete", "teacher": "native_postmerger_global_mean",
            "selection": "all_valid_session2_decision_source_frames", "epochs": 1})
    return seed.export_history_initialization_base(example.source, example.output, **{**options, **overrides})


def test_publish_hardlinks_native_and_adds_only_history_without_resume_state(example):
    source_config = (example.source / "config.json").read_bytes()
    source_index = (example.source / "model.safetensors.index.json").read_bytes()
    output = publish(example)
    assert os.path.samefile(example.native, output / example.native.name)
    assert (output / "tokenizer.json").read_bytes() == (example.source / "tokenizer.json").read_bytes()
    assert not os.path.samefile(output / "tokenizer.json", example.source / "tokenizer.json")
    assert (example.source / "config.json").read_bytes() == source_config
    assert (example.source / "model.safetensors.index.json").read_bytes() == source_index
    payload = json.loads((output / "config.json").read_text(encoding="utf-8"))
    assert "guipilot_training" not in payload
    assert not (output / "optimizer.safetensors.index.json").exists()
    assert not (output / "guipilot_production_manifest.json").exists()
    receipt = seed.verify_history_initialization_files(output)
    assert receipt["gui_config"] == example.gui
    with safe_open(str(output / seed.SEED_FILE), framework="pt", device="cpu") as tensors:
        assert torch.equal(tensors.get_tensor("memory_encoder.stem.weight"), example.encoder.stem.weight)
    config = GuiVLAModelConfig.from_backbone_payload(output, 8, payload)
    assert config.vision.input_channels == 6 and config.vision.image_height == 32
    assert config.output_head_kind == "native_frozen"
    assert config.input_embedding_initialization_kind == "native_frozen"
    assert config.final_vocab_size == example.config["text_config"]["vocab_size"]
    assert GuiVLAModelConfig.from_model_path(output) == config
    legacy = GuiVLAModelConfig.from_model_path(output, action_representation="gui_tokens_v1")
    assert legacy.output_head_kind == "partitioned"
    assert legacy.input_embedding_initialization_kind == "semantic_mean_norm_noise_v1"
    assert not list(output.parent.glob(".*.staging-*"))


def test_existing_manifest_loader_restores_every_history_value_without_local_reinitialization(example):
    output = publish(example)
    manifest = build_safetensors_manifest(output)
    with torch.device("meta"):
        model = nn.Module()
        model.memory_encoder = OpenpilotLikeVisionEncoder(example.vision)
        model.memory_bridge = VisualMemoryBridge(example.bridge_config)
    loaded = load_resident_parameters_from_manifest(model, manifest=manifest, device="cpu", dtype=torch.float32)
    assert loaded.locally_initialized_parameter_names == ()
    assert set(loaded.source_parameter_names) == set(model.state_dict())
    for name, value in model.state_dict().items():
        reference = (example.encoder.state_dict() if name.startswith("memory_encoder.") else example.bridge.state_dict())
        assert torch.equal(value, reference[name.split(".", 1)[1]])


@pytest.mark.parametrize("kind", ["missing", "shape", "nonfinite", "stopped", "pair12"])
def test_bad_or_incomplete_state_never_publishes_or_leaves_staging(example, kind):
    state = dict(example.encoder.state_dict())
    override = {}
    if kind == "missing":
        state.pop("stem.weight")
    elif kind == "shape":
        state["stem.weight"] = torch.zeros(1)
    elif kind == "nonfinite":
        state["stem.weight"] = torch.full_like(state["stem.weight"], float("nan"))
    elif kind == "stopped":
        override["receipt"] = {"status": "stopped"}
    else:
        override["gui_config"] = {**example.gui, "vision": {**example.gui["vision"], "input_channels": 12}}
    with pytest.raises(ValueError):
        publish(example, encoder_state=state, **override)
    assert not example.output.exists()
    assert not list(example.output.parent.glob(".*.staging-*"))


def test_output_not_overwritten_and_export_failure_removes_only_own_staging(example, monkeypatch):
    import safetensors.torch
    monkeypatch.setattr(safetensors.torch, "save_file", lambda *_a, **_k: (_ for _ in ()).throw(OSError("toy failure")))
    with pytest.raises(OSError, match="toy failure"):
        publish(example)
    assert example.source.is_dir() and example.native.exists()
    assert not list(example.output.parent.glob(".*.staging-*"))
    example.output.mkdir()
    (example.output / "keep.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(ValueError):
        publish(example)
    assert (example.output / "keep.txt").read_text(encoding="utf-8") == "mine"


def test_wrong_literal_path_or_source_resume_rejected(example):
    with pytest.raises(ValueError, match="literal"):
        seed.export_history_initialization_base(example.source, example.output.parent / "other", encoder_state={},
            bridge_state={}, gui_config={}, receipt={})
    payload = {**example.config, "guipilot_training": {"version": 1}}
    (example.source / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="original"):
        publish(example)


def test_symlink_source_rejected_without_following_it(example):
    real = example.source.with_name("real-base")
    example.source.rename(real)
    try:
        example.source.symlink_to(real, target_is_directory=True)
    except OSError:
        real.rename(example.source)
        pytest.skip("This Windows account cannot create symlinks")
    with pytest.raises(ValueError, match="Reparse"):
        publish(example)
    assert not example.output.exists()


def test_hardlink_failure_has_no_large_copy_fallback(example, monkeypatch):
    monkeypatch.setattr(seed.os, "link", lambda *_a, **_k: (_ for _ in ()).throw(OSError("link unavailable")))
    with pytest.raises(OSError, match="link unavailable"):
        publish(example)
    assert example.native.exists() and not example.output.exists()
    assert not list(example.output.parent.glob(".*.staging-*"))


def test_mutated_seed_index_or_descriptor_rejected(example):
    output = publish(example)
    config_path = output / "config.json"
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    bad = json.loads(json.dumps(payload))
    bad[seed.CONFIG_KEY]["gui_config"]["vision"]["input_channels"] = 12
    with pytest.raises(ValueError, match="checksum"):
        GuiVLAModelConfig.from_backbone_payload(output, 8, bad)
    index_path = output / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["weight_map"].pop("memory_encoder.stem.weight")
    index_path.write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete"):
        seed.verify_history_initialization_files(output)


def test_full_main_metadata_uses_own_config_and_never_requests_seed_reapplication(example):
    output = publish(example)
    payload = json.loads((output / "config.json").read_text(encoding="utf-8"))
    payload["guipilot_training"] = {"version": 1, "gui_config": example.gui}
    # Old nonempty training metadata keeps its existing LoRA/normal defaults.
    restored = GuiVLAModelConfig.from_backbone_payload(output, 8, payload)
    assert restored.output_head_kind == "lora" and restored.input_embedding_initialization_kind == "qwen_normal"
    payload["guipilot_training"]["gui_config"] = {**example.gui, "vision": {**example.gui["vision"], "image_width": 64}}
    with pytest.raises(ValueError, match="contradicts"):
        GuiVLAModelConfig.from_backbone_payload(output, 8, payload)


def test_explicit_old_pair12_cannot_silently_become_single_frame():
    with pytest.raises(ValueError, match="C12"):
        GuiVLAModelConfig.from_backbone_payload("unused", 8,
            {"guipilot_training": {"gui_config": {"vision": {"input_channels": 12}}}})


def test_schema_import_is_pure_without_torch():
    code = ('import sys; from guipilot.training.history_initialization import history_initialization_gui_config; '
            'assert history_initialization_gui_config({}) is None; assert "torch" not in sys.modules')
    result = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
