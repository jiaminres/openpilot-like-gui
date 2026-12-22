from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from guipilot.training import cli, launch_preflight
from tests.test_sample_progress import _artifact
from guipilot.model_training_mode import ACTION_ONLY
from guipilot.sample_contract import current_sample_contract
from guipilot.training.sample_progress import SampleProgress
from guipilot.training.context_resume import HISTORY_PREFIX


def _dense_config(model, *, width=32):
    path = model / "config.json"
    payload = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    payload.update(model_type="qwen3_5", text_config={
        "hidden_size": 64, "num_hidden_layers": 2, "vocab_size": 16,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": width,
        "intermediate_size": 128, "layer_types": ["full_attention", "full_attention"],
        "max_position_embeddings": 65536,
    }, vision_config={"out_hidden_size": 64})
    path.write_text(json.dumps(payload), encoding="utf-8")


def _fixture(tmp_path):
    output = tmp_path / "new-output"
    source_dir = tmp_path / "source-run" / "step-000000004"
    args = ["--model-path", str(source_dir), "--output-dir", str(output),
            "--training-operation", "start", "--training-mode", ACTION_ONLY, "--dry-run"]
    config = cli.config_from_args(cli.build_arg_parser().parse_args(args))
    state = dict(**SampleProgress("a" * 64, 8, 8, 4, 0).to_state(),
        training_run_id="preflight-source", optimizer_step=2,
        optimizer_state_location=cli.RESIDENT_OPTIMIZER_INDEX_FILENAME,
        lora_rank=config.lora_rank, lora_recipe=config.lora_recipe.to_dict(),
        context_budget_kind=HISTORY_PREFIX, max_context_tokens=32768, max_history_prefix_tokens=32768,
        ordered_data_fingerprint="b" * 64, input_plan_fingerprint="c" * 64, plan_resume_receipts=[],
        sample_contract=current_sample_contract(ACTION_ONLY), training_mode=ACTION_ONLY)
    source = _artifact(source_dir.parent, 4, state, completed=1)
    _dense_config(source_dir)
    config = cli.config_from_args(cli.build_arg_parser().parse_args(args))
    return SimpleNamespace(source=source, config=config)


def _forbid_training_and_writes(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("launch preflight must not train, resolve devices, load data, lock or write outputs")
    for name in ("main", "_resolve_device", "_production_training_output_lock", "_training_source_locks",
                 "run_qwen_production_session_train_locked", "load_qwen_tokenizer_for_gui",
                 "build_session_training_cycler", "train_qwen_lora_resident_schedule",
                 "save_production_session_artifact"):
        monkeypatch.setattr(cli, name, forbidden)
    monkeypatch.setattr(Path, "mkdir", forbidden)
    monkeypatch.setattr(Path, "write_text", forbidden)
    monkeypatch.setattr(Path, "write_bytes", forbidden)


def test_importing_preflight_module_does_not_import_tensor_cli_or_model_code():
    code = (
        "import sys; import guipilot.training.launch_preflight; "
        "assert 'torch' not in sys.modules; assert 'guipilot.training.cli' not in sys.modules; "
        "assert not any(n.startswith('guipilot.models') for n in sys.modules)"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}, timeout=30)
    assert result.returncode == 0, result.stderr


def test_normal_launch_checks_use_the_same_cli_parser_without_output_mutation(tmp_path, monkeypatch, capsys):
    model, output = tmp_path / "base-model", tmp_path / "new-output"
    model.mkdir()
    _dense_config(model)
    _forbid_training_and_writes(monkeypatch)
    assert launch_preflight.main([
        "--model-path", str(model), "--output-dir", str(output),
        "--session-dir", str(tmp_path / "recording"), "--device", "cuda",
    ]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == dict(ok=True, start_new_data_phase=False, model_path=str(model), output_dir=str(output),
                           training_mode=ACTION_ONLY, training_operation="start", inherit_optimizer=True,
                           supervision_scope="include_start_tokens")
    assert not output.exists()


def test_mx_rejects_incompatible_text_head_before_start(tmp_path, monkeypatch, capsys):
    model = tmp_path / "bad-head"
    model.mkdir()
    _dense_config(model, width=72)
    _forbid_training_and_writes(monkeypatch)
    assert launch_preflight.main(["--model-path", str(model), "--output-dir", str(tmp_path / "out"),
                                  "--session-dir", str(tmp_path / "recording")]) == 2
    assert "头宽" in capsys.readouterr().err


def test_invalid_argument_keeps_argparse_exit_two_without_starting_training(monkeypatch, capsys):
    _forbid_training_and_writes(monkeypatch)
    with pytest.raises(SystemExit) as error:
        launch_preflight.main(["--not-a-training-option"])
    assert error.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_start_from_trained_source_checks_only_metadata_not_actual_training_data(tmp_path, monkeypatch, capsys):
    env = _fixture(tmp_path)
    source = env.source.manifest_path.read_bytes()
    calls = []
    def config_from_args(args):
        calls.append(args)
        return env.config
    monkeypatch.setattr(cli, "config_from_args", config_from_args)
    _forbid_training_and_writes(monkeypatch)
    assert launch_preflight.main(["--training-operation", "start"]) == 0
    assert calls[0].training_operation == "start"
    assert json.loads(capsys.readouterr().out)["start_new_data_phase"] is True
    assert env.source.manifest_path.read_bytes() == source and not env.config.output_dir.exists()


@pytest.mark.parametrize("problem", ["source_overlap", "occupied", "same_model_output", "continue_missing"])
def test_launch_failure_is_clear_nonzero_and_leaves_source_output_unchanged(tmp_path, monkeypatch, capsys, problem):
    env = _fixture(tmp_path)
    config = env.config
    if problem == "source_overlap":
        config = replace(config, output_dir=env.source.artifact_dir / "new-output")
    elif problem == "occupied":
        config.output_dir.mkdir()
        (config.output_dir / "old.txt").write_text("must survive", encoding="utf-8")
    elif problem == "same_model_output":
        config = replace(config, output_dir=config.model_path, start_new_data_phase=False)
    else:
        config = replace(config, training_operation="continue")
    source = env.source.manifest_path.read_bytes()
    _forbid_training_and_writes(monkeypatch)
    assert launch_preflight.main(["--model-path", str(config.model_path), "--output-dir", str(config.output_dir),
        "--training-operation", config.training_operation]) != 0
    captured = capsys.readouterr()
    assert "训练启动校验失败" in captured.err and not captured.out
    assert env.source.manifest_path.read_bytes() == source
    if problem == "source_overlap":
        assert not config.output_dir.exists()
    if problem == "occupied":
        assert (config.output_dir / "old.txt").read_text() == "must survive"


@pytest.mark.parametrize("new_phase", [False, True])
def test_actual_preflight_subprocess_emits_json_and_does_not_create_output(tmp_path, new_phase):
    model, output = tmp_path / "base-model", tmp_path / "new-output"
    extra = []
    if new_phase:
        env = _fixture(tmp_path)
        model, output = env.source.artifact_dir, env.config.output_dir
        extra = ["--training-operation", "start"]
    else:
        model.mkdir()
        _dense_config(model)
    result = subprocess.run([
        sys.executable, "-m", "guipilot.training.launch_preflight", "--model-path", str(model),
        "--output-dir", str(output), "--session-dir", str(tmp_path / "recording"), "--device", "cuda",
        *extra,
    ], capture_output=True, text=True, encoding="utf-8",
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"}, timeout=60)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["ok"] is True and payload["start_new_data_phase"] is new_phase
    assert not output.exists()
