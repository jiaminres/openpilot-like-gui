from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

import guipilot.training.metrics_recovery as recovery
from guipilot.training.metrics import TrainingMetricsJsonlWriter, TrainingMetricsRecord, load_training_metrics_jsonl
from guipilot.training.production_checkpoint import FULL_STEP_CHECKPOINT, ProductionCheckpointMetadata


def _record(step_number, **changes):
    value = TrainingMetricsRecord(run="qwen_lora_resident_schedule", step=step_number, loss=1.5, metrics={}).to_json_dict()
    value["time_unix"] = 1.0
    value.update(changes)
    return json.dumps(value, ensure_ascii=False).encode("utf-8") + b"\n"


def _resume(output, step=4):
    directory = output / f"step-{step:09d}"
    return ProductionCheckpointMetadata(
        artifact_dir=directory, manifest_path=directory / "guipilot_production_manifest.json",
        artifact_type=FULL_STEP_CHECKPOINT, completed_epochs=0, global_step=step, target_epochs=1,
        weight_files=(directory / "model.safetensors",), full_weight_coverage=True, verified=True,
        created_unix=1.0, tokenizer={}, training_state={
            "global_step": step, "current_epoch_step": step, "epoch_steps_at_save": 100,
        },
    )


def _setup(tmp_path, data, step=4):
    output = tmp_path / "output"
    output.mkdir()
    path = output / recovery.CANONICAL_METRICS_FILENAME
    path.write_bytes(data)
    artifact = _resume(output, step)
    return output, path, artifact


def _recover(output, path, artifact):
    return recovery.recover_canonical_training_metrics(output_dir=output, metrics_path=path, resume=artifact)


def test_rollback_archives_exact_tail_then_appends_without_duplicate_steps(tmp_path):
    prefix = b"".join(_record(step) for step in (1, 2, 4))  # missing 3 is not fabricated
    tail = b"".join(_record(step) for step in (5, 6, 7))
    output, path, artifact = _setup(tmp_path, prefix + tail)
    result = _recover(output, path, artifact)
    assert path.read_bytes() == prefix
    assert result.diagnostic_path.read_bytes() == tail
    assert path.read_bytes() + result.diagnostic_path.read_bytes() == prefix + tail
    assert result.retained_records == 3 and result.trimmed_records == 3
    assert result.last_retained_step == result.checkpoint_step == 4
    assert not result.partial_tail and not result.newline_added
    assert result.diagnostic_bytes == len(tail)
    with TrainingMetricsJsonlWriter(path) as writer:
        writer.write(TrainingMetricsRecord(run="qwen_lora_resident_schedule", step=5, loss=1.0, metrics={}))
    assert [record["step"] for record in load_training_metrics_jsonl(path)] == [1, 2, 4, 5]
    assert _recover(output, path, artifact).diagnostic_path != result.diagnostic_path


@pytest.mark.parametrize("tail", [
    b'{"step":', b'{"run":"incomplete', b'{"run":"\xe4\xb8', b'{"x":"\\u12',
    b'{"step":137,"metrics":{"flag":fal', b'{"step":137,"metrics":{"flag":tru',
    b'{"step":137,"metrics":{"flag":nu', b'{"step":137,"loss":1e',
    b'{"step":137,"loss":1e-', b'{"step":137,"loss":1.2E+',
    b'{"step":137,"loss":-', b'{"step":137,"loss":1.',
])
def test_torn_final_line_is_preserved_verbatim(tmp_path, tail):
    prefix = _record(1) + _record(2)
    output, path, artifact = _setup(tmp_path, prefix + tail)
    result = _recover(output, path, artifact)
    assert result.partial_tail and result.trimmed_records == 0
    assert path.read_bytes() == prefix and result.diagnostic_path.read_bytes() == tail
    assert result.last_retained_step == 2  # K=4 absent: no synthetic record


def test_tail_valid_records_and_torn_line_are_both_preserved(tmp_path):
    prefix, tail = _record(4), _record(5) + b'{"step":6'
    output, path, artifact = _setup(tmp_path, prefix + tail)
    result = _recover(output, path, artifact)
    assert result.trimmed_records == 1 and result.partial_tail
    assert path.read_bytes() + result.diagnostic_path.read_bytes() == prefix + tail


@pytest.mark.parametrize("last_step", [2, 4])
def test_valid_final_line_without_newline_is_retained_and_backed_up(tmp_path, last_step):
    final = _record(last_step).rstrip(b"\n")
    output, path, artifact = _setup(tmp_path, _record(1) + final)
    result = _recover(output, path, artifact)
    assert result.newline_added and result.trimmed_records == 0
    assert path.read_bytes() == _record(1) + final + b"\n"
    assert result.diagnostic_path.read_bytes() == final
    assert _recover(output, path, artifact) is None  # idempotent after repair
    with TrainingMetricsJsonlWriter(path) as writer:
        writer.write(TrainingMetricsRecord(run="qwen_lora_resident_schedule", step=5, loss=1.0, metrics={}))
    assert [record["step"] for record in load_training_metrics_jsonl(path)] == [1, last_step, 5]


@pytest.mark.parametrize("data", [
    _record(2) + _record(2), _record(3) + _record(2), _record(5) + _record(4),
    _record(1) + b'{broken}\n' + _record(5),
    _record(1) + b'{"step":\n' + _record(5),
    _record(1) + _record(5) + b'{broken}\n' + _record(6),
    _record(1) + b'{broken}', _record(1) + b'garbage',
    _record(1) + b'{"run":"\xff',
    _record(1) + b'{"flag":fale', _record(1) + b'{"flag":fal}',
    _record(1) + b'{"flag":fal ', _record(1) + b'{"loss":1e}',
    _record(1) + b'{"loss":1.e', _record(1) + b'{"loss":1e ',
    _record(1) + b'{"loss":01e', _record(1) + b'{"loss":1e--',
    _record(1) + '{"loss":1\u0661e'.encode("utf-8"),
    _record(1) + b'{broken "\xe4\xb8',
    _record(1) + _record(2, schema="other"),
    _record(1) + _record(2, step=2.5),
    _record(1) + _record(2, step=True),
    _record(1) + _record(2, loss=float("nan")),
    _record(1) + _record(2, metrics=[]),
])
def test_corrupt_middle_or_semantic_record_or_committed_order_refused_before_any_write(tmp_path, data):
    output, path, artifact = _setup(tmp_path, data)
    with pytest.raises((ValueError, TypeError)):
        _recover(output, path, artifact)
    assert path.read_bytes() == data
    assert list(output.iterdir()) == [path]


@pytest.mark.parametrize("data", [b"", _record(1), _record(1) + b"\n" + _record(4)])
def test_valid_stream_at_or_before_checkpoint_is_not_rewritten(tmp_path, data):
    output, path, artifact = _setup(tmp_path, data)
    before = path.stat().st_mtime_ns
    assert _recover(output, path, artifact) is None
    assert path.read_bytes() == data and path.stat().st_mtime_ns == before
    assert list(output.iterdir()) == [path]


def test_absent_metrics_is_not_created(tmp_path):
    path = tmp_path / recovery.CANONICAL_METRICS_FILENAME
    assert _recover(tmp_path, path, _resume(tmp_path)) is None
    assert not path.exists()


@pytest.mark.parametrize("kind", ["none", "unverified", "partial_weights", "other_output", "external_metrics"])
def test_ineligible_sources_or_external_metrics_untouched(tmp_path, kind):
    data = _record(4) + _record(5)
    output, path, artifact = _setup(tmp_path, data)
    if kind == "none":
        artifact = None
    elif kind == "unverified":
        artifact = replace(artifact, verified=False)
    elif kind == "partial_weights":
        artifact = replace(artifact, full_weight_coverage=False)
    elif kind == "other_output":
        artifact = _resume(tmp_path / "elsewhere")
    else:
        path = tmp_path / "custom.jsonl"
        path.write_bytes(data)
    assert _recover(output, path, artifact) is None
    assert path.read_bytes() == data
    assert not tuple(output.glob("*.tail.jsonl"))


def test_default_filename_symlink_cannot_rewrite_external_metrics(tmp_path):
    outside = tmp_path / "outside.jsonl"
    data = _record(4) + _record(5)
    outside.write_bytes(data)
    output = tmp_path / "output"
    output.mkdir()
    path = output / recovery.CANONICAL_METRICS_FILENAME
    try:
        path.symlink_to(outside)
    except OSError:
        pytest.skip("Creating symlinks requires Windows developer mode or administrator")
    assert _recover(output, path, _resume(output)) is None
    assert outside.read_bytes() == data and path.is_symlink()


def test_file_resolution_guard_refuses_external_default_target_even_without_symlink_permission(tmp_path, monkeypatch):
    data = _record(4) + _record(5)
    output, path, artifact = _setup(tmp_path, data)
    real_resolve = type(path).resolve
    def resolved(target, *args, **kwargs):
        if target == path:
            return tmp_path / "external.jsonl"
        return real_resolve(target, *args, **kwargs)
    monkeypatch.setattr(type(path), "resolve", resolved)
    assert _recover(output, path, artifact) is None
    assert path.read_bytes() == data and not list(output.glob("*.tail.jsonl"))


@pytest.mark.parametrize("failure", ["backup_write", "backup_fsync", "replacement_fsync", "replace"])
def test_io_failures_preserve_original_canonical_and_any_diagnostic(tmp_path, monkeypatch, failure):
    data = _record(4) + _record(5)
    output, path, artifact = _setup(tmp_path, data)
    called_replace = []
    real_fsync = recovery.os.fsync
    real_replace = recovery.os.replace
    calls = 0

    def fsync(fd):
        nonlocal calls
        calls += 1
        if (failure == "backup_fsync" and calls == 1) or (failure == "replacement_fsync" and calls == 2):
            raise OSError("simulated fsync failure")
        return real_fsync(fd)

    def replace_file(source, destination):
        called_replace.append(True)
        if failure == "replace":
            raise OSError("simulated replace failure")
        return real_replace(source, destination)

    monkeypatch.setattr(recovery.os, "fsync", fsync)
    monkeypatch.setattr(recovery.os, "replace", replace_file)
    if failure == "backup_write":
        def copy_failure(source, target, **kwargs):
            target.write(b"partial diagnostic")
            raise OSError("simulated backup failure")
        monkeypatch.setattr(recovery.shutil, "copyfileobj", copy_failure)
    with pytest.raises(OSError, match="simulated") as error:
        _recover(output, path, artifact)
    assert path.read_bytes() == data
    assert called_replace == ([True] if failure == "replace" else [])
    diagnostics = list(output.glob("*.tail.jsonl"))
    assert len(diagnostics) == 1
    if failure not in ("backup_write", "backup_fsync"):
        assert diagnostics[0].read_bytes() == _record(5)
    assert "diagnostic" in " ".join(error.value.__notes__)
    assert not list(output.glob(".metrics-recovery-*.tmp"))


def test_checkpoint_progress_inconsistency_is_refused(tmp_path):
    data = _record(4) + _record(5)
    output, path, artifact = _setup(tmp_path, data)
    artifact = replace(artifact, training_state={**artifact.training_state, "global_step": 3})
    with pytest.raises(ValueError, match="inconsistent"):
        _recover(output, path, artifact)
    assert path.read_bytes() == data


def test_cleanup_failure_preserves_original_replace_error(tmp_path, monkeypatch):
    data = _record(4) + _record(5)
    output, path, artifact = _setup(tmp_path, data)
    path_class = type(path)
    real_unlink = path_class.unlink
    def bad_replace(*args):
        raise OSError("primary replace failure")
    def bad_cleanup(target, *args, **kwargs):
        if target.suffix == ".tmp":
            raise PermissionError("secondary cleanup failure")
        return real_unlink(target, *args, **kwargs)
    monkeypatch.setattr(recovery.os, "replace", bad_replace)
    monkeypatch.setattr(path_class, "unlink", bad_cleanup)
    with pytest.raises(OSError, match="primary replace failure") as error:
        _recover(output, path, artifact)
    assert "secondary cleanup failure" in " ".join(error.value.__notes__)
    assert path.read_bytes() == data


def test_source_changed_after_backup_prevents_replacement(tmp_path, monkeypatch):
    data = _record(4) + _record(5)
    output, path, artifact = _setup(tmp_path, data)
    original_copy = recovery.shutil.copyfileobj
    def racing_copy(source, target, **kwargs):
        original_copy(source, target, **kwargs)
        with path.open("ab") as handle:
            handle.write(_record(6))
    monkeypatch.setattr(recovery.shutil, "copyfileobj", racing_copy)
    with pytest.raises(RuntimeError, match="changed"):
        _recover(output, path, artifact)
    assert path.read_bytes() == data + _record(6)


@pytest.mark.parametrize("identity_failure", [
    None, "dataset", "output_run", "explicit_canonical", "gui_canonical",
    "custom_metrics", "custom_outside", "no_steps",
])
def test_cli_hook_runs_only_after_identity_checks_before_writer_inside_locks(
    tmp_path, monkeypatch, identity_failure,
):
    import contextlib
    import guipilot.training.cli as cli
    from guipilot.sample_contract import current_sample_contract
    from guipilot.training.context_resume import HISTORY_PREFIX
    from guipilot.training.sample_progress import SampleProgress
    from tests.test_sample_progress import _artifact

    # This integration exercises GUI argv -> CLI validation -> metrics recovery,
    # not logging setup. Do not leave CLI handlers/propagate state installed for
    # unrelated caplog tests later in this same pytest process.
    monkeypatch.setattr(cli, "_configure_training_logging", lambda **kwargs: None)

    data = _record(4) + _record(5)
    output, path, artifact = _setup(tmp_path, data)
    args = ["--session-dir", str(tmp_path / "session"), "--output-dir", str(output),
            "--model-path", str(artifact.artifact_dir), "--device", "cpu", "--max-steps", "1"]
    custom_path = None
    if identity_failure == "explicit_canonical":
        args += ["--metrics-jsonl", str(path)]
    if identity_failure == "gui_canonical":
        from guipilot.recorder.training_ui import build_production_training_command
        command, gui_metrics = build_production_training_command(
            session_dirs=(tmp_path / "session",), model_path=str(artifact.artifact_dir),
            output_dir=output, target_epochs="1", max_context_tokens="8192", max_resident_layers="2",
            pinned_frozen_parameter_gb="8", micro_batch_size="2",
            full_save_interval_steps="0", learning_rate="0.0001", max_steps="1",
        )
        assert gui_metrics == path and "--metrics-jsonl" in command
        args = command[3:] + ["--device", "cpu"]
    if identity_failure in ("custom_metrics", "custom_outside"):
        custom_path = (output if identity_failure == "custom_metrics" else tmp_path) / "custom.jsonl"
        custom_path.write_bytes(data)
        args += ["--metrics-jsonl", str(custom_path)]
    # Use a complete current-contract source, including real tiny model/Adam
    # index files. A retired/partial metadata stub must not bypass the new gate
    # merely to exercise the later recovery callback.
    # Derive numeric defaults without pretending that this nonempty metrics
    # output is a valid fresh Start. The actual Continue is parsed only after
    # the complete durable checkpoint has been written below.
    bootstrap_args = list(args)
    bootstrap_args[bootstrap_args.index("--output-dir")+1] = str(tmp_path/"empty-config-only")
    config = cli.config_from_args(cli.build_arg_parser().parse_args(bootstrap_args))
    step = 100 if identity_failure == "no_steps" else 4
    progress = SampleProgress("b"*64, step, 100, step, 0 if step == 100 else step)
    state = {
        **progress.to_state(), "training_run_id": "metrics-hook-current-contract",
        "sample_contract": current_sample_contract(), "gradient_window_complete": True,
        "context_budget_kind": HISTORY_PREFIX, "max_context_tokens": config.max_history_prefix_tokens,
        "max_history_prefix_tokens": config.max_history_prefix_tokens,
        "dataset_fingerprint": "d"*64, "ordered_data_fingerprint": "a"*64,
        "input_plan_fingerprint": "c"*64, "plan_resume_receipts": [],
        "epoch_steps_at_save": 100, "micro_batch_size": 1, "gradient_accumulation_steps": 2,
        "lora_rank": config.lora_rank, "lora_recipe": config.lora_recipe.to_dict(),
        "optimizer_step": step//2, "optimizer_state_location": cli.RESIDENT_OPTIMIZER_INDEX_FILENAME,
    }
    artifact = _artifact(output, step, state, completed=progress.completed_epochs)
    args[args.index("--model-path")+1] = str(artifact.artifact_dir)
    # This hook restores a durable boundary in the OUTPUT trajectory, not a
    # fresh Start from the input model. Exercise the real latest-output gate.
    args += ["--training-operation", "continue"]
    if identity_failure == "gui_canonical":
        assert cli.config_from_args(cli.build_arg_parser().parse_args(args)).metrics_jsonl == path

    class CurrentCycler:
        context_budget_kind = HISTORY_PREFIX
        max_history_prefix_tokens = config.max_history_prefix_tokens
        has_ordered_data_provenance = True
        sample_identity_kind = "stable_decision_v1"
        training_mode = config.training_mode
        sample_contract = current_sample_contract()
        train_start_tokens = config.train_start_tokens
        dataset_fingerprint = "d"*64
        sample_fingerprint = "b"*64
        ordered_data_fingerprint = "a"*64
        input_plan_fingerprint = "c"*64
        epoch_sample_count = 100
        epoch_step_count = (100+config.sequence.micro_batch_size-1)//config.sequence.micro_batch_size
        samples = range(100)
        sample_cursor = 0

        def seek_sample_cursor(self, cursor):
            self.sample_cursor = cursor

        def remaining_batch_count(self, target):
            remaining = max(0, target*self.epoch_sample_count-self.sample_cursor)
            return (remaining+config.sequence.micro_batch_size-1)//config.sequence.micro_batch_size

    events = []
    contract_checks = []
    real_contract_check = cli.validate_current_training_sample_contract
    real_dataset_check = cli.validate_production_resume_training_state

    def check_contract(metadata):
        real_contract_check(metadata)
        contract_checks.append(metadata.global_step)

    monkeypatch.setattr(cli, "validate_current_training_sample_contract", check_contract)
    @contextlib.contextmanager
    def lock(*args):
        events.append("lock")
        yield
        events.append("unlock")

    monkeypatch.setattr(cli, "_production_training_output_lock", lock)
    monkeypatch.setattr(cli, "_training_source_locks", lock)
    monkeypatch.setattr(cli, "resolve_production_resume_artifact", lambda _: artifact)
    monkeypatch.setattr(cli, "load_qwen_tokenizer_for_gui", lambda _: object())
    monkeypatch.setattr(cli, "build_session_training_cycler", lambda *a, **kw: CurrentCycler())
    def check_output(*a, **kw):
        events.append("run_validated")
        if identity_failure == "output_run":
            raise RuntimeError("output identity rejected")
    def check_dataset(*a, **kw):
        events.append("dataset_validated")
        if identity_failure == "dataset":
            raise RuntimeError("dataset identity rejected")
        real_dataset_check(*a, **kw)
    monkeypatch.setattr(cli, "validate_training_output_run", check_output)
    monkeypatch.setattr(cli, "validate_production_resume_training_state", check_dataset)
    def recover(**kwargs):
        assert events == ["lock", "lock", "run_validated", "dataset_validated"]
        events.append("recover")
        return recovery.recover_canonical_training_metrics(**kwargs)
    monkeypatch.setattr(cli, "recover_canonical_training_metrics", recover)
    def train(**kwargs):
        events.append("writer")
        expected = [4, 5] if custom_path is not None else [4]
        assert [r["step"] for r in load_training_metrics_jsonl(path)] == expected
        if custom_path is not None:
            assert custom_path.read_bytes() == data
        return SimpleNamespace(metrics_path=path, losses=(1.0,))
    monkeypatch.setattr(cli, "train_qwen_lora_resident_schedule", train)
    if identity_failure in ("dataset", "output_run"):
        with pytest.raises(RuntimeError, match="identity rejected"):
            cli.main(args)
        assert path.read_bytes() == data and "recover" not in events and "writer" not in events
    else:
        assert cli.main(args) == 0
        assert events[-2:] == ["unlock", "unlock"]
        if identity_failure == "no_steps":
            assert "recover" not in events and path.read_bytes() == data
        else:
            assert events.index("recover") < events.index("writer")
            if custom_path is not None:
                assert path.read_bytes() == data and custom_path.read_bytes() == data
                assert not list(output.glob("*.tail.jsonl"))
            else:
                assert [r["step"] for r in load_training_metrics_jsonl(path)] == [4]
                assert len(list(output.glob("*.tail.jsonl"))) == 1
    assert contract_checks and all(value == step for value in contract_checks)
