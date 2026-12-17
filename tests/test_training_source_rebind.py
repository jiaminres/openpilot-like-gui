"""CPU-only post-completion path rebinding; no process, GUI or model launch."""
from dataclasses import replace
from types import SimpleNamespace
import threading

import pytest

from guipilot.recorder import training_page
from guipilot.recorder.training_page import TrainingPageMixin, _training_source_rebind_snapshot
from guipilot.training import production_checkpoint as checkpoints


class Value:
    def __init__(self, value=""):
        self.value, self.writes = value, []

    def get(self):
        return self.value

    def set(self, value):
        self.value = value
        self.writes.append(value)


class Harness(TrainingPageMixin):
    pass


def metadata(path, step, *, run="same-run", verified=True):
    path.mkdir(parents=True, exist_ok=True)
    manifest = path/"guipilot_production_manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    return checkpoints.ProductionCheckpointMetadata(
        artifact_dir=path.resolve(), manifest_path=manifest, artifact_type=checkpoints.FULL_STEP_CHECKPOINT,
        completed_epochs=0, global_step=step, target_epochs=1, weight_files=(),
        full_weight_coverage=True, verified=verified, created_unix=float(step), tokenizer={},
        training_state=dict(
            training_run_id=run, dataset_fingerprint="dataset", lora_recipe={"attention_rank": 32},
            epoch_steps_at_save=7643, micro_batch_size=2, max_context_tokens=32768,
            supervision_policy="all", history_turn_sample_ratio=1., gradient_accumulation_steps=8,
        ),
    )


@pytest.fixture
def environment(tmp_path, monkeypatch):
    output = (tmp_path/"output").resolve()
    source = metadata(output/"step-000000072", 72)
    latest = metadata(output/"step-000000744", 744)
    workers, callbacks = [], []

    class QueuedThread:
        def __init__(self, *, target, **_kwargs):
            self.target = target

        def start(self):
            workers.append(self.target)

    monkeypatch.setattr(training_page.threading, "Thread", QueuedThread)
    monkeypatch.setattr(checkpoints, "load_production_checkpoint_manifest", lambda path: source)
    monkeypatch.setattr(checkpoints, "is_production_checkpoint_metadata_verified", lambda item: item.verified)
    monkeypatch.setattr(checkpoints, "find_latest_verified_production_checkpoint", lambda path: latest)
    app = Harness()
    app._closing, app.training_process, app.training_stop_requested = False, None, False
    app._training_launch_generation = 7
    app.training_model_path, app.training_output_dir = Value(str(source.artifact_dir)), Value(str(output))
    app.training_status_text, app.status = Value(), Value()
    app.training_start_button = SimpleNamespace(configure=lambda **_kwargs: None)
    app._reset_training_control_buttons = lambda: None
    app._stop_training_metrics_poll = lambda: None
    app._update_training_status_output = lambda _lines: None
    app._post_ui_callback = callbacks.append
    argv = ["python", "--model-path", str(source.artifact_dir), "--output-dir", str(output)]
    snapshot = _training_source_rebind_snapshot(argv, 7)
    app._training_source_rebind_snapshot = snapshot
    return SimpleNamespace(app=app, output=output, source=source, latest=latest,
                           workers=workers, callbacks=callbacks, argv=argv, snapshot=snapshot)


def prune_source(env):
    env.source.manifest_path.unlink()
    env.source.artifact_dir.rmdir()


def complete_lookup(env):
    assert len(env.workers) == 1
    env.workers.pop()()
    assert len(env.callbacks) == 1
    env.callbacks.pop()()


def test_successful_same_output_pruned_source_rebinds_without_starting_training(environment):
    env = environment
    prune_source(env)
    env.app._training_subprocess_finished(0, ())
    assert env.app.training_model_path.get() == str(env.source.artifact_dir)
    complete_lookup(env)
    assert env.app.training_model_path.writes == [str(env.latest.artifact_dir)]
    assert env.app.training_process is None and env.app._training_source_rebind_pending is None
    assert "模型目录已更新至 step-000000744" in env.app.training_status_text.get()


def test_rebind_updates_existing_stringvar_caption_trace_without_a_tk_window(environment):
    import tkinter as tk

    env = environment
    interpreter = tk.Tcl()
    env.app.training_model_path = tk.StringVar(master=interpreter, value=str(env.source.artifact_dir))
    captions = []
    env.app.training_model_path.trace_add("write", lambda *_args: captions.append(env.app.training_model_path.get()))
    prune_source(env)
    env.app._training_subprocess_finished(0, ())
    complete_lookup(env)
    assert captions == [str(env.latest.artifact_dir)]


def test_rebind_uses_content_trajectory_across_new_B_G_not_legacy_schedule_tuple(environment, monkeypatch):
    env = environment
    state = dict(env.source.training_state, progress_format="sample_cursor", progress_version=1,
                 sample_fingerprint="same-ordered-data", epoch_sample_count=15276, sample_cursor=144,
                 gradient_window_complete=True, global_step=72, current_epoch_step=72, completed_epochs=0)
    source = replace(env.source, training_state=state)
    latest = replace(env.latest, training_state=dict(state, sample_cursor=1488,
                     micro_batch_size=8, gradient_accumulation_steps=16, global_step=744, current_epoch_step=744))
    monkeypatch.setattr(checkpoints, "load_production_checkpoint_manifest", lambda _path: source)
    monkeypatch.setattr(checkpoints, "find_latest_verified_production_checkpoint", lambda _path: latest)
    env.app._training_source_rebind_snapshot = _training_source_rebind_snapshot(env.argv, 7)
    prune_source(env)
    env.app._training_subprocess_finished(0, ())
    complete_lookup(env)
    assert env.app.training_model_path.writes == [str(latest.artifact_dir)]


def test_rebind_delegates_legacy_receipt_validation_to_checkpoint_helper_twice(environment, monkeypatch):
    env = environment
    calls = []
    def same_trajectory(source, latest):
        calls.append((source, latest))
        return source is env.source and latest is env.latest
    monkeypatch.setattr(checkpoints, "same_checkpoint_trajectory", same_trajectory)
    prune_source(env)
    env.app._training_subprocess_finished(0, ())
    complete_lookup(env)
    assert calls == [(env.source, env.latest), (env.source, env.latest)]
    assert env.app.training_model_path.writes == [str(env.latest.artifact_dir)]


@pytest.mark.parametrize("invalid", ["unverified", "unknown_run"])
def test_launch_snapshot_requires_verified_known_run_identity(environment, monkeypatch, invalid):
    env = environment
    source = (replace(env.source, verified=False) if invalid == "unverified" else
              replace(env.source, training_state=dict(env.source.training_state, training_run_id="")))
    monkeypatch.setattr(checkpoints, "load_production_checkpoint_manifest", lambda _path: source)
    if invalid == "unverified":
        with pytest.raises(ValueError, match="未通过校验"):
            _training_source_rebind_snapshot(env.argv, 7)
    else:
        assert _training_source_rebind_snapshot(env.argv, 7) is None


@pytest.mark.parametrize("return_code,stopped", [(-15, True), (1, False), (0, True)])
def test_failure_or_stop_never_rebinds_even_if_source_disappeared(environment, return_code, stopped):
    env = environment
    prune_source(env)
    env.app.training_stop_requested = stopped
    env.app._training_subprocess_finished(return_code, ())
    assert env.workers == [] and env.app.training_model_path.writes == []


def test_existing_source_and_external_or_raw_sources_are_not_auto_replaced(environment, tmp_path):
    env = environment
    env.app._training_subprocess_finished(0, ())
    assert env.workers == [] and not env.app.training_model_path.writes
    external = metadata(tmp_path/"external"/"step-000000072", 72)
    for source in (external.artifact_dir, tmp_path/"raw-model"):
        assert _training_source_rebind_snapshot(
            ["--model-path", str(source), "--output-dir", str(env.output)], 7,
        ) is None
    raw = env.output/"native-model"
    raw.mkdir()
    assert _training_source_rebind_snapshot(["--model-path", str(raw), "--output-dir", str(env.output)], 7) is None


@pytest.mark.parametrize("change", ["model", "output", "generation", "active_process", "continue_lookup", "closing", "source_restored"])
@pytest.mark.parametrize("when", ["before_lookup", "after_worker"])
def test_user_edits_and_new_tasks_win_before_and_after_async_discovery(environment, tmp_path, change, when):
    env = environment
    prune_source(env)
    if when == "after_worker":
        env.app._training_subprocess_finished(0, ())
        env.workers.pop()()
    if change == "model":
        env.app.training_model_path.value = str(tmp_path/"user-chosen-model")
    elif change == "output":
        env.app.training_output_dir.value = str(tmp_path/"user-chosen-output")
    elif change == "generation":
        env.app._training_launch_generation += 1
    elif change == "active_process":
        env.app.training_process = object()
    elif change == "continue_lookup":
        env.app.training_resume_lookup_pending = True
    elif change == "closing":
        env.app._closing = True
    else:
        env.source.artifact_dir.mkdir()
    if when == "after_worker":
        env.callbacks.pop()()
        assert env.app._training_source_rebind_pending is None
    else:
        env.app._rebind_pruned_training_source(env.snapshot)
        assert env.workers == []
    assert not env.app.training_model_path.writes


@pytest.mark.parametrize("failure", ["exception", "none", "wrong_run", "old_progress", "unverified", "outside_output", "gone_before_callback"])
def test_async_discovery_errors_preserve_input_and_leave_no_pending_or_disabled_ui(environment, monkeypatch, tmp_path, failure):
    env = environment
    prune_source(env)
    selected = env.latest
    if failure == "exception":
        def discover(_path):
            raise OSError("read failed")
        monkeypatch.setattr(checkpoints, "find_latest_verified_production_checkpoint", discover)
    elif failure == "none":
        selected = None
    elif failure == "wrong_run":
        selected = replace(selected, training_state=dict(selected.training_state, training_run_id="other-run"))
    elif failure == "old_progress":
        selected = replace(selected, global_step=72)
    elif failure == "unverified":
        selected = replace(selected, verified=False)
    elif failure == "outside_output":
        selected = metadata(tmp_path/"outside"/"step-000000744", 744)
    if failure != "exception":
        monkeypatch.setattr(checkpoints, "find_latest_verified_production_checkpoint", lambda _path: selected)
    env.app._training_subprocess_finished(0, ())
    env.workers.pop()()
    if failure == "gone_before_callback":
        env.latest.manifest_path.unlink()
        env.latest.artifact_dir.rmdir()
    env.callbacks.pop()()
    assert not env.app.training_model_path.writes
    assert env.app._training_source_rebind_pending is None
    assert "自动定位检查点失败" in env.app.training_status_text.get()


def test_thread_start_failure_reports_error_and_clears_pending(environment, monkeypatch):
    env = environment
    prune_source(env)

    class BrokenThread:
        def __init__(self, **_kwargs): pass
        def start(self): raise RuntimeError("thread unavailable")

    monkeypatch.setattr(training_page.threading, "Thread", BrokenThread)
    env.app._training_subprocess_finished(0, ())
    assert env.app._training_source_rebind_pending is None
    assert "thread unavailable" in env.app.training_status_text.get()
    assert not env.app.training_model_path.writes


def test_stale_completion_and_stale_pending_token_cannot_overwrite_new_task(environment):
    env = environment
    prune_source(env)
    env.app.training_process = object()
    env.app._training_subprocess_finished(0, (), process=object())
    assert env.workers == []
    env.app.training_process = None
    env.app._training_subprocess_finished(0, ())
    env.workers.pop()()
    new_token = object()
    env.app._training_source_rebind_pending = new_token
    env.callbacks.pop()()
    assert env.app._training_source_rebind_pending is new_token
    assert not env.app.training_model_path.writes


def test_launcher_records_actual_argv_source_and_new_generation(environment, monkeypatch):
    env = environment
    app = env.app
    app.training_model_path.value = str(env.output/"editable-but-not-launched")
    app.training_metrics_path = Value(str(env.output/"metrics.jsonl"))
    app.training_stop_thread = None
    app.training_output_lock = threading.Lock()
    app._start_training_metrics_poll = lambda: None
    process = SimpleNamespace()
    monkeypatch.setattr(training_page.subprocess, "Popen", lambda *_args, **_kwargs: process)
    app._run_training_subprocess(env.argv, "start")
    assert app._training_launch_generation == 8
    assert app._training_source_rebind_snapshot.source == env.source.artifact_dir
    assert app._training_source_rebind_snapshot.output == env.output
    assert app._training_source_rebind_snapshot.generation == 8
    assert app.training_process is process and not app.training_model_path.writes
