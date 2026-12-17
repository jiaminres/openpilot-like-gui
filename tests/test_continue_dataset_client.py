"""Continue restart consent uses fake children only; no model or GUI is opened."""
from __future__ import annotations

import io
import json
import threading
from types import SimpleNamespace

import pytest

from guipilot.config_defaults import TRAINING_DEFAULTS
from guipilot.recorder import training_page
from guipilot.recorder.continue_training_ui import (
    capture_training_form, matching_dataset_mismatch,
)
from guipilot.recorder.training_page import TrainingPageMixin
from guipilot.recorder.training_ui import SUPERVISION_LABELS
from guipilot.sample_contract import current_sample_contract
from guipilot.training.continue_errors import (
    CONTINUE_DATASET_MISMATCH_PREFIX, ContinueDatasetMismatch,
    parse_continue_dataset_mismatch, training_request_fingerprint,
)


class Value:
    def __init__(self, value=""):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class Harness(TrainingPageMixin):
    pass


def form(tmp_path):
    app = Harness()
    for name in TRAINING_DEFAULTS.__dataclass_fields__:
        setattr(app, "training_" + name, Value(getattr(TRAINING_DEFAULTS, name)))
    app.training_model_path = Value(str(tmp_path / "old input"))
    app.training_output_dir = Value(str(tmp_path / "output"))
    app.training_session_dirs = Value(str(tmp_path / "new selected session"))
    app.training_metrics_path = Value("")
    app.training_supervision_scope_label = Value(SUPERVISION_LABELS["exclude_start_tokens"])
    app.training_max_history_prefix_tokens.set("32768")
    app.training_lora_rank.set("32")
    app.training_shared_mlp_lora_rank.set("24")
    app.training_micro_batch_size.set("12")
    app.training_gradient_accumulation_steps.set("6")
    app.training_target_epochs.set("2")
    app.training_inherit_optimizer.set(False)
    for name in ("training_train_start_tokens_explicit", "training_training_mode_explicit",
                 "training_loss_weighting_explicit"):
        setattr(app, name, True)
    app._training_session_dir_list = lambda: [tmp_path / "new selected session"]
    app.training_status_text, app.status = Value(), Value()
    app.training_start_button = SimpleNamespace(configure=lambda **_kw: None)
    app._reset_training_control_buttons = lambda: None
    app._stop_training_metrics_poll = lambda: None
    app._update_training_status_output = lambda _lines: None
    app._training_launch_preflight_busy = lambda: False
    app._closing, app.training_process, app.training_stop_requested = False, None, False
    app.root = object()
    launches = []
    app._start_training_launch_preflight = lambda argv, status, **kw: launches.append((tuple(argv), status, kw))
    return app, launches


def prepare_continue(tmp_path, monkeypatch):
    app, launches = form(tmp_path)
    callbacks, workers = [], []
    app._post_ui_callback = callbacks.append

    class Thread:
        def __init__(self, *, target, **_kw):
            self.target = target

        def start(self):
            workers.append(self.target)

    monkeypatch.setattr(training_page.threading, "Thread", Thread)
    from guipilot.training import production_checkpoint
    source = (tmp_path / "output/step-000000031").resolve()
    selected = SimpleNamespace(artifact_dir=source, training_state={
        "sample_contract": current_sample_contract(), "sample_cursor": 180,
        "progress_format": "sample_cursor", "context_budget_kind": "history_prefix",
        "max_history_prefix_tokens": 8192, "lora_recipe": {
            "attention_rank": 8, "shared_mlp_rank": 4},
    })
    monkeypatch.setattr(production_checkpoint, "find_latest_verified_production_checkpoint", lambda _p: selected)
    app.resume_training()
    workers.pop()()
    callbacks.pop()()
    assert len(launches) == 1
    return app, launches, callbacks, workers, source


def marker_for(argv):
    def arg(name):
        return argv[argv.index(name) + 1]
    line = ContinueDatasetMismatch(source_checkpoint=arg("--model-path"), source_manifest_sha256="a" * 64,
        mismatches={"sample_fingerprint": {"saved": "b" * 64, "current": "c" * 64}}).marker_line(
            output_dir=arg("--output-dir"), supervision_scope=arg("--supervision-scope"),
            request_sha256=training_request_fingerprint(argv[3:]))
    return parse_continue_dataset_mismatch(line), line


def test_confirm_reuses_same_output_and_restores_original_requested_parameters(tmp_path, monkeypatch):
    app, launches, _, _, source = prepare_continue(tmp_path, monkeypatch)
    argv = launches[0][0]
    assert argv[argv.index("--max-history-prefix-tokens") + 1] == "8192"
    assert argv[argv.index("--lora-rank") + 1] == "8"
    marker, line = marker_for(argv)
    prompts = []
    monkeypatch.setattr(training_page.messagebox, "askyesno", lambda *a, **kw: prompts.append((a, kw)) or True)
    assert matching_dataset_mismatch([line], argv) == marker
    assert app._confirm_training_data_restart(marker, argv)
    assert len(prompts) == 1 and "第0步" in prompts[0][0][1]
    retry = launches[1][0]
    for name, expected in {"--model-path": str(source), "--output-dir": str(tmp_path / "output"),
            "--max-history-prefix-tokens": "32768", "--lora-rank": "32", "--shared-mlp-lora-rank": "24",
            "--micro-batch-size": "12", "--gradient-accumulation-steps": "6", "--target-epochs": "2",
            "--training-operation": "continue", "--restart-source-checkpoint": str(source),
            "--restart-source-sha256": "a" * 64}.items():
        assert retry[retry.index(name) + 1] == expected, name
    assert "--restart-data-phase" in retry and "--no-inherit-optimizer" in retry
    assert not (tmp_path / "output").exists()
    assert matching_dataset_mismatch([line], retry) is None
    assert not app._confirm_training_data_restart(marker, argv)  # Never ask repeatedly.


def test_cancel_is_once_and_never_starts_or_writes(tmp_path, monkeypatch):
    app, launches, _, _, _ = prepare_continue(tmp_path, monkeypatch)
    argv = launches[0][0]
    marker, _ = marker_for(argv)
    before = capture_training_form(app)
    prompts = []
    monkeypatch.setattr(training_page.messagebox, "askyesno", lambda *a, **kw: prompts.append(a) or False)
    assert app._confirm_training_data_restart(marker, argv)
    assert capture_training_form(app) == before and len(launches) == 1
    assert "已取消" in app.training_status_text.get()
    assert not app._confirm_training_data_restart(marker, argv) and len(prompts) == 1
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("mutation", ["before", "during", "closing", "new_request"])
def test_stale_or_edited_form_never_launches_after_confirmation(tmp_path, monkeypatch, mutation):
    app, launches, _, _, _ = prepare_continue(tmp_path, monkeypatch)
    argv = launches[0][0]
    marker, _ = marker_for(argv)
    prompts = []
    def answer(*_a, **_kw):
        prompts.append(True)
        if mutation == "during":
            app.training_target_epochs.set("5")
        elif mutation == "closing":
            app._closing = True
        elif mutation == "new_request":
            app._training_continue_request = {}
        return True
    monkeypatch.setattr(training_page.messagebox, "askyesno", answer)
    if mutation == "before":
        app.training_gradient_accumulation_steps.set("2")
    assert app._confirm_training_data_restart(marker, argv)
    assert len(prompts) == (0 if mutation == "before" else 1)
    assert len(launches) == 1 and not (tmp_path / "output").exists()


@pytest.mark.parametrize("field,value", [
    ("request_sha256", "f" * 64), ("source_checkpoint", "C:/elsewhere/step"),
    ("output_dir", "C:/elsewhere"), ("supervision_scope", "include_start_tokens"),
    ("source_manifest_sha256", "invalid"), ("code", "different_error"),
])
def test_foreign_or_bad_marker_never_prompts(tmp_path, monkeypatch, field, value):
    app, launches, _, _, _ = prepare_continue(tmp_path, monkeypatch)
    argv = launches[0][0]
    marker, _ = marker_for(argv)
    marker[field] = value
    line = CONTINUE_DATASET_MISMATCH_PREFIX + json.dumps(marker)
    assert matching_dataset_mismatch([line], argv) is None
    monkeypatch.setattr(training_page.messagebox, "askyesno", lambda *_a, **_kw: pytest.fail("unexpected prompt"))
    assert not app._confirm_training_data_restart(marker, argv)
    assert len(launches) == 1


def test_plain_error_and_start_never_authorize_restart(tmp_path, monkeypatch):
    app, launches, _, _, _ = prepare_continue(tmp_path, monkeypatch)
    argv = list(launches[0][0])
    assert matching_dataset_mismatch(["dataset changed; please restart", "{bad json"], argv) is None
    _, line = marker_for(argv)
    argv[argv.index("--training-operation") + 1] = "start"
    assert matching_dataset_mismatch([line], argv) is None


def test_lookup_edits_and_stale_callback_do_not_overwrite_form(tmp_path, monkeypatch):
    app, _ = form(tmp_path)
    request = {"requested_form": capture_training_form(app)}
    app._training_continue_request = request
    app.training_resume_lookup_pending = True
    app.training_max_history_prefix_tokens.set("4096")
    app._finish_training_resume_lookup(tmp_path / "output", None, "", request=request)
    assert "配置已改变" in app.training_status_text.get()
    assert app.training_max_history_prefix_tokens.get() == "4096"
    newer = {"requested_form": capture_training_form(app)}
    app._training_continue_request = newer
    app.training_resume_lookup_pending = True
    app._finish_training_resume_lookup(tmp_path / "output", None, "obsolete", request=request)
    assert app.training_resume_lookup_pending  # Old callback cannot clear a newer lookup.


def test_finished_owned_worker_prompts_only_after_process_handle_is_released(tmp_path, monkeypatch):
    app, launches, _, _, _ = prepare_continue(tmp_path, monkeypatch)
    argv = launches[0][0]
    marker, _ = marker_for(argv)
    child = SimpleNamespace(poll=lambda: 2)
    app.training_process = child
    def answer(*_a, **_kw):
        assert app.training_process is None
        return True
    monkeypatch.setattr(training_page.messagebox, "askyesno", answer)
    app._training_subprocess_finished(2, (), process=child, dataset_mismatch=marker)
    assert len(launches) == 2


def test_old_worker_or_user_stop_cannot_prompt(tmp_path, monkeypatch):
    app, launches, _, _, _ = prepare_continue(tmp_path, monkeypatch)
    marker, _ = marker_for(launches[0][0])
    child, newer = object(), object()
    app.training_process = newer
    monkeypatch.setattr(training_page.messagebox, "askyesno", lambda *_a, **_kw: pytest.fail("unexpected prompt"))
    app._training_subprocess_finished(2, (), process=child, dataset_mismatch=marker)
    assert app.training_process is newer
    app.training_process = child
    app.training_stop_requested = True
    app._training_subprocess_finished(2, (), process=child, dataset_mismatch=marker)
    assert len(launches) == 1


def test_runtime_keeps_marker_even_when_it_scrolls_out_of_log_tail(tmp_path, monkeypatch):
    app, launches, callbacks, workers, _ = prepare_continue(tmp_path, monkeypatch)
    argv = launches[0][0]
    marker, line = marker_for(argv)
    child = SimpleNamespace(stdout=io.StringIO(line + "\n" + "ordinary log\n" * 150), wait=lambda: 2)
    app.training_stop_thread = None
    app.training_output_lock = threading.Lock()
    app._start_training_metrics_poll = lambda: None
    app._queue_training_status_output = lambda _lines: None
    app._training_subprocess_finished = lambda code, lines, **kw: callbacks.append((code, lines, kw))
    monkeypatch.setattr(training_page.subprocess, "Popen", lambda *_a, **_kw: child)
    monkeypatch.setattr(training_page, "_training_source_rebind_snapshot", lambda *_a: None)
    app._run_training_subprocess(argv, "test only")
    workers.pop()()
    callbacks.pop(0)()
    code, tail, kwargs = callbacks.pop()
    assert code == 2 and len(tail) == 100 and not any("MISMATCH" in text for text in tail)
    assert kwargs["dataset_mismatch"] == marker and kwargs["process"] is child


def test_preflight_machine_marker_offers_confirmation_instead_of_generic_failure(tmp_path, monkeypatch):
    app, launches, callbacks, workers, _ = prepare_continue(tmp_path, monkeypatch)
    argv = launches[0][0]
    _, line = marker_for(argv)
    child = SimpleNamespace(returncode=None)
    child.poll = lambda: child.returncode
    def communicate(**_kw):
        child.returncode = 2
        return "", line + "\n"
    child.communicate = communicate
    monkeypatch.setattr(training_page.subprocess, "Popen", lambda *_a, **_kw: child)
    monkeypatch.setattr(training_page.messagebox, "askyesno", lambda *_a, **_kw: False)
    app._training_configuration_error = lambda _m: pytest.fail("structured mismatch became generic error")
    TrainingPageMixin._start_training_launch_preflight(app, argv, "continue", is_continue=True)
    assert app.training_launch_preflight_pending
    workers.pop()()
    callbacks.pop()()
    assert not app.training_launch_preflight_pending and app.training_launch_preflight_process is None
    assert "已取消新数据阶段" in app.training_status_text.get() and len(launches) == 1
    assert not (tmp_path / "output").exists()


def test_cancelling_close_invalidates_old_lookup_without_leaving_client_busy(tmp_path, monkeypatch):
    app, _ = form(tmp_path)
    request = {"requested_form": capture_training_form(app)}
    app._training_continue_request = request
    app.training_resume_lookup_pending = True
    app._cancel_training_launch_preflight()
    assert not app.training_resume_lookup_pending and app._training_continue_request is None
    app._finish_training_resume_lookup(tmp_path / "output", None, "obsolete", request=request)
    assert "已取消" in app.training_status_text.get()
