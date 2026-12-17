"""Isolated, withdrawn Tk status widgets; never attach to the running client."""
from types import SimpleNamespace
import tkinter as tk

import pytest

from guipilot.recorder.training_page import TrainingPageMixin


class Value:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value


@pytest.fixture(scope="module")
def status_root():
    try:
        root = tk.Tk()
    except tk.TclError as error:
        pytest.skip(f"Tk display unavailable for isolated widget test: {error}")
    # Do not map, raise or focus any desktop window. A real Text still lays
    # out wrapped display lines in this explicit, unmapped viewport.
    root.withdraw()
    try:
        yield root
    finally:
        root.destroy()


@pytest.fixture
def status_widget(status_root):
    root = status_root
    box = tk.Text(root, wrap="word", font=("Consolas", 9), height=10)
    box.place(x=0, y=0, width=340, height=150)
    root.update_idletasks()
    app = SimpleNamespace(
        training_status_box=box, training_debug_profile=Value(True), training_profile_steps=Value("8"),
        training_metrics_path=Value("run-a/metrics.jsonl"), training_process=SimpleNamespace(pid=123),
        _read_training_metric_payloads=lambda: (),
    )
    metrics = dict(
        cache_backend="cpu_authoritative_layer_streaming", max_resident_layers=2, batch_size=2,
        logical_input_tokens_max=5120, seq_len=824, step_seconds=25, train_step_seconds=24,
        checkpoint_activation_storage="cpu", cuda_allocated_bytes=2*1024**3,
        cuda_reserved_bytes=3*1024**3, checkpoint_path="run-a/step-000000100",
        profile={"stage_seconds": {f"train_step.layers.long_stage_{index}": index for index in range(8)}},
    )
    try:
        yield root, app, metrics
    finally:
        box.destroy()


def render(root, app, step, metrics):
    TrainingPageMixin._update_training_status_box(app, None if metrics is None else (step, 1.2, metrics))
    root.update_idletasks()


def scroll_to_wrapped_detail(root, box):
    # The checkpoint-input explanation is logical line 13 and wraps across
    # real display rows. Preserve its second visual row, not merely line 13.
    target = box.index("13.0 + 1 display lines")
    assert target.startswith("13.") and target != "13.0"
    box.yview(target)
    root.update_idletasks()
    assert box.index("@0,0") == target
    return target


def test_unchanged_poll_does_not_rewrite_or_reset_real_text(status_widget, monkeypatch):
    root, app, metrics = status_widget
    box = app.training_status_box
    render(root, app, 104, metrics)
    target = scroll_to_wrapped_detail(root, box)
    writes = []
    delete, insert = box.delete, box.insert
    monkeypatch.setattr(box, "delete", lambda *args: (writes.append("delete"), delete(*args))[-1])
    monkeypatch.setattr(box, "insert", lambda *args: (writes.append("insert"), insert(*args))[-1])
    for _ in range(6):
        render(root, app, 104, dict(metrics))
    assert writes == []
    assert box.index("@0,0") == target
    assert str(box.cget("state")) == "disabled"


def test_new_metrics_preserve_first_visible_wrapped_row_and_keep_text_readonly(status_widget):
    root, app, metrics = status_widget
    box = app.training_status_box
    render(root, app, 104, metrics)
    target = scroll_to_wrapped_detail(root, box)
    for step in range(105, 109):
        render(root, app, step, dict(metrics, logical_input_tokens_max=5120+step))
        assert box.index("@0,0") == target
        assert f"微步：{step}" in box.get("1.0", "end-1c")
        assert str(box.cget("state")) == "disabled"
    # Completing the same process is not a new run and must not jump up.
    app.training_process = None
    render(root, app, 109, metrics)
    assert box.index("@0,0") == target


@pytest.mark.parametrize("new_context", ["process", "path", "no_metrics", "run_id"])
def test_new_run_or_no_metrics_can_return_to_top_without_losing_readonly_state(status_widget, new_context):
    root, app, metrics = status_widget
    box = app.training_status_box
    render(root, app, 104, metrics)
    scroll_to_wrapped_detail(root, box)
    if new_context == "process":
        app.training_process = SimpleNamespace(pid=456)
    elif new_context == "path":
        app.training_metrics_path.value = "run-b/metrics.jsonl"
    elif new_context == "run_id":
        metrics = dict(metrics, training_run_id="new-run")
    else:
        metrics = None
    render(root, app, 104, metrics)
    assert box.index("@0,0") == "1.0"
    assert str(box.cget("state")) == "disabled"


def test_shorter_changed_details_clamp_old_view_safely(status_widget):
    root, app, metrics = status_widget
    box = app.training_status_box
    render(root, app, 104, metrics)
    box.yview_moveto(1.0)
    root.update_idletasks()
    render(root, app, 105, dict(metrics, profile={}))
    assert int(box.index("@0,0").split(".")[0]) > 1
    assert str(box.cget("state")) == "disabled"
