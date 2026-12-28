"""Training-page formatting is display-only and has no model dependencies."""
from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys

import pytest

from guipilot.recorder.training_presentation import training_display_log_lines, training_progress_view, recent_log_progress
from guipilot.recorder.training_page import TrainingPageMixin


def test_overall_progress_uses_samples_across_epochs_not_inherited_model_steps():
    metrics = dict(progress_format="sample_cursor", sample_cursor=12, epoch_sample_count=12803,
        completed_epochs=0, dataset_start_global_step=397, target_steps=2531)
    first = training_progress_view((398, 1., metrics), target_epochs=2)
    assert first.fraction == pytest.approx(12/25606)
    half = training_progress_view((1464, 1., {**metrics, "sample_cursor": 12803}), target_epochs=2)
    assert half.fraction == .5 and half.secondary == "已完成 1 / 2 轮"
    complete = training_progress_view((2531, 1., {**metrics, "sample_cursor": 25606}), target_epochs=2)
    assert complete.fraction == 1. and complete.percentage == "100.0%"


@pytest.mark.parametrize("cursor,count", [(None, 20), (True, 20), (10, None), (10, 0), (float("nan"), 20)])
def test_modern_missing_or_invalid_sample_counts_never_fabricate_progress_from_steps(cursor, count):
    value = training_progress_view((500, 1., dict(progress_format="sample_cursor",
        sample_cursor=cursor, epoch_sample_count=count, target_steps=1000)), target_epochs=2)
    assert value.fraction == 0. and value.percentage == "—"


def test_waiting_and_legacy_progress_are_honest_and_inputs_unchanged():
    assert training_progress_view(None, target_epochs=2, planned_samples=100).secondary == "每轮 100 个样本 · 共 2 轮"
    latest = (1010, 2., {"target_steps": 1020, "dataset_start_global_step": 1000})
    before = deepcopy(latest)
    assert training_progress_view(latest, target_epochs=2).fraction == .5
    assert latest == before


def test_idle_log_progress_is_not_presented_as_a_recoverable_checkpoint():
    latest = (1656, 0., dict(progress_format="sample_cursor", sample_cursor=14735, epoch_sample_count=12803))
    view = training_progress_view(latest, target_epochs=2)
    marked = recent_log_progress(view)
    assert marked.primary.startswith("最近日志") and "14,735" in marked.primary
    assert "非恢复进度" in marked.secondary and "已保存检查点" in marked.secondary
    assert view.primary.startswith("已处理")  # Presentation did not mutate the live view.


def test_visible_logs_remove_machine_and_test_decorations_but_keep_errors_and_tensor_shapes():
    original = ["12:00 | 信息 | 正在保存 [qwen_production_fixed_step_artifact=started,step:36]",
        "== 42 passed, 2 skipped", "[qwen_production_ready=True]", "return_code=0",
        "RuntimeError: invalid shape [2, 3]", "Traceback (most recent call last):"]
    before = list(original)
    view = training_display_log_lines(original)
    assert view == ("12:00 | 信息 | 正在保存", "训练进程已结束", "RuntimeError: invalid shape [2, 3]",
                    "Traceback (most recent call last):")
    assert original == before
    assert training_display_log_lines(["return_code=1"]) == ("训练进程已退出（代码 1）",)


def test_presentation_import_is_tensor_free():
    code = "import sys; import guipilot.recorder.training_presentation; assert 'torch' not in sys.modules"
    result = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_log_refresh_preserves_user_scroll_position_instead_of_forcing_latest():
    from types import SimpleNamespace
    class Box:
        def __init__(self): self.moves, self.seen, self.text = [], [], ""
        def yview(self): return .25, .5
        def configure(self, **_kwargs): pass
        def delete(self, *_args): pass
        def insert(self, _index, text): self.text = text
        def see(self, where): self.seen.append(where)
        def yview_moveto(self, fraction): self.moves.append(fraction)
    box = Box()
    owner = SimpleNamespace(training_output_box=box, _closing=True,
        _training_status_from_output_lines=lambda _rows: None)
    lines = tuple(f"训练记录 {index}" for index in range(100))
    TrainingPageMixin._update_training_status_output(owner, lines)
    assert box.moves == [.25] and box.seen == []
    assert box.text == "\n".join(lines)


def test_stdout_reader_keeps_one_hundred_lines_without_changing_raw_log_writes():
    import inspect
    body = inspect.getsource(TrainingPageMixin._run_training_subprocess)
    assert "deque(maxlen=100)" in body
    assert "log_file.write(line)" in body


def test_history_summary_displays_in_full_without_reporting_failure_or_checkpoint():
    from types import SimpleNamespace
    import tkinter as tk
    from guipilot.recorder.training_ui import training_status_from_output_lines

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display unavailable")
    root.withdraw()
    try:
        box = tk.Text(root, wrap="word")
        owner = SimpleNamespace(training_output_box=box, _closing=True,
                                _training_status_from_output_lines=training_status_from_output_lines)
        body = "先前任务失败，" + "继续任务。" * 180 + "[qwen_production_fixed_step_artifact=finished]"
        line = "12:05:09 | 信息 | 历史摘要正文 | 样本 320 | " + body
        TrainingPageMixin._update_training_status_output(owner, (line, "12:06:00 | 错误 | 保存失败"))
        assert box.get("1.0", "1.end") == line
        assert "summary" in box.tag_names("1.0") and "failure" not in box.tag_names("1.0")
        assert "failure" in box.tag_names("2.0")
        assert not hasattr(owner, "training_latest_full_save_text")
    finally:
        root.destroy()
