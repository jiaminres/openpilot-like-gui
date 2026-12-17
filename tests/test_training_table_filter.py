"""Effective detail rows describe actual model work, not only loss-bearing steps."""
from copy import deepcopy
import json

import pytest

from guipilot.recorder.loss_trend import LossEmaFileReader
from guipilot.recorder.training_page import TrainingPageMixin
from guipilot.recorder.training_table import ALL, EFFECTIVE, model_compute_kind, training_table_rows
from tests.test_training_history_view import Value


@pytest.mark.parametrize("metrics,kind", [
    ({"supervised_token_count": 5, "zero_supervision_fast_path": None}, "模型前向"),
    ({"supervised_token_count": 0, "zero_supervision_fast_path": "safe_history_only", "cache_history_forward_tokens": 80}, "历史前向"),
    ({"supervised_token_count": 0, "zero_supervision_fast_path": "safe_history_only", "cache_replay_prefix_tokens": 1000}, "历史前向"),
    ({"supervised_token_count": 0, "zero_supervision_fast_path": "window_finalize", "prefix_vjp_flushed_before_optimizer": True,
      "prefix_vjp_recorded_transitions": 3}, "历史梯度回放"),
    ({"supervised_token_count": 0, "zero_supervision_fast_path": "window_finalize", "prefix_vjp_flushed_before_optimizer": True}, "历史梯度回放"),
    ({"supervised_token_count": 0, "zero_supervision_fast_path": "empty_window", "private_prediction_suffix_executed": False}, None),
    ({"supervised_token_count": 0, "zero_supervision_fast_path": "empty_tail", "step_seconds": 1000., "resident_optimizer_step_applied": True}, None),
    ({"supervised_token_count": 0, "zero_supervision_fast_path": "safe_history_only", "cache_history_forward_tokens": 0}, None),
    ({"supervised_token_count": 0, "zero_supervision_fast_path": "metadata_only"}, None),
    ({"supervised_token_count": 0, "zero_supervision_fast_path": "window_finalize", "prefix_vjp_flushed_before_optimizer": True,
      "prefix_vjp_recorded_transitions": 0}, None),
    ({"private_prediction_suffix_executed": True, "loss_skipped": True}, "模型前向"),
    ({"private_native_visual_executed": True}, "模型前向"),
    ({"supervised_token_count": 0, "loss_skipped": True}, "旧版完整路径"),
    ({}, "旧版完整路径"),
])
def test_compute_classification_uses_real_work_evidence_and_keeps_legacy_full_forwards(metrics, kind):
    before = deepcopy(metrics)
    assert model_compute_kind(metrics) == kind
    assert metrics == before


def record(step, *, computed):
    return step, 2. if computed else 0., dict(supervised_token_count=5 if computed else 0,
        zero_supervision_fast_path=None if computed else "empty_window", private_prediction_suffix_executed=computed,
        loss_skipped=not computed, step_seconds=1.5 if computed else .01, train_step_seconds=1.2 if computed else .005,
        sample_cursor=step * 12)


def app_with_rows(rows):
    app = TrainingPageMixin()
    app._training_history_storage = rows
    app.training_history_scope = Value(EFFECTIVE)
    app.training_history_end = None
    app.training_history_step = Value()
    app.training_history_status = Value()
    app.training_loss_row_vars = tuple(tuple(Value() for _ in range(7)) for _ in range(6))
    return app


def visible_steps(app):
    return [row[0].get() for row in app.training_loss_row_vars if row[0].get()]


def test_default_effective_rows_keep_original_step_numbers_and_lookup_hidden_step_switches_to_all():
    rows = [record(step, computed=step % 3 == 1) for step in range(1, 21)]
    before = deepcopy(rows)
    app = app_with_rows(rows)
    app._update_training_loss_table(rows)
    assert visible_steps(app) == ["4", "7", "10", "13", "16", "19"]
    assert "有效" in app.training_history_status.get() and "全部20条" in app.training_history_status.get()
    app.training_history_step.set("18")
    app._jump_training_history()
    assert app.training_history_scope.get() == ALL
    assert visible_steps(app)[-1] == "18"
    assert "步18无模型计算，已显示全部" in app.training_history_status.get()
    assert app.training_loss_row_vars[-1][5].get() == "0.01 s"
    rows.append(record(21, computed=False))
    app._update_training_loss_table(rows)
    assert visible_steps(app)[-1] == "18"  # A pinned old page does not jump on append.
    app._set_training_history_scope(EFFECTIVE)
    assert visible_steps(app)[-1] == "16"
    app._navigate_training_history(0)
    assert visible_steps(app)[-1] == "19"
    assert rows[:20] == before


def test_history_forward_and_empty_loss_vjp_rows_still_appear_in_effective_table():
    rows = [record(1, computed=True), (2, 0., dict(supervised_token_count=0, loss_skipped=True,
        zero_supervision_fast_path="safe_history_only", cache_history_forward_tokens=100, step_seconds=3.)),
        (3, 0., dict(supervised_token_count=0, loss_skipped=True, zero_supervision_fast_path="window_finalize",
        prefix_vjp_flushed_before_optimizer=True, prefix_vjp_recorded_transitions=4, step_seconds=120.))]
    app = app_with_rows(rows)
    app._update_training_loss_table(rows)
    assert visible_steps(app) == ["1", "2", "3"]
    assert app.training_loss_row_vars[1][3].get() == app.training_loss_row_vars[2][3].get() == "—"
    assert app.training_loss_row_vars[2][5].get() == "120.00 s"
    assert len(training_table_rows(rows)) == len(rows)


def test_reader_retains_execution_evidence_and_raw_progress_fallback_is_not_table_filtered(tmp_path):
    path = tmp_path / "metrics.jsonl"
    rows = [record(step, computed=step % 5 != 0) for step in range(1, 501)]
    path.write_text("".join(json.dumps(dict(step=step, loss=loss, metrics=metrics)) + "\n"
        for step, loss, metrics in rows), encoding="utf-8")
    before = path.read_bytes()
    reader = LossEmaFileReader(retain_history=True)
    reader.read(path, include_skipped=True)
    assert len(reader.history) == 500 and len(training_table_rows(reader.history)) == 400
    assert reader.history[4][2]["zero_supervision_fast_path"] == "empty_window"
    assert reader.history[0][2]["private_prediction_suffix_executed"] is True
    app = TrainingPageMixin()
    app.training_metrics_path, app.training_output_dir = Value(str(path)), Value(str(tmp_path))
    latest = app._latest_training_metric()
    assert latest[0] == 500 and latest[2]["sample_cursor"] == 6000
    assert latest[2]["zero_supervision_fast_path"] == "empty_window"
    assert path.read_bytes() == before


def test_pure_filter_never_changes_archive_order_or_cursor_fields_and_all_returns_original_rows():
    rows = [record(10, computed=True), record(11, computed=False), record(12, computed=True)]
    selected = training_table_rows(rows)
    assert selected[0] is rows[0] and selected[1] is rows[2]
    assert [row[2]["sample_cursor"] for row in rows] == [120, 132, 144]
    assert training_table_rows(rows, ALL) == tuple(rows)
    with pytest.raises(ValueError):
        training_table_rows(rows, "unknown")
