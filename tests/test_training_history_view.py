from __future__ import annotations

import json
from types import SimpleNamespace

from guipilot.recorder.loss_trend import LossEmaFileReader
from guipilot.recorder.training_page import TrainingPageMixin, _chart_samples
from guipilot.recorder.training_resources import ResourceUsage
from guipilot.recorder.training_ui import SUPERVISION_LABELS, training_supervision_prefill
from guipilot.sample_contract import current_sample_contract
from guipilot.supervision_scope import EXCLUDE_START_TOKENS, MOUSE_COORDINATES_ONLY
from tests.test_training_start_tokens_client import Value, form, source


def test_supervision_dropdown_passes_exactly_one_policy(tmp_path):
    app = form(tmp_path, source(tmp_path, False))
    app.training_supervision_scope_label = Value(SUPERVISION_LABELS[MOUSE_COORDINATES_ONLY])
    app._on_training_start_tokens_changed()
    argv = app._training_command()
    assert argv[argv.index("--supervision-scope") + 1] == MOUSE_COORDINATES_ONLY
    assert not {"--train-start-tokens", "--no-train-start-tokens"}.intersection(argv)
    assert training_supervision_prefill(app.training_model_path.get()) == EXCLUDE_START_TOKENS


def test_continue_keeps_explicit_coordinate_scope_and_verified_source(tmp_path):
    model = source(tmp_path, False)
    app = form(tmp_path, model)
    app._closing = False
    app.training_start_button = SimpleNamespace(configure=lambda **_kwargs: None)
    app.training_status_text = Value()
    app.training_supervision_scope_label = Value(SUPERVISION_LABELS[MOUSE_COORDINATES_ONLY])
    app.training_target_epochs.set("2")
    app.training_inherit_optimizer.set(True)
    app._on_training_start_tokens_changed()
    arguments = []
    app.start_training = lambda: arguments.extend(app._training_command())
    artifact = SimpleNamespace(artifact_dir=model, training_state={"train_start_tokens": False,
        "sample_contract": current_sample_contract(), "progress_format": "sample_cursor", "sample_cursor": 14651})
    app._finish_training_resume_lookup((tmp_path / "output").resolve(), artifact, "")
    assert arguments[arguments.index("--training-operation") + 1] == "continue"
    assert arguments[arguments.index("--supervision-scope") + 1] == MOUSE_COORDINATES_ONLY
    assert arguments[arguments.index("--target-epochs") + 1] == "2"
    assert "--inherit-optimizer" in arguments
    assert "14651" in app.training_resume_cursor_note


def test_incremental_reader_archives_compact_rows_and_ema_from_first_step(tmp_path):
    path = tmp_path / "metrics.jsonl"
    rows = [{"step": step, "loss": 2.0, "metrics": {"supervised_token_count": 20,
             "train_step_seconds": 0.99, "step_seconds": 1.25, "large_profile": "not retained"}}
            for step in range(1, 502)]
    path.write_text("".join(json.dumps(row)+"\n" for row in rows), encoding="utf-8")
    reader = LossEmaFileReader(retain_history=True)
    assert len(reader.read(path)) == 240
    assert len(reader.history) == len(reader.history_points) == 501
    assert reader.history[0] == (1, 2., {"train_step_seconds": 0.99, "step_seconds": 1.25,
                                        "supervised_token_count": 20})
    assert reader.history_points[0] == (1, 2., 20)
    assert reader.read(path)
    assert len(reader.history) == 501


def test_step_lookup_pagination_and_timings_dont_snap_back_on_append():
    app = TrainingPageMixin()
    app.training_loss_row_vars = tuple(tuple(Value() for _ in range(7)) for _ in range(6))
    app.training_history_end = None
    app.training_history_step = Value("15")
    app.training_history_status = Value()
    rows = app._training_history_storage = [(step, .3, {"step_seconds": 1.25, "train_step_seconds": .99})
                                            for step in range(1, 301)]
    app._update_training_loss_table(rows)
    assert app.training_loss_row_vars[-1][0].get() == "300"
    app._jump_training_history()
    selected_row = app.training_loss_row_vars[-1]
    assert [value.get() for value in selected_row[:6]] == ["15", "-", "-", "0.3000", "0.99 s", "1.25 s"]
    rows.append((301, 0., {"loss_skipped": True, "step_seconds": 1.}))
    app._update_training_loss_table(rows)
    assert selected_row[0].get() == "15"
    app._navigate_training_history(-1)
    assert selected_row[0].get() == "9"
    app._navigate_training_history(0)
    assert selected_row[0].get() == "301" and selected_row[3].get() == "—"


def test_full_depth_chart_reduction_keeps_early_spikes_endpoints_and_policy_boundary():
    rows = [(i, 99 if i == 41 else 1, int(i >= 312)) for i in range(1000)]
    sampled = _chart_samples(rows, 160, lambda row: row[1], lambda row: row[2])
    assert {0, 41, 311, 312, 999} <= {row[0] for row in sampled}
    assert len(sampled) <= 162


def test_loss_canvas_can_switch_full_file_to_recent_range(tmp_path):
    class Canvas:
        def __init__(self):
            self.labels = []

        def delete(self, *_args): self.labels.clear()
        def winfo_width(self): return 680
        def winfo_height(self): return 220
        def create_text(self, *args, **kwargs): self.labels.append(kwargs["text"])
        def create_oval(self, *args, **kwargs): pass
        def create_line(self, *args, **kwargs): pass

    path = tmp_path / "metrics.jsonl"
    path.write_text("".join(json.dumps({"step": i, "loss": 2})+"\n" for i in range(1, 601)), encoding="utf-8")
    app = TrainingPageMixin()
    app.training_metrics_path = Value(str(path))
    app.training_output_dir = Value(str(tmp_path))
    app.training_loss_canvas = Canvas()
    app.training_loss_range = Value("全部")
    app.render_training_loss_canvas()
    assert "步数 1" in app.training_loss_canvas.labels
    app.training_loss_range.set("最近 160 个有效步")
    app.render_training_loss_canvas()
    assert "步数 441" in app.training_loss_canvas.labels
    assert "最新 600" in app.training_loss_canvas.labels


def test_live_resource_remaining_and_limit():
    gib = 1024**3
    assert ResourceUsage("GPU 显存", 28*gib, 32*gib).fraction == .875
    assert "余 4.00 GiB" in ResourceUsage("GPU 显存", 28*gib, 32*gib).display
    assert ResourceUsage("系统提交").display == "—"
