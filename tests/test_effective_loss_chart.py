"""Empty training steps stay in the table but never occupy a loss-plot slot."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from guipilot.recorder.loss_chart import chart_loss_is_valid, effective_loss_rows
from guipilot.recorder.training_page import TrainingPageMixin
from tests.test_training_history_view import Value


class Canvas:
    def __init__(self): self.lines, self.labels, self.ovals = [], [], []
    def winfo_width(self): return 680
    def winfo_height(self): return 220
    def delete(self, *_args):
        self.lines.clear()
        self.labels.clear()
        self.ovals.clear()
    def create_line(self, *xy, **kw): self.lines.append((xy, kw))
    def create_text(self, *xy, **kw): self.labels.append((xy, kw))
    def create_oval(self, *xy, **kw): self.ovals.append((xy, kw))


def item(step, loss=2., *, count=5, phase="one", run="run", **extra):
    return step, loss, dict(loss_weighting="uniform", phase_id=phase, training_run_id=run,
        supervised_token_count=count, loss_token_sum=loss*count, **extra)


def draw(rows):
    app = SimpleNamespace(training_loss_canvas=Canvas(), _read_training_losses=lambda **_kw: tuple(rows),
        _update_training_loss_table=Mock())
    TrainingPageMixin.render_training_loss_canvas(app)
    return app


def colored(app, color):
    return [xy for xy, options in app.training_loss_canvas.lines if options.get("fill") == color]


def labels(app):
    return [options["text"] for _xy, options in app.training_loss_canvas.labels]


def test_long_same_phase_empty_interval_has_no_points_no_axis_gap_and_no_visual_break():
    rows = [item(1, 4.), *[item(step, 0., count=0) for step in range(2, 100)], item(100, 2.), item(101, 1.)]
    app = draw(rows)
    blue, green = colored(app, "#2378D4"), colored(app, "#2F9461")
    assert len(blue) == len(green) == 2
    assert blue[0][2]-blue[0][0] == pytest.approx(blue[1][2]-blue[1][0])
    assert "步数 1" in labels(app) and "最新 101" in labels(app)
    assert "有效损失记录（等距）" in labels(app)
    assert len(app._update_training_loss_table.call_args.args[0]) == 6
    assert app._update_training_loss_table.call_args.args[0][-1][0] == 101


def test_phase_change_on_an_empty_row_still_prevents_cross_objective_connection():
    app = draw([item(1, 4., phase="one"), item(2, 0., count=0, phase="other", loss_skipped=True),
                item(3, 2., phase="one"), item(4, 1., phase="one")])
    assert len(colored(app, "#2378D4")) == len(colored(app, "#2F9461")) == 1


@pytest.mark.parametrize("bad", [0, -1, True, None, 1.5, float("nan")])
def test_explicit_invalid_supervision_counts_do_not_plot(bad):
    assert not chart_loss_is_valid(0., {"supervised_token_count": bad})


def test_legacy_missing_counts_are_kept_but_never_given_fictitious_ema_weight():
    app = draw([(1, 4., {}), (100, 2., {}), (101, 0., {})])
    assert len(colored(app, "#2378D4")) == 2 and colored(app, "#2F9461") == []
    assert chart_loss_is_valid(0., {})  # A genuine zero loss is not itself an empty-step marker.


def test_all_empty_rows_show_no_loss_curve_and_table_keeps_their_timing():
    rows = [item(1, 0., count=0, step_seconds=2.), item(2, 0., loss_skipped=True, step_seconds=3.)]
    app = draw(rows)
    assert colored(app, "#2378D4") == colored(app, "#2F9461") == []
    assert "尚无有效监督损失" in labels(app)
    assert app._update_training_loss_table.call_args.args[0] == tuple(rows)


def test_filter_is_read_only_and_preserves_full_history_phase_epochs():
    rows = [item(1), item(2, count=0), item(3, phase="other"), item(4, phase="one")]
    before = json.dumps(rows)
    entries = effective_loss_rows(rows)
    assert [entry.raw_position for entry in entries] == [0, 2, 3]
    assert [entry.position for entry in entries] == [0, 1, 2]
    assert [entry.segment for entry in entries] == [0, 1, 2]
    assert json.dumps(rows) == before


def test_recent_means_last_500_effective_rows_not_last_500_raw_steps(tmp_path):
    path = tmp_path / "metrics.jsonl"
    rows = []
    for index in range(640):
        rows.extend((item(index*3+1), item(index*3+2, 0., count=0), item(index*3+3, 0., count=0)))
    path.write_text("".join(json.dumps(dict(step=step, loss=loss, metrics={**metrics, "step_seconds": 2.})) + "\n"
        for step, loss, metrics in rows), encoding="utf-8")
    before = path.read_bytes()
    app = TrainingPageMixin()
    app.training_metrics_path, app.training_output_dir = Value(str(path)), Value(str(tmp_path))
    app.training_loss_canvas, app.training_loss_range = Canvas(), Value("最近 500 个有效步")
    app.training_loss_row_vars = tuple(tuple(Value() for _ in range(7)) for _ in range(6))
    app.render_training_loss_canvas()
    assert "步数 421" in labels(app) and "最新 1918" in labels(app)
    assert len(colored(app, "#2378D4")) == 499
    assert app.training_loss_row_vars[-1][0].get() == "1920"
    assert app.training_loss_row_vars[-1][3].get() == "—"
    assert app.training_loss_row_vars[-1][5].get() == "2.00 s"
    app.training_loss_range.set("全部")
    app.render_training_loss_canvas()
    assert "步数 1" in labels(app) and "最新 1918" in labels(app)
    assert app._training_loss_ema_reader.history[1][2]["supervised_token_count"] == 0
    assert path.read_bytes() == before

    # Appending slides the recent range by one effective step, not by the
    # skipped row. A subsequent switch to the full view must see the same tail.
    with path.open("a", encoding="utf-8") as stream:
        for step, loss, metrics in (item(1921, count=0), item(1922, loss=3.)):
            stream.write(json.dumps(dict(step=step, loss=loss, metrics=metrics)) + "\n")
    app.training_loss_range.set("最近 500 个有效步")
    app.render_training_loss_canvas()
    assert "步数 424" in labels(app) and "最新 1922" in labels(app)
    app.training_loss_range.set("全部")
    app.render_training_loss_canvas()
    assert "步数 1" in labels(app) and "最新 1922" in labels(app)


def test_same_global_step_from_different_runs_has_correct_ema_row_ownership(tmp_path):
    rows = [item(10, 2., run="first"), item(11, 0., count=0, run="first"),
            item(10, 4., run="second"), item(12, 2., run="second")]
    path = tmp_path / "metrics.jsonl"
    path.write_text("".join(json.dumps(dict(step=step, loss=loss, metrics=metrics)) + "\n"
        for step, loss, metrics in rows), encoding="utf-8")
    app = TrainingPageMixin()
    app.training_metrics_path, app.training_output_dir = Value(str(path)), Value(str(tmp_path))
    app.training_loss_canvas, app.training_loss_range = Canvas(), Value("全部")
    app.render_training_loss_canvas()
    assert len(colored(app, "#2378D4")) == len(colored(app, "#2F9461")) == 1
    blue, green = colored(app, "#2378D4")[0], colored(app, "#2F9461")[0]
    assert blue[0] == green[0] == pytest.approx((56 + 670)/2)
    assert app._training_loss_ema_reader.history_point_positions == [0, 2, 3]
