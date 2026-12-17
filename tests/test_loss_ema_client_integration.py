import hashlib
import json
from types import SimpleNamespace

import pytest

from guipilot.recorder.training_page import TrainingPageMixin, _display_loss_trend
from guipilot.recorder.training_ui import training_token_weighted_loss_trend


class Value:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value


def payload(step, loss, count=1, **metrics):
    return {"step": step, "loss": loss, "metrics": {"supervised_token_count": count, **metrics}}


def write(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')


def owner(path):
    return SimpleNamespace(training_metrics_path=Value(str(path)), training_output_dir=Value(str(path.parent)))


def test_live_client_chart_uses_full_history_ema_but_bounded_raw_rows_without_writes(tmp_path):
    path = tmp_path/'metrics.jsonl'
    rows = [payload(i, 10. if i <= 10 else 1.) for i in range(1, 501)]
    write(path, rows)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    app = owner(path)
    displayed = TrainingPageMixin._read_training_losses(app)
    assert len(displayed) == 240
    actual = _display_loss_trend(app, displayed)[-1]
    oracle = training_token_weighted_loss_trend([(p['step'], p['loss'], p['metrics']) for p in rows])[-1]
    assert actual == oracle
    assert actual[2] == 500
    assert actual[1] > 1.1  # first ten high values have not vanished at row 241
    assert training_token_weighted_loss_trend(displayed)[-1][1] == pytest.approx(1.)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_fresh_run_wait_does_not_draw_an_old_file_or_old_ema(tmp_path):
    path = tmp_path/'metrics.jsonl'
    write(path, [payload(100, 20., 10)])
    app = owner(path)
    assert TrainingPageMixin._read_training_losses(app)
    app.training_metrics_pending_fresh_run = True
    info = path.stat()
    app.training_metrics_launch_version = (info.st_size, info.st_mtime_ns)
    assert TrainingPageMixin._read_training_losses(app) == ()
    assert _display_loss_trend(app, ()) == ()
    write(path, [payload(1, 2., 5)])
    assert TrainingPageMixin._read_training_losses(app) == ((1, 2., {'supervised_token_count': 5}),)
    assert _display_loss_trend(app, ())[0] == (1, 2., 5)


def test_client_switching_log_files_does_not_mix_objectives_or_cumulative_tokens(tmp_path):
    first, second = tmp_path/'first.jsonl', tmp_path/'second.jsonl'
    write(first, [payload(1, 20., 100)])
    write(second, [payload(7, 2., 5)])
    app = owner(first)
    TrainingPageMixin._read_training_losses(app)
    app.training_metrics_path.value = str(second)
    rows = TrainingPageMixin._read_training_losses(app)
    assert _display_loss_trend(app, rows) == ((7, 2., 5),)


def test_querying_skipped_rows_for_status_does_not_apply_the_ema_twice(tmp_path):
    path = tmp_path/'metrics.jsonl'
    write(path, [payload(1, 2., 10), payload(2, 0., 0, loss_skipped=True)])
    app = owner(path)
    assert len(TrainingPageMixin._read_training_losses(app)) == 1
    points = _display_loss_trend(app, ())
    assert len(TrainingPageMixin._read_training_losses(app, include_skipped=True)) == 2
    assert _display_loss_trend(app, ()) == points == ((1, 2., 10),)
