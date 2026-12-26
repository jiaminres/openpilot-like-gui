"""Pure CPU/fake-UI tests: never attach to the user's running client."""
from copy import deepcopy
import math
from types import SimpleNamespace

import pytest

from guipilot.recorder.training_page import TrainingPageMixin
from guipilot.sample_contract import current_sample_contract
from guipilot.recorder.training_ui import (
    training_execution_progress_lines, training_phase_markers,
    training_streaming_status_summary_lines, training_token_weighted_loss_trend,
    training_window_loss_status_line,
)


class Value:
    def __init__(self, value=""):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class Harness(TrainingPageMixin):
    def start_training(self):
        self.launched = (self.training_model_path.get(), self.training_micro_batch_size.get(),
                         self.training_gradient_accumulation_steps.get())


def resume_harness(tmp_path):
    app = Harness()
    app._closing = False
    app.training_start_button = SimpleNamespace(configure=lambda **_kwargs: None)
    app.training_output_dir, app.training_model_path = Value(str(tmp_path)), Value("base")
    app.training_micro_batch_size, app.training_gradient_accumulation_steps = Value("4"), Value("16")
    app.training_max_resident_layers, app.training_pinned_frozen_parameter_gb = Value("1"), Value("8")
    app.training_max_context_tokens = Value("8192")
    app.training_lora_rank, app.training_head_lora_rank = Value("99"), Value("99")
    app.training_dense_mlp_lora_rank = Value("128")
    app.training_status_text = Value()
    return app


def test_continue_respects_visible_B_G_and_R_pin_but_restores_locked_data_and_shape(tmp_path):
    app = resume_harness(tmp_path)
    selected = SimpleNamespace(artifact_dir=tmp_path/"step-000000488", training_state={
        "micro_batch_size": 2, "gradient_accumulation_steps": 8,
        "max_context_tokens": 32768, "supervision_policy": "all", "lora_rank": 32,
        "lora_recipe": {"dense_mlp_rank": 32, "head_rank": 32}, "history_turn_sample_ratio": 1.,
        "progress_format": "sample_cursor", "sample_cursor": 976,
        "sample_contract": current_sample_contract(),
    })
    app._finish_training_resume_lookup(tmp_path.resolve(), selected, "")
    assert app.launched == (str(selected.artifact_dir.resolve()), "4", "16")
    assert app.training_max_resident_layers.get() == "1" and app.training_pinned_frozen_parameter_gb.get() == "8"
    assert app.training_max_context_tokens.get() == "32768"
    assert not hasattr(app, "training_supervision_policy")
    assert app.training_lora_rank.get() == "32" and app.training_head_lora_rank.get() == "32"
    assert app.training_dense_mlp_lora_rank.get() == "32"
    assert "当前B4/G16" in app.training_resume_plan_note and "数据/结构按检查点保持" in app.training_resume_plan_note
    assert "976" in app.training_resume_cursor_note and "下一样本" in app.training_resume_cursor_note
    assert app._training_continue_launch is True


def test_legacy_checkpoint_never_guesses_new_sample_cursor_from_saved_step_times_B(tmp_path):
    app = resume_harness(tmp_path)
    selected = SimpleNamespace(artifact_dir=tmp_path/"step-000000488", training_state={
        "global_step": 488, "micro_batch_size": 2, "gradient_accumulation_steps": 8,
        "sample_contract": current_sample_contract(),
    })
    app._finish_training_resume_lookup(tmp_path.resolve(), selected, "")
    assert app.launched[1:] == ("4", "16")
    assert "真实分批计划验证" in app.training_resume_cursor_note
    assert "1952" not in app.training_resume_cursor_note and "976" not in app.training_resume_cursor_note


def test_weighted_trend_uses_valid_tokens_not_mean_of_batch_means_and_is_causal():
    rows = ((488, 10., {"supervised_token_count": 1}),
            (489, 2., {"supervised_token_count": 9}),
            (490, 900., {"supervised_token_count": 0, "loss_skipped": True}))
    trend = training_token_weighted_loss_trend(rows, half_life_tokens=10)
    d, a1, a9 = 2**(-9/10), 1-2**(-1/10), 1-2**(-9/10)
    expected = (d*a1*10+a9*2)/(d*a1+a9)
    assert trend[0] == (488, 10., 1)
    assert trend[1] == pytest.approx((489, expected, 10))
    assert training_token_weighted_loss_trend(rows[:1], half_life_tokens=10)[0][1] == 10.


def test_weighted_trend_uses_constant_batch_density_without_a_hard_oldest_record_cut():
    rows = tuple((step, float(step), {"supervised_token_count": 6}) for step in (1, 2, 3, 4))
    trend = training_token_weighted_loss_trend(rows, half_life_tokens=10)
    d = math.pow(2, -.6)
    assert trend[-2] == pytest.approx((3, (d*d+2*d+3)/(d*d+d+1), 18))
    assert trend[-1] == pytest.approx((4, (d**3+2*d*d+3*d+4)/(d**3+d*d+d+1), 24))


@pytest.mark.parametrize("bad", [None, 0, -1, True, 1.5, float("nan"), float("inf"), "invalid"])
def test_missing_or_invalid_token_count_never_gets_fictitious_unit_weight(bad):
    assert training_token_weighted_loss_trend(((1, 4., {"supervised_token_count": bad}),)) == ()


def test_explicit_loss_token_sum_and_run_boundaries_are_respected_without_mutation():
    rows = [(1, 9., {"supervised_token_count": 2, "loss_token_sum": 8., "training_run_id": "same"}),
            (2, 1., {"supervised_token_count": 2, "training_run_id": "different"})]
    original = deepcopy(rows)
    assert training_token_weighted_loss_trend(rows) == ((1, 4., 2), (2, 1., 2))
    assert rows == original
    for invalid in (True, 0, -1, 1.5):
        with pytest.raises(ValueError):
            training_token_weighted_loss_trend(rows, half_life_tokens=invalid)


def test_window_loss_is_token_weighted_and_reports_unsupervised_or_missing_metrics():
    assert training_window_loss_status_line(dict(window_loss_token_sum=28., window_supervised_token_count=10)) == "窗口损失：2.8000（10有效词元）"
    assert "无有效监督词元" in training_window_loss_status_line(dict(window_loss_token_sum=0., window_supervised_token_count=0))
    assert "缺少词元加权记录" in training_window_loss_status_line(dict(window_loss=2.8))


def metrics(**extra):
    return dict(progress_format="sample_cursor", sample_cursor=1008, epoch_sample_count=15276,
                completed_epochs=0, epoch_sample_cursor=1008, configured_micro_batch_size=4,
                batch_size=2, gradient_accumulation_steps=16, optimizer_step=58,
                phase_id="phase-2", phase_start_global_step=488, phase_start_sample_cursor=976,
                **extra)


def test_counters_and_ten_summary_rows_distinguish_microsteps_samples_and_Adam():
    data = metrics()
    lines = training_execution_progress_lines(data, step=496)
    assert lines == ("累计微步：496；Adam更新：58", "本次 B=4 / G=16；实际批量=2",
                     "已消费样本：1008（每轮15276）")
    summary = training_streaming_status_summary_lines(data, step=496)
    assert len(summary) == 10
    assert summary[0] == lines[0] and summary[2] == lines[2]
    assert "B=4 / G=16" in summary[1]
    assert "窗口损失" in summary[7]


def test_phase_markers_use_explicit_config_not_short_tail_actual_batch():
    rows = ((488, 2., dict(batch_size=2, gradient_accumulation_steps=8)),
            (489, 1.9, metrics()), (490, 1.8, dict(metrics(), batch_size=1)),
            (497, 1.7, dict(metrics(), configured_micro_batch_size=8, phase_start_global_step=496)))
    assert training_phase_markers(rows) == ((489, "B4/G16"), (497, "B8/G16"))


def test_progress_summary_and_fraction_do_not_divide_old_steps_by_new_batch_plan():
    data = dict(metrics(), target_steps=620, sequence_position_ms=120000)
    app = SimpleNamespace(_training_target_epochs_int=lambda: 1,
                          _training_planned_steps_per_epoch=lambda _summary: pytest.fail("new cursor must not use legacy step plan"))
    value = TrainingPageMixin._training_progress_summary(app, (496, 2.8, data), SimpleNamespace(total_duration_ms=0))
    assert "轮次：0 / 1" in value and "累计微步：496 / 620" in value
    assert "已消费样本：1008" in value and "Adam更新：58" in value and "B4/G16" in value
    assert TrainingPageMixin._training_timeline_fraction(app, (496, 2.8, data), None) == pytest.approx(1008/15276)
    completed = dict(data, sample_cursor=15276, epoch_sample_cursor=0, completed_epochs=1)
    assert TrainingPageMixin._training_timeline_fraction(app, (496, 2.8, completed), None) == 1.
    missing = dict(data, epoch_sample_cursor=None, epoch_steps=1, epoch_position=1)
    assert TrainingPageMixin._training_timeline_fraction(app, (496, 2.8, missing), None) == 0.


def test_chart_keeps_true_step_labels_on_effective_axis_and_B_G_phase_markers():
    class Canvas:
        def __init__(self): self.lines, self.text = [], []
        def winfo_width(self): return 520
        def winfo_height(self): return 250
        def delete(self, *_args): pass
        def create_text(self, *xy, **kwargs): self.text.append((xy, kwargs))
        def create_oval(self, *_args, **_kwargs): pass
        def create_line(self, *xy, **kwargs): self.lines.append((xy, kwargs))
    rows = ((488, 3., {"supervised_token_count": 10}),
            (489, 1., dict(metrics(), supervised_token_count=30)),
            (497, 2., dict(metrics(), configured_micro_batch_size=8, phase_start_global_step=496,
                           supervised_token_count=20)))
    canvas = Canvas()
    app = SimpleNamespace(training_loss_canvas=canvas, _read_training_losses=lambda: rows,
                          _update_training_loss_table=lambda _rows: None)
    TrainingPageMixin.render_training_loss_canvas(app)
    raw = [xy for xy, options in canvas.lines if options.get("fill") == "#2378D4"]
    assert len(raw) == 2
    assert raw[1][2]-raw[1][0] == pytest.approx(raw[0][2]-raw[0][0])
    assert len([1 for _xy, options in canvas.lines if options.get("fill") == "#2F9461"]) == 2
    labels = [options.get("text") for _xy, options in canvas.text]
    assert "B4/G16" in labels and "B8/G16" in labels and "未加权CE EMA · 2048" in labels
    assert "步数 488" in labels and "最新 497" in labels
