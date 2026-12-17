import ast
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from guipilot.capture import recording_output_lock, RecordingDirectoryLockedError
from guipilot.recorder.training_page import TrainingPageMixin
from guipilot.sample_contract import current_sample_contract
import guipilot.recorder.training_page as training_page
from guipilot.recorder.training_ui import (
    build_production_training_command, training_sequence_summary_cache_key,
    training_accumulation_status_line, training_parameter_policy_label,
)
from guipilot.training import cli
from guipilot.training import production_checkpoint as checkpoints
from guipilot.training.metrics import TrainingMetricsRecord


class Value:
    def __init__(self, value=''):
        self.value = value
    def get(self):
        return self.value
    def set(self, value):
        self.value = value


def metadata(root, step, **state_overrides):
    state = dict(training_run_id='one-run', dataset_fingerprint='one-data',
                 lora_recipe={'attention_rank': 32, 'head_rank': 32},
                 epoch_steps_at_save=1000, micro_batch_size=1, max_context_tokens=8192,
                 supervision_policy='all', history_turn_sample_ratio=1., gradient_accumulation_steps=1)
    state.update(state_overrides)
    return SimpleNamespace(artifact_dir=root/f'step-{step:09d}', artifact_type=checkpoints.FULL_STEP_CHECKPOINT,
                           global_step=step, completed_epochs=0, training_state=state)


def fake_checkpoint_directory(monkeypatch, root, candidates):
    for candidate in candidates:
        candidate.artifact_dir.mkdir(parents=True)
        (candidate.artifact_dir/'guipilot_production_manifest.json').write_text('{}')
    index = {item.artifact_dir: item for item in candidates}
    monkeypatch.setattr(checkpoints, 'load_production_checkpoint_manifest', lambda path: index[Path(path)])
    monkeypatch.setattr(checkpoints, 'is_production_checkpoint_metadata_verified', lambda item: True)


def test_base_run_cannot_overwrite_output_with_existing_checkpoint(tmp_path, monkeypatch):
    fake_checkpoint_directory(monkeypatch, tmp_path, [metadata(tmp_path, 100)])
    with pytest.raises(RuntimeError, match='已有训练检查点'):
        checkpoints.validate_training_output_run(tmp_path, resume=None)


def test_incomplete_published_checkpoint_is_not_treated_as_empty_output(tmp_path):
    incomplete = tmp_path/'step-000000001'
    incomplete.mkdir()
    marker = incomplete/'model.safetensors'
    marker.write_bytes(b'preserve')
    with pytest.raises(RuntimeError, match='不完整检查点'):
        checkpoints.validate_training_output_run(tmp_path, resume=None)
    assert marker.read_bytes() == b'preserve'


@pytest.mark.parametrize('changed', ({'dataset_fingerprint': 'other'}, {'lora_recipe': {'attention_rank': 8}},
                                     {'training_run_id': 'other-run'}))
def test_prune_retains_other_run_data_and_recipe(tmp_path, monkeypatch, changed):
    keep = metadata(tmp_path, 100)
    other = metadata(tmp_path, 2, **changed)
    fake_checkpoint_directory(monkeypatch, tmp_path, [keep, other])
    removed = []
    monkeypatch.setattr(checkpoints.shutil, 'rmtree', lambda p: removed.append(p))
    assert checkpoints.prune_previous_verified_step_checkpoints(tmp_path, keep=keep) == ()
    assert removed == []
    with pytest.raises(RuntimeError, match='其它运行'):
        checkpoints.validate_training_output_run(tmp_path, resume=keep)


def test_prune_cannot_remove_higher_progress_and_output_rejects_old_resume(tmp_path, monkeypatch):
    keep = metadata(tmp_path, 2)
    later = metadata(tmp_path, 100)
    fake_checkpoint_directory(monkeypatch, tmp_path, [keep, later])
    removed = []
    monkeypatch.setattr(checkpoints.shutil, 'rmtree', lambda p: removed.append(p))
    assert checkpoints.prune_previous_verified_step_checkpoints(tmp_path, keep=keep) == ()
    assert removed == []
    with pytest.raises(RuntimeError, match='更高进度'):
        checkpoints.validate_training_output_run(tmp_path, resume=keep)


def test_only_verified_lower_progress_same_run_is_prunable(tmp_path, monkeypatch):
    keep, older = metadata(tmp_path, 100), metadata(tmp_path, 2)
    fake_checkpoint_directory(monkeypatch, tmp_path, [keep, older])
    removed = []
    monkeypatch.setattr(checkpoints.shutil, 'rmtree', lambda p: removed.append(p))
    assert checkpoints.prune_previous_verified_step_checkpoints(tmp_path, keep=keep) == (older.artifact_dir.resolve(),)
    assert removed == [older.artifact_dir.resolve()]
    checkpoints.validate_training_output_run(tmp_path, resume=keep)


def test_training_source_lock_covers_lazy_read_lifetime(tmp_path):
    source = tmp_path/'source'
    source.mkdir()
    with cli._training_source_locks((source, source)):
        with pytest.raises(RecordingDirectoryLockedError):
            with recording_output_lock(source):
                raise AssertionError('simultaneous writer must not acquire source')
    with recording_output_lock(source):
        pass


def test_cli_rejects_incomplete_download_before_loading_model(tmp_path):
    (tmp_path/'guipilot_download_receipt.json').write_text(json.dumps({'status': 'downloading'}))
    args = cli.build_arg_parser().parse_args(['--dry-run', '--model-path', str(tmp_path)])
    with pytest.raises(ValueError, match='下载尚未完成'):
        cli.config_from_args(args)


@pytest.mark.parametrize('loss', (float('nan'), float('inf'), -float('inf')))
def test_nonfinite_loss_cannot_be_written_or_drawn(loss):
    with pytest.raises(ValueError, match='有限数值'):
        TrainingMetricsRecord(run='test', step=1, loss=loss, metrics={}).to_json_dict()
    fake = SimpleNamespace(_read_training_metric_payloads=lambda **kwargs: (
        {'step': 1, 'loss': loss}, {'step': 2, 'loss': 1.25}))
    assert TrainingPageMixin._read_training_losses(fake) == ((2, 1.25, {}),)
    assert '非有限' in fake.training_metric_warning


def test_poll_chain_survives_one_bad_draw():
    scheduled = []
    def fail():
        raise RuntimeError('broken metric')
    fake = SimpleNamespace(training_metrics_poll_after_id=None, training_process=object(),
                           training_worker_thread=object(), _closing=False, current_page='training',
                           render_training_loss_canvas=fail, training_status_text=Value(),
                           root=SimpleNamespace(after=lambda delay, callback: scheduled.append(delay) or 'next'))
    fake._poll_training_metrics = lambda: None
    TrainingPageMixin._poll_training_metrics(fake)
    assert scheduled == [1000]
    assert fake.training_metrics_poll_after_id == 'next'
    assert '稍后重试' in fake.training_status_text.get()


def test_user_stop_status_preserves_latest_complete_checkpoint_semantics():
    app = SimpleNamespace(
        training_process=object(), training_worker_thread=object(), training_stop_requested=True,
        training_start_button=SimpleNamespace(configure=lambda **_kwargs: None),
        _reset_training_control_buttons=lambda: None, _stop_training_metrics_poll=lambda: None,
        _update_training_status_output=lambda _lines: None, training_status_text=Value(), status=Value(),
    )
    TrainingPageMixin._training_subprocess_finished(app, -15, ())
    assert app.training_status_text.get() == '训练已停止；可从最近完整检查点继续，未保存进度不保留'
    assert app.status.get() == '训练已停止'
    assert app.training_process is None and app.training_worker_thread is None


def test_events_change_invalidates_training_summary(tmp_path):
    (tmp_path/'events.jsonl').write_text('first')
    old = training_sequence_summary_cache_key((tmp_path,))
    (tmp_path/'events.jsonl').write_text('changed events')
    assert old != training_sequence_summary_cache_key((tmp_path,))


def test_fresh_run_never_displays_unchanged_old_metrics(tmp_path):
    path = tmp_path/'metrics.jsonl'
    path.write_text(json.dumps({'step': 100, 'loss': 2.0})+'\n')
    stat = path.stat()
    fake = SimpleNamespace(training_metrics_path=Value(str(path)), training_output_dir=Value(str(tmp_path)),
                           training_metrics_pending_fresh_run=True,
                           training_metrics_launch_version=(stat.st_size, stat.st_mtime_ns),
                           training_metrics_cache_key=None, training_metrics_cache=())
    assert TrainingPageMixin._read_training_metric_payloads(fake) == ()
    path.write_text(json.dumps({'step': 1, 'loss': 0.25})+'\n')
    records = TrainingPageMixin._read_training_metric_payloads(fake)
    assert [r['step'] for r in records] == [1]


def test_resume_callback_selects_artifact_instead_of_base_model(tmp_path):
    class Harness(TrainingPageMixin):
        def start_training(self):
            self.launched = self.training_model_path.get()
    harness = Harness()
    harness._closing = False
    harness.training_start_button = SimpleNamespace(configure=lambda **kwargs: None)
    harness.training_output_dir = Value(str(tmp_path))
    harness.training_model_path = Value('base')
    harness.training_micro_batch_size = Value('9')
    harness.training_status_text = Value()
    harness.training_head_lora_rank = Value('99')
    selected = SimpleNamespace(artifact_dir=tmp_path/'step-000000123',
                               training_state={'micro_batch_size': 2, 'lora_recipe': {'head_rank': 16},
                                               'sample_contract': current_sample_contract(),
                                               'history_turn_sample_ratio': .5})
    harness._finish_training_resume_lookup(tmp_path.resolve(), selected, '')
    assert harness.launched == str(selected.artifact_dir.resolve())
    assert harness.training_micro_batch_size.get() == '9'  # Continue uses the visible B, not the saved B.
    assert harness.training_head_lora_rank.get() == '16'
    assert not hasattr(harness, 'training_resume_history_ratio')


def test_fresh_preview_labels_samples_not_exact_batch_steps():
    fake = SimpleNamespace(_training_target_epochs_int=lambda: 1, training_max_steps=Value('2'))
    summary = SimpleNamespace(turn_count=150, decision_sample_count=100)
    value = TrainingPageMixin._training_progress_summary(fake, None, summary)
    assert '候选样本：100' in value
    assert '最多 2 步' in value
    assert '总步数' not in value


def test_current_run_data_source_is_frozen_while_form_changes(tmp_path):
    original = tmp_path/'source'
    fake = SimpleNamespace(training_process=object(), active_training_session_dirs=(original,),
                           training_session_dirs=Value('edited'))
    assert TrainingPageMixin._training_session_dir_list(fake) == [original]


def test_output_field_change_switches_metric_preview_but_not_active_run(tmp_path):
    fake = SimpleNamespace(training_process=None, training_output_dir=Value(str(tmp_path)),
                           training_metrics_path=Value('old'), _closing=False, current_page='review')
    TrainingPageMixin._on_training_output_directory_changed(fake)
    assert fake.training_metrics_path.get() == str(tmp_path/'qwen-production-session-metrics.jsonl')
    fake.training_process = object()
    fake.training_output_dir.set(str(tmp_path/'next'))
    TrainingPageMixin._on_training_output_directory_changed(fake)
    assert fake.training_metrics_path.get() == str(tmp_path/'qwen-production-session-metrics.jsonl')


def test_loss_chart_uses_effective_record_spacing_while_retaining_real_step_labels():
    class Canvas:
        def __init__(self):
            self.lines = []
        def winfo_width(self): return 500
        def winfo_height(self): return 300
        def delete(self, *_args): pass
        def create_text(self, *_args, **_kwargs): pass
        def create_oval(self, *_args, **_kwargs): pass
        def create_line(self, *coords, **kwargs):
            if kwargs.get('fill') == '#2378D4':
                self.lines.append(coords)
    canvas = Canvas()
    fake = SimpleNamespace(training_loss_canvas=canvas,
                           _read_training_losses=lambda: ((1, 3., {}), (100, 2., {}), (101, 1., {})),
                           _update_training_loss_table=lambda rows: None)
    TrainingPageMixin.render_training_loss_canvas(fake)
    assert len(canvas.lines) == 2
    first_span = canvas.lines[0][2] - canvas.lines[0][0]
    second_span = canvas.lines[1][2] - canvas.lines[1][0]
    assert first_span == pytest.approx(second_span)


def test_memory_chart_labels_do_not_overlap_previous_bar():
    from guipilot.recorder.training_resources import ResourceUsage

    class Canvas:
        def __init__(self):
            self.labels, self.rectangles = [], []
            self.height = 128
        def winfo_width(self): return 360
        def winfo_height(self): return self.height
        def cget(self, _name): return self.height
        def configure(self, **kwargs): self.height = kwargs.get('height', self.height)
        def delete(self, *_args): pass
        def create_text(self, *coords, **kwargs):
            self.labels.append((coords, kwargs))
        def create_rectangle(self, *coords, **kwargs):
            self.rectangles.append(coords)
    canvas = Canvas()
    fake = SimpleNamespace(training_memory_canvas=canvas,
        _training_resource_usage=(ResourceUsage('GPU 显存', 12, 32),
                                  ResourceUsage('物理内存', 16, 64),
                                  ResourceUsage('系统提交', 19, 200)))
    TrainingPageMixin.render_training_memory_canvas(fake)
    assert len(canvas.labels) == 6
    for index, (coords, kwargs) in enumerate(canvas.labels[::2]):
        assert kwargs['anchor'] == 'nw'
        if index:
            assert coords[1] >= canvas.rectangles[(index-1)*2][3] + 8
    assert max(row[3] for row in canvas.rectangles) < canvas.winfo_height()


def test_loss_chart_includes_numeric_vertical_ticks():
    class Canvas:
        def __init__(self): self.labels = []
        def winfo_width(self): return 500
        def winfo_height(self): return 300
        def delete(self, *_args): pass
        def create_text(self, *_args, **kwargs): self.labels.append(kwargs.get('text'))
        def create_oval(self, *_args, **_kwargs): pass
        def create_line(self, *_args, **_kwargs): pass
    canvas = Canvas()
    fake = SimpleNamespace(training_loss_canvas=canvas,
        _read_training_losses=lambda: ((1, 3., {}), (2, 1., {})),
        _update_training_loss_table=lambda rows: None)
    TrainingPageMixin.render_training_loss_canvas(fake)
    assert {'3', '2.5', '2', '1.5', '1'} <= set(canvas.labels)


def test_training_refuses_active_recording_of_selected_source(tmp_path):
    fake = SimpleNamespace(_training_session_dir_list=lambda: [tmp_path.resolve()],
                           training_output_dir=Value(str(tmp_path/'out')),
                           recording_process=SimpleNamespace(poll=lambda: None),
                           active_recording_output_dir=tmp_path)
    with pytest.raises(RuntimeError, match='正在录制'):
        TrainingPageMixin._training_command(fake)


def test_training_refuses_active_execution(tmp_path):
    fake = SimpleNamespace(_training_session_dir_list=lambda: [tmp_path],
                           execution_process=SimpleNamespace(poll=lambda: None))
    with pytest.raises(RuntimeError, match='执行任务'):
        TrainingPageMixin._training_command(fake)


def test_relative_gui_training_paths_are_explicit_absolute_arguments():
    argv, metrics = build_production_training_command(session_dirs=(Path('data'),), model_path='model',
        output_dir=Path('run'), target_epochs='1', max_context_tokens='8192', max_resident_layers='4',
        pinned_frozen_parameter_gb='0', micro_batch_size='1',
        full_save_interval_steps='0', learning_rate='1e-5', max_steps='2')
    for option in ('--model-path', '--output-dir', '--session-dir', '--metrics-jsonl'):
        assert Path(argv[argv.index(option)+1]).is_absolute()
    assert metrics.is_absolute()


def test_invalid_gui_numeric_config_is_deferred_to_async_preflight(tmp_path):
    from guipilot.config_defaults import TRAINING_DEFAULTS
    class Harness(TrainingPageMixin):
        pass
    app = Harness()
    for name in TRAINING_DEFAULTS.__dataclass_fields__:
        setattr(app, 'training_'+name, Value(getattr(TRAINING_DEFAULTS, name)))
    app.training_process = None
    app.training_session_dirs = Value(str(tmp_path/'source'))
    app.training_model_path = Value(str(tmp_path/'model'))
    app.training_output_dir = Value(str(tmp_path/'output'))
    app.training_metrics_path = Value('')
    app.training_learning_rate = Value('not-a-number')
    argv = app._training_command()
    assert argv[argv.index('--learning-rate') + 1] == 'not-a-number'
    assert not (tmp_path/'output').exists()  # No GUI importCLI or output write.


def test_training_dialogs_bind_parent_to_client_root(tmp_path, monkeypatch):
    # All seven paths must remain explicitly owned by the client, including
    # rare stop/log-reader failures that must not produce desktop-owned modals.
    tree = ast.parse(inspect.getsource(TrainingPageMixin))
    dialogs = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
               and isinstance(node.func, ast.Attribute)
               and isinstance(node.func.value, ast.Name) and node.func.value.id == 'messagebox'
               and node.func.attr in ('showerror', 'showwarning')]
    assert len(dialogs) == 7
    for dialog in dialogs:
        parent = next(keyword.value for keyword in dialog.keywords if keyword.arg == 'parent')
        assert isinstance(parent, ast.Attribute) and parent.attr == 'root'
        assert isinstance(parent.value, ast.Name) and parent.value.id == 'self'
    calls = []
    def strict_error(title, message, *, parent):
        calls.append((title, message, parent))
    monkeypatch.setattr(training_page.messagebox, 'showerror', strict_error)
    class Harness(TrainingPageMixin):
        pass
    app = Harness()
    app.root = object()
    app._closing = False
    app.training_start_button = SimpleNamespace(configure=lambda **kwargs: None)
    app.training_status_text = Value()
    app._finish_training_resume_lookup(tmp_path, None, 'no checkpoint')
    assert calls == [('无法继续训练', 'no checkpoint', app.root)]


def test_training_child_forces_utf8_on_both_sides_of_pipe(tmp_path, monkeypatch):
    captured = {}

    def record_popen(*args, **kwargs):
        captured.update(kwargs)
        raise OSError('prevent actual training launch')

    monkeypatch.setenv('PYTHONIOENCODING', 'gbk')
    monkeypatch.setenv('PYTHONUTF8', '0')
    app = SimpleNamespace(
        training_process=None, training_stop_thread=None,
        training_output_dir=Value(str(tmp_path)), training_metrics_path=Value(str(tmp_path/'metrics.jsonl')),
        training_status_text=Value(), status=Value(),
    )
    with monkeypatch.context() as local:
        local.setattr(training_page.subprocess, 'Popen', record_popen)
        TrainingPageMixin._run_training_subprocess(app, ['python', '--model-path', str(tmp_path/'base')], 'start')
    assert captured['encoding'] == 'utf-8'
    assert captured['env']['PYTHONIOENCODING'] == 'utf-8'
    assert captured['env']['PYTHONUTF8'] == '1'
    assert os.environ['PYTHONIOENCODING'] == 'gbk'  # no global environment mutation
    result = subprocess.run(
        [sys.executable, '-c', "import sys; print('训练中文输出'); print('中文标准错误', file=sys.stderr)"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8',
        errors='strict', env=captured['env'], check=True,
    )
    assert '训练中文输出' in result.stdout
    assert '中文标准错误' in result.stdout
    assert '\ufffd' not in result.stdout


def test_training_recent_output_scrolls_to_newest_line():
    class Box:
        def __init__(self):
            self.calls = []
        def configure(self, **kwargs):
            self.calls.append(('configure', kwargs))
        def delete(self, *args):
            self.calls.append(('delete', args))
        def insert(self, *args):
            self.calls.append(('insert', args))
        def see(self, index):
            self.calls.append(('see', index))

    box = Box()
    app = SimpleNamespace(
        _training_status_from_output_lines=lambda _lines: None,
        training_output_box=box, _closing=True,
    )
    lines = tuple(f'line-{index}' for index in range(12))
    TrainingPageMixin._update_training_status_output(app, lines)
    assert ('insert', ('1.0', '\n'.join(lines))) in box.calls
    assert box.calls[-2:] == [('see', 'end'), ('configure', {'state': 'disabled'})]


def test_training_accumulation_status_uses_actual_tail_window_and_known_update_only():
    line = training_accumulation_status_line({
        'gradient_accumulation_position': 2, 'gradient_accumulation_scale': 2,
        'gradient_accumulation_steps': 4, 'resident_optimizer_step_applied': False,
    })
    assert line == '累积：2/2；本步参数更新：否'
    assert training_accumulation_status_line({}) == '累积：-/-；本步参数更新：-'
    assert training_accumulation_status_line({'resident_optimizer_step_applied': True}).endswith('更新：是')
    assert training_parameter_policy_label('role_lora_plus_full_vision_partitioned_input') == 'LoRA＋视觉全参＋新词嵌入'
    assert training_parameter_policy_label('future_policy') == 'future_policy'


def test_training_status_distinguishes_microstep_from_optimizer_step():
    class Box:
        def configure(self, **_kwargs): pass
        def delete(self, *_args): pass
        def insert(self, _index, text): self.text = text
        def yview_moveto(self, _fraction): pass
    box = Box()
    app = SimpleNamespace(
        training_status_box=box, training_debug_profile=Value(False), training_profile_steps=Value('8'),
        _read_training_metric_payloads=lambda: (),
    )
    TrainingPageMixin._update_training_status_box(app, (8, 1.2, {
        'cpu_optimizer_step': 2, 'gradient_accumulation_position': 4, 'gradient_accumulation_scale': 4,
        'resident_optimizer_step_applied': True,
        'trainable_parameter_policy': 'role_lora_plus_full_vision_partitioned_input',
    }))
    assert box.text.splitlines()[:3] == [
        '训练参数策略：LoRA＋视觉全参＋新词嵌入', '训练微步：8', '累积：4/4；本步参数更新：是',
    ]
    assert '训练微步：2' not in box.text


def test_streaming_status_keeps_timing_and_artifacts_before_scrollable_profile_details():
    class Box:
        def configure(self, **_kwargs): pass
        def delete(self, *_args): pass
        def insert(self, _index, text): self.text = text
        def yview_moveto(self, _fraction): pass

    box = Box()
    app = SimpleNamespace(
        training_status_box=box, training_debug_profile=Value(True), training_profile_steps=Value('8'),
        training_latest_full_save_text='步数=100 轮次=0 轮内步数=100 校验=true',
        _read_training_metric_payloads=lambda: (),
    )
    metrics = dict(
        cache_backend='cpu_authoritative_layer_streaming', max_resident_layers=2, batch_size=2,
        logical_input_tokens_max=5120, seq_len=824, step_seconds=25, train_step_seconds=24,
        checkpoint_path=r'D:\a\very\long\output\step-000000100',
        checkpoint_activation_storage='cpu', cuda_allocated_bytes=2*1024**3,
        cuda_reserved_bytes=3*1024**3,
        profile={'stage_seconds': {f'train_step.layers.long_stage_{index}': index for index in range(8)}},
    )
    TrainingPageMixin._update_training_status_box(app, (104, 1.2, metrics))
    visible = box.text.splitlines()[:10]
    assert visible[2] == '完整序列/本步后缀：5120 / 824 词元'
    assert visible[3].startswith('GPU数值/梯度：') and visible[4].startswith('CPU数值/反馈：')
    assert visible[5] == '本步流程(不含保存)：25.00s 训练=24.00s'
    assert visible[7] == '最近检查点：step-000000100'
    assert visible[8] == '最近完整保存：第100步 校验=true'
    details = '\n'.join(box.text.splitlines()[10:])
    assert metrics['checkpoint_path'] in details
    assert 'train_step.layers.long_stage_7' in details
    assert '训练参数策略：' in details and '调试计时配置：' in details
    assert '检查点段输入：CPU普通可分页' in details
    assert 'GPU allocated / active / reserved：2.000 / - / 3.000 GiB' in details
    assert '窗末idle trim预留：-' in details
    assert 'CPU底稿步末数值/反馈：' in details and '张量容量，非RSS' in details
    assert '入口快照，非峰值' in details
    assert not any('检查点段输入' in line or 'GPU allocated' in line for line in visible)


def test_training_display_traces_refresh_max_step_preview_without_rescanning_data():
    class TracedValue(Value):
        def __init__(self, value):
            super().__init__(value)
            self.callbacks = []
        def trace_add(self, mode, callback):
            assert mode == 'write'
            self.callbacks.append(callback)
        def set(self, value):
            super().set(value)
            for callback in self.callbacks:
                callback('field', '', 'write')
    class Harness(TrainingPageMixin):
        pass
    app = Harness()
    app._closing = False
    app.current_page = 'training'
    app.training_process = None
    app.training_max_steps = TracedValue('2')
    app.training_debug_profile = TracedValue(False)
    app.training_profile_steps = TracedValue('3')
    app.training_progress_text = Value()
    app.training_summary_cache = SimpleNamespace(turn_count=150, decision_sample_count=100)
    app.training_summary_cache_key = ('unchanged',)
    app.training_page_render_after_id = None
    app._latest_training_metric = lambda: None
    app._training_target_epochs_int = lambda: 1
    app._training_sequence_summary = lambda: pytest.fail('display edits must not rescan recording')
    renders, status_updates = [], []
    app.root = SimpleNamespace(after_idle=lambda callback: renders.append(callback) or 'queued')
    app._update_training_status_box = lambda latest: status_updates.append(latest)
    app._bind_training_display_config_traces()

    app.training_max_steps.set('8')
    assert '本次最多 8 步' in app.training_progress_text.get()
    assert '候选样本：100' in app.training_progress_text.get()
    app.training_max_steps.set('12')
    assert len(renders) == 1  # coalesce pending redraws
    assert app.training_summary_cache_key == ('unchanged',)
    app.training_debug_profile.set(True)
    app.training_profile_steps.set('8')
    assert status_updates == [None, None]
    assert len(renders) == 1  # profile-only edits update status, not data/timeline
    app.training_process = object()
    previous = app.training_progress_text.get()
    app.training_max_steps.set('80')
    assert app.training_progress_text.get() == previous  # active plan is not changed by editing draft fields
