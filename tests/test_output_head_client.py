"""Output-head indicators are pure metadata and never silently convert a model."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from guipilot.recorder.app import build_arg_parser
from guipilot.recorder.training_page import TrainingPageMixin
from guipilot.recorder.training_ui import (
    training_output_head_kind, training_output_head_metric_label, training_output_head_status,
)


def model(tmp_path, payload):
    path = tmp_path / 'model'
    path.mkdir()
    (path / 'config.json').write_text(json.dumps(payload), encoding='utf-8')
    return path


@pytest.mark.parametrize('payload,expected', [({}, 'partitioned'), ({'guipilot_training': {}}, 'partitioned'),
    ({'guipilot_training': {'version': 1}}, 'lora'),
    ({'guipilot_training': {'output_head': {'kind': 'lora'}}}, 'lora'),
    ({'guipilot_training': {'output_head': {'kind': 'partitioned'}}}, 'partitioned'),
    ({'guipilot_training': {'gui_config': {'output_head_kind': 'partitioned'}}}, 'partitioned')])
def test_fresh_and_explicit_or_legacy_saved_kind_match_config_contract(tmp_path, payload, expected):
    path = model(tmp_path, payload)
    before = (path / 'config.json').read_bytes()
    assert training_output_head_kind(path) == expected
    assert (path / 'config.json').read_bytes() == before


@pytest.mark.parametrize('payload', [
    {'guipilot_training': {'output_head': {'kind': 'all-rows'}}},
    {'guipilot_training': {'output_head': {'kind': None}}},
    {'guipilot_training': {'output_head': {'kind': 'partitioned'}, 'gui_config': {'output_head_kind': 'lora'}}},
    {'guipilot_training': {'output_head': 'partitioned'}}, {'guipilot_training': None}])
def test_unknown_or_conflicting_saved_kind_never_defaults_to_a_new_head(tmp_path, payload):
    with pytest.raises(ValueError):
        training_output_head_kind(model(tmp_path, payload))


@pytest.mark.parametrize('kind,enabled', [('partitioned', False), ('lora', True)])
def test_visible_rank_is_disabled_only_for_row_head_and_never_changes_compat_value(tmp_path, kind, enabled):
    path = model(tmp_path, {'guipilot_training': {'output_head': {'kind': kind}}})
    app = TrainingPageMixin()
    app.training_model_path = SimpleNamespace(get=lambda: str(path))
    app.training_head_lora_rank = SimpleNamespace(get=lambda: '16', set=Mock())
    app.training_output_head_policy_label = Mock()
    app.training_head_lora_rank_entry = SimpleNamespace(entry=Mock())
    app._refresh_training_output_head_policy()
    assert app.training_head_lora_rank_entry.entry.configure.call_args.kwargs['state'] == ('normal' if enabled else 'disabled')
    text = app.training_output_head_policy_label.configure.call_args.kwargs['text']
    assert ('新增词行全参' in text) if kind == 'partitioned' else ('保留旧产物' in text)
    app.training_head_lora_rank.set.assert_not_called()


def test_invalid_source_disables_rank_and_reports_no_silent_conversion(tmp_path):
    path = model(tmp_path, {'guipilot_training': {'output_head': {'kind': 'invalid'}}})
    app = TrainingPageMixin()
    app.training_model_path = SimpleNamespace(get=lambda: str(path))
    app.training_output_head_policy_label = Mock()
    app.training_head_lora_rank_entry = SimpleNamespace(entry=Mock())
    app._refresh_training_output_head_policy()
    assert app.training_head_lora_rank_entry.entry.configure.call_args.kwargs['state'] == 'disabled'
    assert '不会自动替换' in app.training_output_head_policy_label.configure.call_args.kwargs['text']


def test_metric_label_uses_actual_kind_and_does_not_reinterpret_old_logs():
    assert '新增输出词行全参' in training_output_head_metric_label({'output_head_kind': 'partitioned'})
    assert '旧LoRA' in training_output_head_metric_label({'output_head_kind': 'lora'})
    assert training_output_head_metric_label({}) == '旧日志未记录'
    assert '不生效' in training_output_head_status('partitioned')
    assert '自动替换' in training_output_head_status('lora')


@pytest.mark.parametrize('kind', [None, 'partitioned', 'lora'])
def test_status_adds_head_line_only_for_recorded_known_policy(kind):
    class Box:
        def configure(self, **_kwargs): pass
        def delete(self, *_args): pass
        def insert(self, _index, text): self.text = text
        def yview_moveto(self, _fraction): pass
    box = Box()
    app = SimpleNamespace(training_status_box=box,
        training_debug_profile=SimpleNamespace(get=lambda: False),
        training_profile_steps=SimpleNamespace(get=lambda: '6'), _read_training_metric_payloads=lambda: ())
    metrics = dict(cpu_optimizer_step=2, gradient_accumulation_position=4, gradient_accumulation_scale=4,
        resident_optimizer_step_applied=True, trainable_parameter_policy='role_lora_plus_full_vision_partitioned_input')
    if kind is not None:
        metrics['output_head_kind'] = kind
    TrainingPageMixin._update_training_status_box(app, (8, 1.2, metrics))
    assert box.text.splitlines()[:3] == ['训练参数策略：LoRA＋视觉全参＋新词嵌入',
                                       '训练微步：8', '累积：4/4；本步参数更新：是']
    assert ('输出头策略：' in box.text) is (kind is not None)


def test_desktop_head_rank_help_is_explicitly_legacy_only():
    parser = build_arg_parser()
    option = next(action for action in parser._actions if '--training-head-lora-rank' in action.option_strings)
    assert '旧saved' in option.help and '不生效' in option.help


def test_metadata_reader_import_and_resolution_never_import_models_or_torch(tmp_path):
    path = model(tmp_path, {'guipilot_training': {'output_head': {'kind': 'lora'}}})
    code = ('import sys; from guipilot.recorder.training_ui import training_output_head_kind; '
            'assert training_output_head_kind(sys.argv[1])=="lora"; '
            'assert "torch" not in sys.modules; assert "guipilot.models" not in sys.modules')
    result = subprocess.run([sys.executable, '-c', code, str(path)],
        cwd=Path(__file__).resolve().parents[1], env={**os.environ, 'CUDA_VISIBLE_DEVICES': '-1'},
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
