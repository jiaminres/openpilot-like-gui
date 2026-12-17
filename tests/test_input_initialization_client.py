"""Initialization indicators read metadata only, and never initialize weights."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from guipilot.recorder.training_page import TrainingPageMixin
from guipilot.recorder.training_ui import (
    training_input_initialization_kind, training_input_initialization_status,
)


def model(tmp_path, payload):
    path = tmp_path / 'model'
    path.mkdir()
    (path / 'config.json').write_text(json.dumps(payload), encoding='utf-8')
    return path


@pytest.mark.parametrize('saved,expected', [
    ({}, 'semantic_mean_norm_noise_v1'),
    ({'guipilot_training': {}}, 'semantic_mean_norm_noise_v1'),
    ({'guipilot_training': {'version': 1}}, 'qwen_normal'),
    ({'guipilot_training': {'input_embedding': {'initialization': {'kind': 'qwen_normal'}}}}, 'qwen_normal'),
    ({'guipilot_training': {'input_embedding': {'initialization_kind': 'semantic_mean_norm_noise_v1'}}},
     'semantic_mean_norm_noise_v1'),
    ({'guipilot_training': {'gui_config': {'input_embedding_initialization_kind': 'qwen_normal'}}}, 'qwen_normal'),
])
def test_fresh_and_legacy_saved_policy_is_read_without_mutation(tmp_path, saved, expected):
    path = model(tmp_path, saved)
    before = (path / 'config.json').read_bytes()
    assert training_input_initialization_kind(path) == expected
    assert (path / 'config.json').read_bytes() == before


@pytest.mark.parametrize('saved', [
    {'input_embedding': {'initialization': {'kind': 'unknown'}}},
    {'input_embedding': {'initialization': {}}},
    {'input_embedding': {'initialization': 'qwen_normal'}},
    {'input_embedding': {'initialization_kind': None}},
    {'input_embedding': {'initialization': {'kind': 'semantic_mean_norm_noise_v1'},
                         'initialization_kind': 'qwen_normal'}},
    {'input_embedding': {'initialization': {'kind': 'qwen_normal'}},
     'gui_config': {'input_embedding_initialization_kind': 'semantic_mean_norm_noise_v1'}},
])
def test_invalid_or_conflicting_metadata_rejects_without_silent_upgrade(tmp_path, saved):
    with pytest.raises(ValueError):
        training_input_initialization_kind(model(tmp_path, {'guipilot_training': saved}))


def test_label_explains_limited_scope_and_resume_does_not_reset(tmp_path):
    path = model(tmp_path, {})
    app = TrainingPageMixin()
    app.training_model_path = SimpleNamespace(get=lambda: str(path))
    app.training_input_initialization_label = Mock()
    app._refresh_training_input_initialization()
    text = app.training_input_initialization_label.configure.call_args.kwargs['text']
    assert '77键＋5鼠标' in text and '其余新增行' in text and '恢复不重置' in text
    assert '恢复已有数值' in training_input_initialization_status('qwen_normal')


def test_pure_metadata_import_does_not_import_torch(tmp_path):
    path = model(tmp_path, {})
    code = ('import sys; from guipilot.recorder.training_ui import training_input_initialization_kind; '
            'assert training_input_initialization_kind(sys.argv[1])=="semantic_mean_norm_noise_v1"; '
            'assert "torch" not in sys.modules; assert "guipilot.models" not in sys.modules')
    result = subprocess.run([sys.executable, '-c', code, str(path)],
        cwd=Path(__file__).resolve().parents[1], env={**os.environ, 'CUDA_VISIBLE_DEVICES': '-1'},
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
