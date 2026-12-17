"""The architecture migration may omit one proved table, never other weights."""
from dataclasses import asdict
import json

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from guipilot.inference.runtime_models import _load_runtime_resident_parameters
from guipilot.models.openpilot_like_vision import VisualMemoryBridge, VisualMemoryBridgeConfig
from guipilot.training.history_position_migration import FRAME_INDEX_PARAMETER
from guipilot.training.non_backbone import load_qwen_resident_parameters


class TinyHistoryModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.memory_encoder = nn.Linear(4, 4)
        self.memory_bridge = VisualMemoryBridge(VisualMemoryBridgeConfig(
            memory_hidden_dim=4, qwen_hidden_dim=4, bridge_hidden_dim=6))


def write_source(root, model, *, legacy=True, omitted=()):
    expected = {name: value.detach().clone() for name, value in model.state_dict().items()}
    weights = {name: value for name, value in expected.items() if name not in omitted}
    bridge = asdict(model.memory_bridge.config)
    if legacy:
        del bridge['history_position_encoding']
        bridge['max_memory_slots'] = 8
        weights[FRAME_INDEX_PARAMETER] = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    config = dict(model_type='qwen3_5', text_config=dict(hidden_size=4),
                  guipilot_training=dict(version=1, gui_config=dict(bridge=bridge)))
    (root/'config.json').write_text(json.dumps(config), encoding='utf-8')
    save_file(weights, root/'model.safetensors')
    (root/'model.safetensors.index.json').write_text(json.dumps(dict(
        metadata={}, weight_map={name: 'model.safetensors' for name in weights})), encoding='utf-8')
    moments = {f'{kind}.{name}': torch.zeros_like(value, dtype=torch.float32)
               for kind in ('exp_avg', 'exp_avg_sq') for name, value in weights.items()}
    save_file(moments, root/'optimizer.safetensors')
    (root/'optimizer.safetensors.index.json').write_text(json.dumps(dict(
        metadata=dict(optimizer_format='guipilot.cpu_adamw_resident_non_backbone',
                      optimizer_version=1, optimizer_step=1),
        weight_map={name: 'optimizer.safetensors' for name in moments})), encoding='utf-8')
    (root/'guipilot_production_manifest.json').write_text(json.dumps(dict(
        format='guipilot.production_training_artifact', verified=True, full_weight_coverage=True,
        global_step=1, training_state=dict(global_step=1, optimizer_step=1, sample_cursor=20,
            optimizer_state_location='optimizer.safetensors.index.json'))), encoding='utf-8')
    return expected


@pytest.mark.parametrize('runtime_entry', [False, True])
def test_legacy_frame_table_is_explicitly_omitted_but_every_remaining_value_restored(tmp_path, runtime_entry):
    model = TinyHistoryModel()
    expected = write_source(tmp_path, model)
    source_config = (tmp_path/'config.json').read_bytes()
    with torch.no_grad():
        for value in model.parameters():
            value.zero_()
    if runtime_entry:
        result = _load_runtime_resident_parameters(model, model_path=tmp_path,
            device=torch.device('cpu'), dtype=torch.float32)
    else:
        result = load_qwen_resident_parameters(model, model_path=tmp_path, device='cpu', dtype=torch.float32)
    assert result.locally_initialized_parameter_names == ()
    assert FRAME_INDEX_PARAMETER not in result.store.names
    assert result.history_position_migration_receipt['removed_model_parameters'] == [FRAME_INDEX_PARAMETER]
    assert set(result.store.names) == set(expected)
    assert (tmp_path/'config.json').read_bytes() == source_config
    for name, value in model.state_dict().items():
        assert torch.equal(value, expected[name]), name
    assert all('frame_index_embedding' not in name for name, _ in model.named_parameters())


def test_new_canonical_source_needs_no_omission_receipt(tmp_path):
    model = TinyHistoryModel()
    expected = write_source(tmp_path, model, legacy=False)
    result = load_qwen_resident_parameters(model, model_path=tmp_path, device='cpu', dtype=torch.float32)
    assert result.history_position_migration_receipt is None
    assert set(result.store.names) == set(expected)


def test_frame_migration_does_not_allow_missing_other_resident_parameter(tmp_path):
    model = TinyHistoryModel()
    write_source(tmp_path, model, omitted=('memory_bridge.proj1.weight',))
    with pytest.raises(RuntimeError, match='cannot initialize missing resident'):
        load_qwen_resident_parameters(model, model_path=tmp_path, device='cpu', dtype=torch.float32)


def test_incomplete_legacy_evidence_is_not_a_generic_ignore_filter(tmp_path):
    model = TinyHistoryModel()
    write_source(tmp_path, model)
    config = json.loads((tmp_path/'config.json').read_text(encoding='utf-8'))
    del config['guipilot_training']['gui_config']['bridge']['max_memory_slots']
    (tmp_path/'config.json').write_text(json.dumps(config), encoding='utf-8')
    with pytest.raises(ValueError, match='frame.index tensor|legacy bridge'):
        load_qwen_resident_parameters(model, model_path=tmp_path, device='cpu', dtype=torch.float32)
