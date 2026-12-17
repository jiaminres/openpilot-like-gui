"""Source migration proofs and narrowly permitted state retirement."""
from copy import deepcopy
import json
import struct
from types import SimpleNamespace

import pytest

from guipilot.training.history_position_migration import (
    FRAME_INDEX_MOMENTS, FRAME_INDEX_PARAMETER, MIGRATION_FIELD, POSITION_ENCODING,
    history_position_migration_receipts, prepare_history_position_migration,
)


def _tensor_file(path, tensors):
    header, chunks, cursor = {}, [], 0
    for name, (shape, dtype, values) in tensors.items():
        # All payloads are tiny synthetic fixtures; source headers are tested
        # without importing Torch or creating GPU contexts in the helper.
        data = struct.pack('<'+'f'*len(values), *values) if dtype == 'F32' else bytes(len(values)*2)
        header[name] = dict(dtype=dtype, shape=list(shape), data_offsets=[cursor, cursor+len(data)])
        chunks.append(data)
        cursor += len(data)
    raw = json.dumps(header, separators=(',', ':')).encode()
    raw += b' ' * ((-len(raw)) % 8)
    path.write_bytes(struct.pack('<Q', len(raw))+raw+b''.join(chunks))


def make_legacy_source(root, *, optimizer=True):
    root.mkdir(parents=True, exist_ok=True)
    bridge = dict(memory_hidden_dim=2, qwen_hidden_dim=2, bridge_hidden_dim=2, max_memory_slots=4)
    payload = dict(text_config=dict(hidden_size=2), guipilot_training=dict(version=1, gui_config=dict(bridge=bridge)))
    (root/'config.json').write_text(json.dumps(payload), encoding='utf-8')
    model = {FRAME_INDEX_PARAMETER: ((4, 2), 'F32', list(range(8))),
             'memory_bridge.weight': ((2, 2), 'F32', [1., 2., 3., 4.])}
    _tensor_file(root/'model.safetensors', model)
    (root/'model.safetensors.index.json').write_text(json.dumps(dict(
        weight_map={name: 'model.safetensors' for name in model})), encoding='utf-8')
    state = dict(global_step=708, optimizer_step=85, sample_cursor=3885,
                 sample_fingerprint='sample-fp', ordered_data_fingerprint='order-fp',
                 input_plan_fingerprint='plan-fp', training_run_id='same-run')
    if optimizer:
        state['optimizer_state_location'] = 'optimizer.safetensors.index.json'
        moments = {name: ((4, 2), 'F32', [float(index)]*8)
                   for index, name in enumerate(FRAME_INDEX_MOMENTS, 1)}
        moments.update({'exp_avg.memory_bridge.weight': ((2, 2), 'F32', [.1, .2, .3, .4]),
                        'exp_avg_sq.memory_bridge.weight': ((2, 2), 'F32', [.5, .6, .7, .8])})
        _tensor_file(root/'optimizer.safetensors', moments)
        (root/'optimizer.safetensors.index.json').write_text(json.dumps(dict(metadata=dict(
            optimizer_step=85, optimizer_format='guipilot.cpu_adamw_resident_non_backbone', optimizer_version=1),
            weight_map={name: 'optimizer.safetensors' for name in moments})), encoding='utf-8')
    manifest = dict(format='guipilot.production_training_artifact', version=2, verified=True,
                    full_weight_coverage=True, global_step=708, training_state=state)
    (root/'guipilot_production_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return root


def _edit(path, mutate):
    data = json.loads(path.read_text(encoding='utf-8'))
    mutate(data)
    path.write_text(json.dumps(data), encoding='utf-8')


def test_legacy_plan_is_header_only_read_only_and_preserves_all_progress(tmp_path):
    root = make_legacy_source(tmp_path/'old')
    before = {path.name: path.read_bytes() for path in root.iterdir()}
    plan = prepare_history_position_migration(root, require_optimizer=True)
    assert plan.shape == (4, 2)
    assert plan.removed_model_names == (FRAME_INDEX_PARAMETER,)
    assert plan.removed_optimizer_names == FRAME_INDEX_MOMENTS
    assert plan.receipt['source_progress'] == dict(global_step=708, optimizer_step=85, sample_cursor=3885,
        sample_fingerprint='sample-fp', ordered_data_fingerprint='order-fp', input_plan_fingerprint='plan-fp',
        training_run_id='same-run')
    assert plan.canonical_payload['guipilot_training']['gui_config']['bridge'] == dict(
        memory_hidden_dim=2, qwen_hidden_dim=2, bridge_hidden_dim=2, history_position_encoding=POSITION_ENCODING)
    assert before == {path.name: path.read_bytes() for path in root.iterdir()}


def test_native_config_only_and_native_index_only_need_no_migration(tmp_path):
    assert prepare_history_position_migration(tmp_path/'missing') is None
    (tmp_path/'config.json').write_text('{"hidden_size":2}', encoding='utf-8')
    assert prepare_history_position_migration(tmp_path) is None
    (tmp_path/'config.json').unlink()
    _tensor_file(tmp_path/'model.safetensors', {'qwen.weight': ((1, 1), 'F32', [1.])})
    (tmp_path/'model.safetensors.index.json').write_text(json.dumps(dict(
        weight_map={'qwen.weight':'model.safetensors'})), encoding='utf-8')
    assert prepare_history_position_migration(tmp_path) is None


def test_model_only_source_is_valid_for_inference_but_never_training_resume(tmp_path):
    root = make_legacy_source(tmp_path/'old', optimizer=False)
    plan = prepare_history_position_migration(root)
    assert plan.removed_optimizer_names == ()
    assert plan.receipt['source_optimizer_index_sha256'] is None
    with pytest.raises(FileNotFoundError):
        prepare_history_position_migration(root, require_optimizer=True)


def test_optimizer_declared_only_by_manifest_files_cannot_disappear(tmp_path):
    root = make_legacy_source(tmp_path/'old', optimizer=False)
    _edit(root/'guipilot_production_manifest.json', lambda d:d.update(
        weight_files=['model.safetensors.index.json', 'optimizer.safetensors.index.json']))
    with pytest.raises(FileNotFoundError):
        prepare_history_position_migration(root, require_optimizer=False)


@pytest.mark.parametrize('field', ['optimizer_step', 'optimizer_version', 'training_schema'])
def test_migration_protocol_integers_do_not_accept_boolean_aliases(tmp_path, field):
    root = make_legacy_source(tmp_path/'old')
    if field == 'training_schema':
        _edit(root/'config.json', lambda d:d['guipilot_training'].update(version=True))
    else:
        if field == 'optimizer_step':
            _edit(root/'guipilot_production_manifest.json', lambda d:d['training_state'].update(optimizer_step=1))
        _edit(root/'optimizer.safetensors.index.json', lambda d:d['metadata'].update({field: True}))
    with pytest.raises(ValueError):
        prepare_history_position_migration(root, require_optimizer=False)


@pytest.mark.parametrize('mutation', ['missing-table', 'extra-alias', 'both-markers', 'wrong-hidden',
                                    'unverified', 'partial-moment', 'wrong-step', 'missing-declared-index',
                                    'escaping-shard', 'wrong-table-shape', 'no-config', 'wrong-moment-dtype'])
def test_partial_or_inconsistent_legacy_evidence_is_rejected(tmp_path, mutation):
    root = make_legacy_source(tmp_path/'old')
    if mutation == 'missing-table':
        _edit(root/'model.safetensors.index.json', lambda d: d['weight_map'].pop(FRAME_INDEX_PARAMETER))
    elif mutation == 'extra-alias':
        _edit(root/'model.safetensors.index.json', lambda d: d['weight_map'].update(
            {'other.frame_index_embedding.weight':'model.safetensors'}))
    elif mutation == 'both-markers':
        _edit(root/'config.json', lambda d: d['guipilot_training']['gui_config']['bridge'].update(
            history_position_encoding=POSITION_ENCODING))
    elif mutation == 'wrong-hidden':
        _edit(root/'config.json', lambda d: d['text_config'].update(hidden_size=3))
    elif mutation == 'unverified':
        _edit(root/'guipilot_production_manifest.json', lambda d: d.update(verified=False))
    elif mutation == 'partial-moment':
        _edit(root/'optimizer.safetensors.index.json', lambda d: d['weight_map'].pop(FRAME_INDEX_MOMENTS[1]))
    elif mutation == 'wrong-step':
        _edit(root/'optimizer.safetensors.index.json', lambda d: d['metadata'].update(optimizer_step=84))
    elif mutation == 'missing-declared-index':
        (root/'optimizer.safetensors.index.json').unlink()
    elif mutation == 'escaping-shard':
        _edit(root/'model.safetensors.index.json', lambda d: d['weight_map'].update(
            {FRAME_INDEX_PARAMETER:'../model.safetensors'}))
    elif mutation == 'wrong-table-shape':
        _tensor_file(root/'model.safetensors', {FRAME_INDEX_PARAMETER: ((2,4),'F32',list(range(8)))})
    elif mutation == 'no-config':
        (root/'config.json').unlink()
    else:
        _tensor_file(root/'optimizer.safetensors', {
            name: ((4,2),'BF16',list(range(8))) for name in FRAME_INDEX_MOMENTS})
    with pytest.raises((ValueError, FileNotFoundError)):
        prepare_history_position_migration(root)


def test_changed_supplied_bridge_cannot_authorize_a_different_migration(tmp_path):
    root = make_legacy_source(tmp_path/'old')
    payload = json.loads((root/'config.json').read_text())
    payload['guipilot_training']['gui_config']['bridge']['max_memory_slots'] = 8
    with pytest.raises(ValueError, match='does not match'):
        prepare_history_position_migration(root, payload)


def test_expanded_hf_payload_can_preserve_unrelated_fields(tmp_path):
    root = make_legacy_source(tmp_path/'old')
    payload = json.loads((root/'config.json').read_text())
    payload['additional_hf_default'] = 17
    plan = prepare_history_position_migration(root, payload)
    assert plan.canonical_payload['additional_hf_default'] == 17
    assert 'max_memory_slots' in payload['guipilot_training']['gui_config']['bridge']


def test_new_canonical_checkpoint_cannot_keep_old_model_or_adam_state(tmp_path):
    root = make_legacy_source(tmp_path/'old')
    plan = prepare_history_position_migration(root)
    (root/'config.json').write_text(json.dumps(plan.canonical_payload), encoding='utf-8')
    with pytest.raises(ValueError, match='frame-index tensor'):
        prepare_history_position_migration(root)
    _edit(root/'model.safetensors.index.json', lambda d: d['weight_map'].pop(FRAME_INDEX_PARAMETER))
    with pytest.raises(ValueError, match='Adam moments'):
        prepare_history_position_migration(root)
    _edit(root/'optimizer.safetensors.index.json', lambda d: [d['weight_map'].pop(n) for n in FRAME_INDEX_MOMENTS])
    assert prepare_history_position_migration(root, require_optimizer=True) is None


@pytest.mark.parametrize('optimizer', [True, False])
def test_inherited_receipt_is_readable_without_authorizing_legacy_skips(tmp_path, optimizer):
    root = make_legacy_source(tmp_path/'old', optimizer=optimizer)
    receipt = prepare_history_position_migration(root).receipt
    _edit(root/'guipilot_production_manifest.json', lambda d: d['training_state'].update(
        {MIGRATION_FIELD:[receipt]}))
    assert history_position_migration_receipts(root) == (receipt,)
    altered = history_position_migration_receipts(root)[0]
    altered['removed_shape'][0] = 999
    assert history_position_migration_receipts(root)[0]['removed_shape'] == [4,2]


def test_adam_restore_removes_only_exact_proven_moments_and_keeps_storage(tmp_path):
    import torch
    from guipilot.training.production_checkpoint import load_named_tensor_state_hf_folder
    root = make_legacy_source(tmp_path/'old')
    plan = prepare_history_position_migration(root, require_optimizer=True)
    targets = {name:torch.full((2,2), -9.) for name in (
        'exp_avg.memory_bridge.weight', 'exp_avg_sq.memory_bridge.weight')}
    pointers = {name:value.data_ptr() for name,value in targets.items()}
    metadata = load_named_tensor_state_hf_folder(root, targets, index_filename='optimizer.safetensors.index.json',
        history_position_migration=plan)
    assert metadata['optimizer_step'] == 85
    assert pointers == {name:value.data_ptr() for name,value in targets.items()}
    assert torch.equal(targets['exp_avg.memory_bridge.weight'], torch.tensor([[.1,.2],[.3,.4]]))
    assert torch.equal(targets['exp_avg_sq.memory_bridge.weight'], torch.tensor([[.5,.6],[.7,.8]]))


@pytest.mark.parametrize('change', ['missing-other-target', 'missing-other-source', 'target-retired', 'changed-proof'])
def test_migration_does_not_relax_any_other_adam_names_or_source_identity(tmp_path, change):
    import torch
    from guipilot.training.production_checkpoint import load_named_tensor_state_hf_folder
    root = make_legacy_source(tmp_path/'old')
    plan = prepare_history_position_migration(root, require_optimizer=True)
    targets = {name:torch.zeros(2,2) for name in (
        'exp_avg.memory_bridge.weight', 'exp_avg_sq.memory_bridge.weight')}
    if change == 'missing-other-target':
        targets.pop('exp_avg.memory_bridge.weight')
    elif change == 'missing-other-source':
        _edit(root/'optimizer.safetensors.index.json', lambda d:d['weight_map'].pop('exp_avg.memory_bridge.weight'))
        # Reprove structural migration; the unrelated missing state still fails.
        plan = prepare_history_position_migration(root, require_optimizer=True)
    elif change == 'target-retired':
        targets[FRAME_INDEX_MOMENTS[0]] = torch.zeros(4,2)
    else:
        _edit(root/'config.json', lambda d:d.update(unrelated_metadata='source-changed'))
    with pytest.raises(ValueError):
        load_named_tensor_state_hf_folder(root, targets, index_filename='optimizer.safetensors.index.json',
                                         history_position_migration=plan)


def test_actual_cpu_optimizer_preserves_remaining_weights_moments_and_adam_step(tmp_path):
    import torch
    from torch import nn
    from guipilot.training.parameter_store import CpuMasterParameterStore
    from guipilot.training.qwen_lora_resident_training import CpuResidentOptimizer
    root = make_legacy_source(tmp_path/'old')
    model = nn.Module()
    model.memory_bridge = nn.Linear(2,2,bias=False)
    store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
    before = store.tensor('memory_bridge.weight').clone()
    optimizer = CpuResidentOptimizer(model, learning_rate=1e-5, resident_parameter_store=store)
    optimizer.artifact_config_fragment = {'guipilot_training': {}}
    try:
        optimizer.load_checkpoint_from_model_dir(root)
        assert optimizer.checkpoint_step == 85
        assert torch.equal(store.tensor('memory_bridge.weight'), before)
        assert set(optimizer.checkpoint_state_tensor_views()) == {
            'exp_avg.memory_bridge.weight', 'exp_avg_sq.memory_bridge.weight'}
        assert optimizer.history_position_migration_receipts[0]['source_progress']['sample_cursor'] == 3885
        assert optimizer.artifact_config_fragment['guipilot_training'][MIGRATION_FIELD]
    finally:
        optimizer.close()


def test_export_coverage_requires_all_other_source_weights_and_never_exports_retired_table(tmp_path):
    from guipilot.training.cli import _qwen_stores_cover_base_manifest
    root = make_legacy_source(tmp_path/'old')
    assert _qwen_stores_cover_base_manifest(root, (SimpleNamespace(names=('memory_bridge.weight',)),))
    assert not _qwen_stores_cover_base_manifest(root, (SimpleNamespace(names=('unrelated.weight',)),))
    with pytest.raises(ValueError, match='must not export'):
        _qwen_stores_cover_base_manifest(root, (SimpleNamespace(names=('memory_bridge.weight',FRAME_INDEX_PARAMETER)),))


def test_architecture_change_starts_a_new_phase_but_new_resume_reuses_it():
    from guipilot.training.cli import build_training_phase
    from guipilot.training.config import TrainingRuntimeConfig
    from guipilot.training.sample_progress import SampleProgress
    config = TrainingRuntimeConfig()
    progress = SampleProgress('same-samples', 3885, 15276, 708, 708)
    phase = build_training_phase(None, config=config, progress=progress)
    old = deepcopy(phase)
    old['phase_config'].pop('history_position_encoding')
    changed = build_training_phase(SimpleNamespace(training_state={'training_phase':old}),
                                   config=config, progress=progress)
    assert changed['phase_id'] != old['phase_id']
    assert changed['phase_config']['history_position_encoding'] == POSITION_ENCODING
    assert build_training_phase(SimpleNamespace(training_state={'training_phase':changed}),
                                config=config, progress=progress) == changed
