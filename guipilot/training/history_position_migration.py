"""Strict, header-only retirement of the historical frame-ID parameter table.

There is one current architecture: ``backbone_only``. This module never runs a
legacy model and never rewrites source artifacts. It proves the exact one model
tensor (and, for training, its two Adam moments) that may be omitted at restore.
All other model/optimizer name and shape checks remain the loaders' job.

Only the standard library is imported; config/preflight may use this before
loading Torch, CUDA, or any large tensor payload.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
from typing import Any


FRAME_INDEX_PARAMETER = 'memory_bridge.frame_index_embedding.weight'
FRAME_INDEX_MOMENTS = (f'exp_avg.{FRAME_INDEX_PARAMETER}', f'exp_avg_sq.{FRAME_INDEX_PARAMETER}')
POSITION_ENCODING = 'backbone_only'
MIGRATION_FIELD = 'history_position_migrations'
MIGRATION_FORMAT = 'guipilot.retire_history_frame_index_embedding'
_SIZE = {'F32': 4, 'BF16': 2, 'F16': 2}
_PROGRESS_FIELDS = ('training_run_id', 'global_step', 'optimizer_step', 'sample_cursor',
                    'current_epoch_step', 'completed_epochs', 'epoch_sample_count',
                    'sample_fingerprint', 'ordered_data_fingerprint', 'input_plan_fingerprint')


@dataclass(frozen=True, slots=True)
class HistoryPositionMigrationPlan:
    source_dir: Path
    canonical_payload: dict[str, Any]
    receipt: dict[str, Any]
    removed_model_names: tuple[str, ...]
    removed_optimizer_names: tuple[str, ...]
    shape: tuple[int, int]


def _json(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f'{path.name}: expected an object')
    return data, hashlib.sha256(raw).hexdigest()


def _bridge(payload: dict) -> dict:
    training = payload.get('guipilot_training', {})
    if not isinstance(training, dict):
        raise ValueError('guipilot_training must be an object')
    gui = training.get('gui_config', {})
    if not isinstance(gui, dict) or not isinstance(gui.get('bridge', {}), dict):
        raise ValueError('gui_config and its bridge must be objects')
    return gui.get('bridge', {})


def _index(path: Path) -> tuple[dict, dict[str, str], str]:
    data, digest = _json(path)
    weights = data.get('weight_map')
    if (not isinstance(weights, dict) or not weights
            or any(not isinstance(k, str) or not isinstance(v, str) or not v for k, v in weights.items())):
        raise ValueError(f'{path.name}: invalid weight_map')
    return data, weights, digest


def _shard(root: Path, name: str) -> Path:
    relative = Path(name)
    if relative.is_absolute() or relative.drive or relative.suffix != '.safetensors':
        raise ValueError('migration shard must be a relative safetensors path')
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError('migration shard escapes source or is missing')
    return resolved


def _tensor_header(root: Path, weights: dict[str, str], name: str) -> dict:
    if name not in weights:
        raise ValueError(f'history position migration is missing {name}')
    path = _shard(root, weights[name])
    with path.open('rb') as source:
        raw_length = source.read(8)
        if len(raw_length) != 8:
            raise ValueError('truncated migration safetensors header')
        (length,) = struct.unpack('<Q', raw_length)
        if not 0 < length <= 128 * 1024 * 1024:
            raise ValueError('invalid migration safetensors header length')
        header = json.loads(source.read(length))
    value = header.get(name) if isinstance(header, dict) else None
    if not isinstance(value, dict):
        raise ValueError(f'migration tensor is absent from indexed shard: {name}')
    shape, offsets, dtype = value.get('shape'), value.get('data_offsets'), value.get('dtype')
    if (not isinstance(shape, list) or len(shape) != 2
            or any(type(n) is not int or n <= 0 for n in shape)
            or not isinstance(offsets, list) or len(offsets) != 2
            or any(type(n) is not int or n < 0 for n in offsets)
            or dtype not in _SIZE or offsets[1]-offsets[0] != shape[0]*shape[1]*_SIZE[dtype]
            or 8+length+offsets[1] > path.stat().st_size):
        raise ValueError(f'invalid history position tensor metadata: {name}')
    return dict(shape=shape, dtype=dtype, shard=weights[name], data_offsets=offsets)


def _table_aliases(names) -> set[str]:
    return {name for name in names if 'frame_index_embedding' in name}


def prepare_history_position_migration(
    model_path: str | Path, payload: dict | None = None, *, require_optimizer: bool = False,
) -> HistoryPositionMigrationPlan | None:
    """Prove the one permitted architectural removal without reading payloads.

    A native/model-config-only source with no legacy bridge field/tensor needs
    no migration. A legacy trained source requires its verified manifest and
    exact config/table evidence. Training additionally requires BOTH FP32 Adam
    moments and an optimizer step matching the source manifest. An optimizer
    declared by a model-only caller is still checked, never swallowed if broken.
    """
    root = Path(model_path).resolve()
    config_path = root/'config.json'
    if config_path.exists():
        saved, config_hash = _json(config_path)
    else:
        saved, config_hash = {}, None
    if payload is not None and not isinstance(payload, dict):
        raise ValueError('model payload must be an object')
    effective = saved if payload is None else payload
    bridge = _bridge(effective)
    saved_bridge = _bridge(saved)
    legacy = 'max_memory_slots' in bridge
    marker = bridge.get('history_position_encoding')
    model_index = root/'model.safetensors.index.json'
    weights, model_hash = {}, None
    if model_index.exists():
        _, weights, model_hash = _index(model_index)
    aliases = _table_aliases(weights)
    if not legacy:
        if aliases:
            raise ValueError('frame-index tensor exists without an explicit legacy bridge config')
        if marker is not None and marker != POSITION_ENCODING:
            raise ValueError('unsupported history_position_encoding')
        if marker == POSITION_ENCODING and (root/'optimizer.safetensors.index.json').exists():
            _, new_opt_weights, _ = _index(root/'optimizer.safetensors.index.json')
            if _table_aliases(new_opt_weights):
                raise ValueError('backbone-only checkpoint still contains retired frame-index Adam moments')
        return None
    if marker is not None:
        raise ValueError('legacy max_memory_slots and a new position marker cannot coexist')
    if config_hash is None or saved_bridge != bridge:
        raise ValueError('legacy bridge payload does not match its actual source config')
    if aliases != {FRAME_INDEX_PARAMETER}:
        raise ValueError('legacy history position migration requires exactly the known frame-index tensor')
    slots, width = bridge.get('max_memory_slots'), bridge.get('qwen_hidden_dim')
    if type(slots) is not int or slots <= 0 or type(width) is not int or width <= 0:
        raise ValueError('legacy frame-index dimensions must be explicit positive integers')
    text = saved.get('text_config', saved)
    actual_width = text.get('hidden_size') if isinstance(text, dict) else None
    if type(actual_width) is not int or actual_width != width:
        raise ValueError('legacy bridge hidden dimension does not match the actual backbone config')
    schema_version = saved.get('guipilot_training', {}).get('version')
    if type(schema_version) is not int or schema_version != 1:
        raise ValueError('unsupported legacy training schema for history position migration')
    tensor = _tensor_header(root, weights, FRAME_INDEX_PARAMETER)
    if tensor['shape'] != [slots, width]:
        raise ValueError('legacy frame-index shape does not match its bridge config')
    manifest_path = root/'guipilot_production_manifest.json'
    manifest, manifest_hash = _json(manifest_path)
    state = manifest.get('training_state')
    if (manifest.get('format') != 'guipilot.production_training_artifact'
            or manifest.get('verified') is not True or manifest.get('full_weight_coverage') is not True
            or not isinstance(state, dict) or type(manifest.get('global_step')) is not int
            or type(state.get('global_step')) is not int
            or manifest['global_step'] != state.get('global_step')):
        raise ValueError('history position migration requires a complete verified source checkpoint')
    opt_path = root/'optimizer.safetensors.index.json'
    declared_optimizer = state.get('optimizer_state_location')
    if declared_optimizer not in (None, 'optimizer.safetensors.index.json'):
        raise ValueError('unsupported optimizer location in history position migration source')
    declared_files = manifest.get('weight_files', ())
    file_declares_optimizer = (isinstance(declared_files, (list, tuple)) and any(
        isinstance(name, str) and Path(name).name == 'optimizer.safetensors.index.json'
        for name in declared_files))
    check_optimizer = (require_optimizer or opt_path.exists() or declared_optimizer is not None
                       or file_declares_optimizer)
    opt_hash = None
    removed_optimizer = ()
    if check_optimizer:
        opt, opt_weights, opt_hash = _index(opt_path)
        metadata = opt.get('metadata', {})
        step = state.get('optimizer_step')
        if (not isinstance(metadata, dict) or type(step) is not int or step < 0
                or step > manifest['global_step'] or type(metadata.get('optimizer_step')) is not int
                or metadata.get('optimizer_step') != step
                or metadata.get('optimizer_format') != 'guipilot.cpu_adamw_resident_non_backbone'
                or type(metadata.get('optimizer_version')) is not int or metadata.get('optimizer_version') != 1):
            raise ValueError('legacy optimizer metadata/step does not match the source checkpoint')
        if _table_aliases(opt_weights) != set(FRAME_INDEX_MOMENTS):
            raise ValueError('legacy frame-index optimizer state must contain exactly both known moments')
        for name in FRAME_INDEX_MOMENTS:
            moment = _tensor_header(root, opt_weights, name)
            if moment['shape'] != [slots, width] or moment['dtype'] != 'F32':
                raise ValueError('legacy frame-index Adam moments must match its shape and be FP32')
        removed_optimizer = FRAME_INDEX_MOMENTS
    canonical = deepcopy(effective)
    canonical_bridge = canonical['guipilot_training']['gui_config']['bridge']
    del canonical_bridge['max_memory_slots']
    canonical_bridge['history_position_encoding'] = POSITION_ENCODING
    receipt = dict(format=MIGRATION_FORMAT, version=1, source_model_path=str(root),
                   source_config_sha256=config_hash, source_model_index_sha256=model_hash,
                   source_manifest_sha256=manifest_hash, source_optimizer_index_sha256=opt_hash,
                   removed_model_parameters=[FRAME_INDEX_PARAMETER],
                   removed_optimizer_tensors=list(removed_optimizer), removed_shape=[slots, width],
                   target_history_position_encoding=POSITION_ENCODING,
                   source_progress={key: state[key] for key in _PROGRESS_FIELDS if key in state})
    return HistoryPositionMigrationPlan(root, canonical, receipt, (FRAME_INDEX_PARAMETER,),
                                        removed_optimizer, (slots, width))


def history_position_migration_receipts(model_path: str | Path) -> tuple[dict, ...]:
    """Read immutable provenance; these records NEVER authorize skipped tensors."""
    path = Path(model_path)/'guipilot_production_manifest.json'
    if not path.exists():
        return ()
    manifest, _ = _json(path)
    state = manifest.get('training_state', {})
    values = state.get(MIGRATION_FIELD, ()) if isinstance(state, dict) else ()
    if not isinstance(values, (list, tuple)):
        raise ValueError('history position migration receipts must be a sequence')
    for receipt in values:
        if (not isinstance(receipt, dict) or receipt.get('format') != MIGRATION_FORMAT
                or receipt.get('version') != 1
                or receipt.get('removed_model_parameters') != [FRAME_INDEX_PARAMETER]
                or receipt.get('removed_optimizer_tensors') not in ([], list(FRAME_INDEX_MOMENTS))
                or (receipt.get('removed_optimizer_tensors') == []
                    and receipt.get('source_optimizer_index_sha256') is not None)
                or (receipt.get('removed_optimizer_tensors') == list(FRAME_INDEX_MOMENTS)
                    and not isinstance(receipt.get('source_optimizer_index_sha256'), str))
                or receipt.get('target_history_position_encoding') != POSITION_ENCODING):
            raise ValueError('invalid history position migration receipt')
    return tuple(deepcopy(receipt) for receipt in values)
