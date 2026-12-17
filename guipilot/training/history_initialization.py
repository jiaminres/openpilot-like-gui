"""Small history-alignment seed bases, distinct from main-training resumes.

Metadata readers are stdlib-only. Export imports Torch lazily, writes only the
encoder/bridge seed, and hard-links the unchanged native shards on the same
volume. It never copies a complete native model or saves optimizer state.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import struct
import tempfile
from typing import Any, Mapping

FORMAT = "guipilot.history_initialization"
CONFIG_KEY = "guipilot_history_initialization"
SEED_FILE = "guipilot-history-initialization.safetensors"
BASE_PARENT = Path.home() / ".cache" / "huggingface" / "manual_models"
SOURCE_NAME = "Qwen3.8-27B-ModelScope"
OUTPUT_NAME = "Qwen3.8-27B-SingleFrameAligned-20261117"
_DTYPE_BYTES = {"F32": 4, "F16": 2, "BF16": 2}


def _json_copy(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def _checksum(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _plain_file(path: Path) -> None:
    for ancestor in (path, *path.parents):
        if not ancestor.exists() and not ancestor.is_symlink():
            continue
        info = ancestor.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f"Reparse/symlink paths are not allowed: {ancestor}")


def _leaf_name(name: str) -> str:
    if not isinstance(name, str) or not name or Path(name).name != name or "/" in name or "\\" in name:
        raise ValueError("Model files must be direct, literal children")
    return name


def _header(path: Path) -> dict:
    _plain_file(path)
    with path.open("rb") as stream:
        first = stream.read(8)
        if len(first) != 8:
            raise ValueError("Truncated safetensors header")
        length = struct.unpack("<Q", first)[0]
        if not 2 <= length <= 64 * 1024 * 1024 or 8 + length > path.stat().st_size:
            raise ValueError("Invalid safetensors header length")
        entries = json.loads(stream.read(length))
    if not isinstance(entries, dict):
        raise ValueError("Safetensors header must be an object")
    return {name: value for name, value in entries.items() if name != "__metadata__"}


def validate_history_initialization(value: Mapping[str, Any]) -> dict:
    """Validate/copy a descriptor; this never imports Torch or reads tensors."""
    from guipilot.sample_contract import current_sample_contract
    from guipilot.model_training_mode import JOINT

    if not isinstance(value, dict):
        raise ValueError("History initialization must be a descriptor object")
    result = _json_copy(value)
    checksum = result.pop("checksum", None)
    if checksum != _checksum(result):
        raise ValueError("History initialization checksum mismatch")
    if result.get("format") != FORMAT or result.get("version") != 1:
        raise ValueError("Unsupported history initialization format")
    if result.get("sample_contract") != current_sample_contract(JOINT):
        raise ValueError("History initialization uses a different single-frame contract")
    gui = result.get("gui_config")
    if not isinstance(gui, dict) or set(gui) != {"vision", "bridge"}:
        raise ValueError("History seed gui_config must contain only vision and bridge")
    vision, bridge = gui["vision"], gui["bridge"]
    if (not isinstance(vision, dict) or not isinstance(bridge, dict)
            or vision.get("input_channels") != 6
            or bridge.get("memory_hidden_dim") != vision.get("output_hidden_dim")
            or bridge.get("history_position_encoding", "backbone_only") != "backbone_only"
            or "max_memory_slots" in bridge):
        raise ValueError("History seed must use compatible single-frame C6 encoder/bridge")
    seed_sha = result.get("seed_sha256")
    if (result.get("seed_file") != SEED_FILE or not isinstance(seed_sha, str)
            or len(seed_sha) != 64 or any(char not in "0123456789abcdef" for char in seed_sha)):
        raise ValueError("Invalid history seed file declaration")
    tensors = result.get("tensors")
    if not isinstance(tensors, dict) or not tensors:
        raise ValueError("History seed requires a complete tensor manifest")
    for prefix in ("memory_encoder.", "memory_bridge."):
        if not any(name.startswith(prefix) for name in tensors):
            raise ValueError("Both history encoder and bridge are required")
    for name, info in tensors.items():
        if (not name.startswith(("memory_encoder.", "memory_bridge.")) or not isinstance(info, dict)
                or info.get("dtype") not in _DTYPE_BYTES or not isinstance(info.get("shape"), list)
                or any(type(size) is not int or size <= 0 for size in info["shape"])):
            raise ValueError("Invalid history seed tensor metadata")
    if not isinstance(result.get("receipt"), dict) or result["receipt"].get("status") != "complete":
        raise ValueError("Only completed alignment runs can become initialization bases")
    result["checksum"] = checksum
    return result


def history_initialization_gui_config(payload: Mapping[str, Any]) -> dict | None:
    if CONFIG_KEY not in payload:
        return None
    return validate_history_initialization(payload[CONFIG_KEY])["gui_config"]


def verify_history_initialization_files(model_path: str | Path, *, payload: dict | None = None) -> dict | None:
    """Verify seed bytes/header/index; full native tensor values are not read."""
    directory = Path(model_path)
    _plain_file(directory)
    if payload is None:
        payload = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if CONFIG_KEY not in payload:
        return None
    descriptor = validate_history_initialization(payload[CONFIG_KEY])
    seed = directory / SEED_FILE
    _plain_file(seed)
    if _sha(seed) != descriptor["seed_sha256"]:
        raise ValueError("History initialization seed bytes changed")
    header = _header(seed)
    if set(header) != set(descriptor["tensors"]):
        raise ValueError("History seed tensor names differ from descriptor")
    _plain_file(directory / "model.safetensors.index.json")
    index = json.loads((directory / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = index["weight_map"]
    if {name for name in weight_map if name.startswith(("memory_encoder.", "memory_bridge."))} != set(header):
        raise ValueError("Model index has an incomplete/extra history tensor set")
    for name, info in descriptor["tensors"].items():
        if header[name].get("shape") != info["shape"] or header[name].get("dtype") != info["dtype"]:
            raise ValueError("History seed shape/dtype mismatch")
        if weight_map.get(name) != SEED_FILE:
            raise ValueError("History seed is missing from the model index")
    return descriptor


def export_history_initialization_base(source_model_path: str | Path, output_dir: str | Path, *,
        encoder_state: Mapping[str, Any], bridge_state: Mapping[str, Any], gui_config: Mapping[str, Any],
        receipt: Mapping[str, Any]) -> Path:
    """Publish a fresh local base atomically; no native-weight or Adam copies.

    Only the approved sibling source/output names are accepted. Tests replace
    these constants with an isolated temporary parent; callers cannot widen
    the allowed filesystem scope through an argument.
    """
    import torch
    from safetensors.torch import save_file
    from guipilot.models.openpilot_like_vision import (
        OpenpilotLikeVisionConfig, OpenpilotLikeVisionEncoder, VisualMemoryBridge, VisualMemoryBridgeConfig,
    )
    from guipilot.sample_contract import current_sample_contract
    from guipilot.model_training_mode import JOINT

    source, output = Path(source_model_path).absolute(), Path(output_dir).absolute()
    parent = BASE_PARENT.absolute()
    for path in (parent, source, output):
        _plain_file(path)
    if (source != parent / SOURCE_NAME or output != parent / OUTPUT_NAME
            or source.resolve() != source or output.resolve() != output):
        raise ValueError("History initialization export is restricted to the approved literal siblings")
    if not source.is_dir() or output.exists() or not parent.is_dir():
        raise ValueError("History seed needs an original source and a fresh absent output")
    _plain_file(source / "config.json")
    _plain_file(source / "model.safetensors.index.json")
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if ("guipilot_training" in config or CONFIG_KEY in config
            or (source / "guipilot_production_manifest.json").exists()
            or (source / "optimizer.safetensors.index.json").exists()):
        raise ValueError("History seed source must be the original native base, not a training resume")
    gui = _json_copy(gui_config)
    if set(gui) != {"vision", "bridge"} or gui["vision"].get("input_channels") != 6:
        raise ValueError("Only a single-frame C6 encoder/bridge can be exported")
    vision = OpenpilotLikeVisionConfig(**gui["vision"])
    bridge = VisualMemoryBridgeConfig(**gui["bridge"])
    hidden = int(config.get("text_config", config).get("hidden_size", 0))
    if bridge.qwen_hidden_dim != hidden or bridge.memory_hidden_dim != vision.output_hidden_dim:
        raise ValueError("History seed dimensions do not match the native text backbone")
    with torch.device("meta"):
        expected = {**{"memory_encoder." + name: tuple(tensor.shape)
            for name, tensor in OpenpilotLikeVisionEncoder(vision).state_dict().items()},
            **{"memory_bridge." + name: tuple(tensor.shape)
            for name, tensor in VisualMemoryBridge(bridge).state_dict().items()}}
    values = {}
    for prefix, state in (("memory_encoder.", encoder_state), ("memory_bridge.", bridge_state)):
        for name, tensor in state.items():
            full = name if name.startswith(prefix) else prefix + name
            if full not in expected or full in values or tuple(tensor.shape) != expected[full]:
                raise ValueError("Unexpected/duplicate/incompatible history state: " + full)
            if not tensor.is_floating_point() or not bool(torch.isfinite(tensor).all()):
                raise ValueError("History seed tensors must be finite floating-point values")
            values[full] = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if set(values) != set(expected):
        raise ValueError("History seed must cover every encoder and bridge tensor")
    receipt_copy = _json_copy(receipt)
    if receipt_copy.get("status") != "complete":
        raise ValueError("Interrupted/stopped alignment runs cannot be published")
    native_index = json.loads((source / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = native_index["weight_map"]
    if not isinstance(weight_map, dict) or not weight_map or set(weight_map).intersection(values):
        raise ValueError("Invalid/colliding native index")
    native_names = {_leaf_name(name) for name in weight_map.values()}
    native_bytes = 0
    for name in native_names:
        shard = source / name
        _plain_file(shard)
        if shard.stat().st_dev != parent.stat().st_dev:
            raise ValueError("Native shards must be hard-linked on the same volume")
        header = _header(shard)
        if {key for key, file in weight_map.items() if file == name} != set(header):
            raise ValueError("Native index/header coverage mismatch")
        for info in header.values():
            native_bytes += int(info["data_offsets"][1]) - int(info["data_offsets"][0])
    seed_bytes = sum(tensor.numel() * tensor.element_size() for tensor in values.values())
    if shutil.disk_usage(parent).free < seed_bytes + 128 * 1024 * 1024:
        raise OSError("Insufficient free disk space for the small history seed")
    staging = Path(tempfile.mkdtemp(prefix="." + OUTPUT_NAME + ".staging-", dir=parent))
    try:
        for file in source.iterdir():
            _plain_file(file)
            if not file.is_file():
                raise ValueError("Original base must contain plain files only")
            if file.name in native_names:
                os.link(file, staging / file.name)
                if (staging / file.name).stat().st_ino != file.stat().st_ino:
                    raise OSError("Native shard hard-link verification failed")
            elif file.name not in ("config.json", "model.safetensors.index.json"):
                if file.stat().st_size > 32 * 1024 * 1024:
                    raise ValueError("Refusing to copy a large non-indexed source file")
                shutil.copy2(file, staging / file.name)
        save_file(values, str(staging / SEED_FILE), metadata={"format": FORMAT})
        descriptor = dict(format=FORMAT, version=1, gui_config=gui, sample_contract=current_sample_contract(JOINT),
            seed_file=SEED_FILE, seed_sha256=_sha(staging / SEED_FILE),
            tensors={name: {"shape": list(tensor.shape), "dtype": "F32"} for name, tensor in values.items()},
            source=dict(model_path=str(source), config_sha256=_sha(source / "config.json"),
                index_sha256=_sha(source / "model.safetensors.index.json"), native_shards=sorted(native_names)),
            receipt=receipt_copy)
        descriptor["checksum"] = _checksum(descriptor)
        validate_history_initialization(descriptor)
        config[CONFIG_KEY] = descriptor
        index = {**native_index, "metadata": {**native_index.get("metadata", {}), "total_size": native_bytes + seed_bytes},
                 "weight_map": {**weight_map, **{name: SEED_FILE for name in values}}}
        (staging / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (staging / "model.safetensors.index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        verify_history_initialization_files(staging, payload=config)
        if output.exists():
            raise FileExistsError("History seed destination appeared before publication")
        staging.rename(output)
    except BaseException:
        # This exact, freshly created staging directory is owned by this call.
        if staging.parent != parent or not staging.name.startswith("." + OUTPUT_NAME + ".staging-"):
            raise RuntimeError("Unexpected staging cleanup target")
        shutil.rmtree(staging)
        raise
    return output
