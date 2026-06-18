from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from guipilot.data.gui_action import GuiActionSupervisedSample
from guipilot.data.text_pair import GuiTextPairSample
from guipilot.inference.prompt import GuiVisualMemorySlot


@dataclass(frozen=True, slots=True)
class TextPairJsonlRecord:
  line_number: int
  sample: GuiTextPairSample
  metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class GuiActionJsonlRecord:
  line_number: int
  sample: GuiActionSupervisedSample
  metadata: dict[str, Any]


def iter_text_pair_jsonl(path: str | Path) -> Iterable[TextPairJsonlRecord]:
  resolved = Path(path)
  with resolved.open("r", encoding="utf-8") as handle:
    for line_number, raw_line in enumerate(handle, start=1):
      line = raw_line.strip()
      if not line:
        continue
      try:
        payload = json.loads(line)
      except json.JSONDecodeError as exc:
        raise ValueError(f"{resolved}:{line_number}: invalid JSONL record") from exc
      yield _parse_text_pair_jsonl_record(payload, line_number=line_number, path=resolved)


def load_text_pair_jsonl(path: str | Path, *, limit: int | None = None) -> tuple[TextPairJsonlRecord, ...]:
  if limit is not None and limit <= 0:
    raise ValueError("limit must be positive")
  records: list[TextPairJsonlRecord] = []
  for record in iter_text_pair_jsonl(path):
    records.append(record)
    if limit is not None and len(records) >= limit:
      break
  if not records:
    raise ValueError(f"{Path(path)} contains no text-pair records")
  return tuple(records)


def load_text_pair_samples_jsonl(path: str | Path, *, limit: int | None = None) -> tuple[GuiTextPairSample, ...]:
  return tuple(record.sample for record in load_text_pair_jsonl(path, limit=limit))


def iter_gui_action_jsonl(path: str | Path) -> Iterable[GuiActionJsonlRecord]:
  resolved = Path(path)
  with resolved.open("r", encoding="utf-8") as handle:
    for line_number, raw_line in enumerate(handle, start=1):
      line = raw_line.strip()
      if not line:
        continue
      try:
        payload = json.loads(line)
      except json.JSONDecodeError as exc:
        raise ValueError(f"{resolved}:{line_number}: invalid JSONL record") from exc
      yield _parse_gui_action_jsonl_record(payload, line_number=line_number, path=resolved)


def load_gui_action_jsonl(path: str | Path, *, limit: int | None = None) -> tuple[GuiActionJsonlRecord, ...]:
  if limit is not None and limit <= 0:
    raise ValueError("limit must be positive")
  records: list[GuiActionJsonlRecord] = []
  for record in iter_gui_action_jsonl(path):
    records.append(record)
    if limit is not None and len(records) >= limit:
      break
  if not records:
    raise ValueError(f"{Path(path)} contains no GUI action records")
  return tuple(records)


def load_gui_action_text_pair_samples_jsonl(path: str | Path, *, limit: int | None = None) -> tuple[GuiTextPairSample, ...]:
  return tuple(record.sample.to_text_pair_sample() for record in load_gui_action_jsonl(path, limit=limit))


def _parse_text_pair_jsonl_record(payload: Any, *, line_number: int, path: Path) -> TextPairJsonlRecord:
  if not isinstance(payload, dict):
    raise ValueError(f"{path}:{line_number}: record must be a JSON object")
  if "context_ids" not in payload:
    raise ValueError(f"{path}:{line_number}: missing context_ids")
  if "target_ids" not in payload:
    raise ValueError(f"{path}:{line_number}: missing target_ids")
  context_ids = payload["context_ids"]
  target_ids = payload["target_ids"]
  if not isinstance(context_ids, list):
    raise ValueError(f"{path}:{line_number}: context_ids must be a list")
  if not isinstance(target_ids, list):
    raise ValueError(f"{path}:{line_number}: target_ids must be a list")
  metadata = payload.get("metadata", {})
  if metadata is None:
    metadata = {}
  if not isinstance(metadata, dict):
    raise ValueError(f"{path}:{line_number}: metadata must be an object when provided")
  try:
    sample = GuiTextPairSample.from_sequences(context_ids=context_ids, target_ids=target_ids)
  except (TypeError, ValueError) as exc:
    raise ValueError(f"{path}:{line_number}: {exc}") from exc
  return TextPairJsonlRecord(line_number=line_number, sample=sample, metadata=dict(metadata))


def _parse_gui_action_jsonl_record(payload: Any, *, line_number: int, path: Path) -> GuiActionJsonlRecord:
  if not isinstance(payload, dict):
    raise ValueError(f"{path}:{line_number}: record must be a JSON object")
  task_token_ids = _required_list(payload, "task_ids", line_number=line_number, path=path)
  target_action_ids = _required_list(payload, "target_action_ids", line_number=line_number, path=path)
  action_history_ids = _optional_list(payload, "action_history_ids", line_number=line_number, path=path)
  current_image_ids = _optional_list(payload, "current_image_ids", line_number=line_number, path=path)
  visual_memory_payload = payload.get("visual_memory", [])
  if visual_memory_payload is None:
    visual_memory_payload = []
  if not isinstance(visual_memory_payload, list):
    raise ValueError(f"{path}:{line_number}: visual_memory must be a list when provided")

  visual_memory_slots: list[GuiVisualMemorySlot] = []
  visual_memory_paths: list[str] = []
  for slot_index, slot_payload in enumerate(visual_memory_payload):
    if not isinstance(slot_payload, dict):
      raise ValueError(f"{path}:{line_number}: visual_memory[{slot_index}] must be an object")
    dt_ms = slot_payload.get("dt_ms", 50)
    frame_index = slot_payload.get("frame_index", None)
    try:
      if frame_index is None:
        slot = GuiVisualMemorySlot(dt_ms=dt_ms)
      else:
        slot = GuiVisualMemorySlot(dt_ms=dt_ms, frame_index=frame_index)
    except (TypeError, ValueError) as exc:
      raise ValueError(f"{path}:{line_number}: visual_memory[{slot_index}]: {exc}") from exc
    visual_memory_slots.append(slot)
    path_value = slot_payload.get("path", "")
    if path_value is not None and not isinstance(path_value, str):
      raise ValueError(f"{path}:{line_number}: visual_memory[{slot_index}].path must be a string when provided")
    visual_memory_paths.append(path_value or "")

  native_current_image_path = ""
  native_image_token_id = None
  native_image_token_count: int | None = None
  native_current_image = payload.get("native_current_image", None)
  if native_current_image is not None:
    if not isinstance(native_current_image, dict):
      raise ValueError(f"{path}:{line_number}: native_current_image must be an object when provided")
    native_current_image_path_value = native_current_image.get("path", "")
    if not isinstance(native_current_image_path_value, str) or not native_current_image_path_value:
      raise ValueError(f"{path}:{line_number}: native_current_image.path must be a non-empty string")
    native_current_image_path = native_current_image_path_value
    native_image_token_id_value = native_current_image.get("image_token_id", None)
    if isinstance(native_image_token_id_value, bool) or not isinstance(native_image_token_id_value, int):
      raise ValueError(f"{path}:{line_number}: native_current_image.image_token_id must be an integer")
    native_image_token_id = int(native_image_token_id_value)
    native_image_token_count_value = native_current_image.get("image_token_count", None)
    if native_image_token_count_value is not None:
      if (
        isinstance(native_image_token_count_value, bool)
        or not isinstance(native_image_token_count_value, int)
        or native_image_token_count_value <= 0
      ):
        raise ValueError(f"{path}:{line_number}: native_current_image.image_token_count must be a positive integer")
      native_image_token_count = int(native_image_token_count_value)

  include_current_image_block = payload.get("include_current_image_block", False)
  if not isinstance(include_current_image_block, bool):
    raise ValueError(f"{path}:{line_number}: include_current_image_block must be a boolean when provided")
  if native_current_image is not None:
    if not include_current_image_block:
      raise ValueError(f"{path}:{line_number}: native_current_image requires include_current_image_block=true")
    prompt_image_token_count = sum(1 for token_id in current_image_ids if token_id == native_image_token_id)
    if native_image_token_count is not None and prompt_image_token_count != native_image_token_count:
      raise ValueError(
        f"{path}:{line_number}: current_image_ids must contain exactly "
        f"{native_image_token_count} native image token ids"
      )
    if native_image_token_count is None and prompt_image_token_count <= 0:
      raise ValueError(f"{path}:{line_number}: current_image_ids must contain native image token ids")

  metadata = payload.get("metadata", {})
  if metadata is None:
    metadata = {}
  if not isinstance(metadata, dict):
    raise ValueError(f"{path}:{line_number}: metadata must be an object when provided")

  try:
    sample = GuiActionSupervisedSample.from_sequences(
      task_token_ids=task_token_ids,
      visual_memory_slots=visual_memory_slots,
      visual_memory_paths=visual_memory_paths,
      action_history_token_ids=action_history_ids,
      current_image_token_ids=current_image_ids,
      include_current_image_block=include_current_image_block,
      native_current_image_path=native_current_image_path,
      native_image_token_id=native_image_token_id,
      target_action_ids=target_action_ids,
    )
  except (TypeError, ValueError) as exc:
    raise ValueError(f"{path}:{line_number}: {exc}") from exc
  return GuiActionJsonlRecord(line_number=line_number, sample=sample, metadata=dict(metadata))


def _required_list(payload: dict[str, Any], name: str, *, line_number: int, path: Path) -> list[Any]:
  if name not in payload:
    raise ValueError(f"{path}:{line_number}: missing {name}")
  value = payload[name]
  if not isinstance(value, list):
    raise ValueError(f"{path}:{line_number}: {name} must be a list")
  return value


def _optional_list(payload: dict[str, Any], name: str, *, line_number: int, path: Path) -> list[Any]:
  value = payload.get(name, [])
  if value is None:
    return []
  if not isinstance(value, list):
    raise ValueError(f"{path}:{line_number}: {name} must be a list when provided")
  return value
