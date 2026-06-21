from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

# GuiActionSupervisedSample 是 GUI action JSONL 解析后的训练样本。
from guipilot.data.gui_action import GuiActionSupervisedSample

# GuiTextPairSample 是通用 context/target 训练样本。
from guipilot.data.text_pair import GuiTextPairSample

# GuiVisualMemorySlot 保存历史视觉 memory 的时间间隔和帧序号。
from guipilot.inference.prompt import GuiVisualMemorySlot


@dataclass(frozen=True, slots=True)
class TextPairJsonlRecord:
  # line_number 保存原始 JSONL 行号，用于错误报告和定位数据。
  line_number: int

  # sample 是解析后的通用 text-pair 样本。
  sample: GuiTextPairSample

  # metadata 保留文件中的附加信息，不直接参与训练张量构造。
  metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class GuiActionJsonlRecord:
  # line_number 保存原始 JSONL 行号。
  line_number: int

  # sample 是解析后的 GUI action 监督样本。
  sample: GuiActionSupervisedSample

  # metadata 保留标注、session、训练有效性等附加信息。
  metadata: dict[str, Any]


def iter_text_pair_jsonl(path: str | Path) -> Iterable[TextPairJsonlRecord]:
  # resolved 是待读取的 JSONL 文件路径。
  resolved = Path(path)

  # 逐行流式读取，避免大数据文件一次性载入内存。
  with resolved.open("r", encoding="utf-8") as handle:
    for line_number, raw_line in enumerate(handle, start=1):
      # 空行跳过，便于人工编辑文件。
      line = raw_line.strip()
      if not line:
        continue

      # 每一行必须是完整 JSON 对象。
      try:
        payload = json.loads(line)
      except json.JSONDecodeError as exc:
        raise ValueError(f"{resolved}:{line_number}: invalid JSONL record") from exc

      # 解析并带上行号。
      yield _parse_text_pair_jsonl_record(payload, line_number=line_number, path=resolved)


def load_text_pair_jsonl(path: str | Path, *, limit: int | None = None) -> tuple[TextPairJsonlRecord, ...]:
  # limit 若提供，必须为正数。
  if limit is not None and limit <= 0:
    raise ValueError("limit must be positive")

  # 收集最多 limit 条记录。
  records: list[TextPairJsonlRecord] = []
  for record in iter_text_pair_jsonl(path):
    records.append(record)
    if limit is not None and len(records) >= limit:
      break

  # 空文件或全空行不是有效数据集。
  if not records:
    raise ValueError(f"{Path(path)} contains no text-pair records")
  return tuple(records)


def load_text_pair_samples_jsonl(path: str | Path, *, limit: int | None = None) -> tuple[GuiTextPairSample, ...]:
  # 只返回 sample，丢弃行号和 metadata。
  return tuple(record.sample for record in load_text_pair_jsonl(path, limit=limit))


def iter_gui_action_jsonl(path: str | Path) -> Iterable[GuiActionJsonlRecord]:
  # resolved 是 GUI action JSONL 文件路径。
  resolved = Path(path)

  # 逐行解析，错误信息携带文件名和行号。
  with resolved.open("r", encoding="utf-8") as handle:
    for line_number, raw_line in enumerate(handle, start=1):
      # 空行跳过。
      line = raw_line.strip()
      if not line:
        continue

      # 每行必须是合法 JSON。
      try:
        payload = json.loads(line)
      except json.JSONDecodeError as exc:
        raise ValueError(f"{resolved}:{line_number}: invalid JSONL record") from exc

      # 转成 GuiActionJsonlRecord。
      yield _parse_gui_action_jsonl_record(payload, line_number=line_number, path=resolved)


def load_gui_action_jsonl(path: str | Path, *, limit: int | None = None) -> tuple[GuiActionJsonlRecord, ...]:
  # limit 若提供，必须为正数。
  if limit is not None and limit <= 0:
    raise ValueError("limit must be positive")

  # 收集最多 limit 条 GUI action 记录。
  records: list[GuiActionJsonlRecord] = []
  for record in iter_gui_action_jsonl(path):
    records.append(record)
    if limit is not None and len(records) >= limit:
      break

  # 没有有效记录时直接失败，避免训练器拿到空数据。
  if not records:
    raise ValueError(f"{Path(path)} contains no GUI action records")
  return tuple(records)


def load_gui_action_text_pair_samples_jsonl(path: str | Path, *, limit: int | None = None) -> tuple[GuiTextPairSample, ...]:
  # GUI action 样本可以退化为 text_pair 样本，供通用训练路径消费。
  return tuple(record.sample.to_text_pair_sample() for record in load_gui_action_jsonl(path, limit=limit))


def _parse_text_pair_jsonl_record(payload: Any, *, line_number: int, path: Path) -> TextPairJsonlRecord:
  # text-pair 记录必须是 JSON object。
  if not isinstance(payload, dict):
    raise ValueError(f"{path}:{line_number}: record must be a JSON object")

  # context_ids 是模型上下文 token。
  if "context_ids" not in payload:
    raise ValueError(f"{path}:{line_number}: missing context_ids")

  # target_ids 是监督 target token。
  if "target_ids" not in payload:
    raise ValueError(f"{path}:{line_number}: missing target_ids")

  # 提取并检查两个必需列表字段。
  context_ids = payload["context_ids"]
  target_ids = payload["target_ids"]
  if not isinstance(context_ids, list):
    raise ValueError(f"{path}:{line_number}: context_ids must be a list")
  if not isinstance(target_ids, list):
    raise ValueError(f"{path}:{line_number}: target_ids must be a list")

  # metadata 可选；None 视为空对象。
  metadata = payload.get("metadata", {})
  if metadata is None:
    metadata = {}
  if not isinstance(metadata, dict):
    raise ValueError(f"{path}:{line_number}: metadata must be an object when provided")

  # 交给 GuiTextPairSample 做 token 类型和值校验。
  try:
    sample = GuiTextPairSample.from_sequences(context_ids=context_ids, target_ids=target_ids)
  except (TypeError, ValueError) as exc:
    raise ValueError(f"{path}:{line_number}: {exc}") from exc

  # 返回带行号的不可变记录。
  return TextPairJsonlRecord(line_number=line_number, sample=sample, metadata=dict(metadata))


def _parse_gui_action_jsonl_record(payload: Any, *, line_number: int, path: Path) -> GuiActionJsonlRecord:
  # GUI action 记录必须是 JSON object。
  if not isinstance(payload, dict):
    raise ValueError(f"{path}:{line_number}: record must be a JSON object")

  # task_ids 和 target_action_ids 是必需字段。
  task_token_ids = _required_list(payload, "task_ids", line_number=line_number, path=path)
  target_action_ids = _required_list(payload, "target_action_ids", line_number=line_number, path=path)

  # 历史 action 和当前图像 token 是可选字段。
  action_history_ids = _optional_list(payload, "action_history_ids", line_number=line_number, path=path)
  current_image_ids = _optional_list(payload, "current_image_ids", line_number=line_number, path=path)

  # visual_memory 是可选历史视觉 slot 列表。
  visual_memory_payload = payload.get("visual_memory", [])
  if visual_memory_payload is None:
    visual_memory_payload = []
  if not isinstance(visual_memory_payload, list):
    raise ValueError(f"{path}:{line_number}: visual_memory must be a list when provided")

  # visual_memory_slots 写入 prompt；visual_memory_paths 写入样本加载路径。
  visual_memory_slots: list[GuiVisualMemorySlot] = []
  visual_memory_paths: list[str] = []
  for slot_index, slot_payload in enumerate(visual_memory_payload):
    # 每个 slot 必须是 object。
    if not isinstance(slot_payload, dict):
      raise ValueError(f"{path}:{line_number}: visual_memory[{slot_index}] must be an object")

    # dt_ms 默认 50ms；frame_index 可选。
    dt_ms = slot_payload.get("dt_ms", 50)
    frame_index = slot_payload.get("frame_index", None)

    # GuiVisualMemorySlot 自身会校验 dt/frame_index。
    try:
      if frame_index is None:
        slot = GuiVisualMemorySlot(dt_ms=dt_ms)
      else:
        slot = GuiVisualMemorySlot(dt_ms=dt_ms, frame_index=frame_index)
    except (TypeError, ValueError) as exc:
      raise ValueError(f"{path}:{line_number}: visual_memory[{slot_index}]: {exc}") from exc
    visual_memory_slots.append(slot)

    # path 是可选字符串；空表示只有 prompt memory pad，没有磁盘 clip。
    path_value = slot_payload.get("path", "")
    if path_value is not None and not isinstance(path_value, str):
      raise ValueError(f"{path}:{line_number}: visual_memory[{slot_index}].path must be a string when provided")
    visual_memory_paths.append(path_value or "")

  # native_current_image 描述 Qwen 原生当前图像输入。
  native_current_image_path = ""
  native_image_token_id = None
  native_image_token_count: int | None = None
  native_current_image = payload.get("native_current_image", None)
  if native_current_image is not None:
    # native_current_image 必须是 object。
    if not isinstance(native_current_image, dict):
      raise ValueError(f"{path}:{line_number}: native_current_image must be an object when provided")

    # path 必须是非空字符串。
    native_current_image_path_value = native_current_image.get("path", "")
    if not isinstance(native_current_image_path_value, str) or not native_current_image_path_value:
      raise ValueError(f"{path}:{line_number}: native_current_image.path must be a non-empty string")
    native_current_image_path = native_current_image_path_value

    # image_token_id 必须是整数，不能是 bool。
    native_image_token_id_value = native_current_image.get("image_token_id", None)
    if isinstance(native_image_token_id_value, bool) or not isinstance(native_image_token_id_value, int):
      raise ValueError(f"{path}:{line_number}: native_current_image.image_token_id must be an integer")
    native_image_token_id = int(native_image_token_id_value)

    # image_token_count 可选；提供时用于校验 current_image_ids 中占位 token 数量。
    native_image_token_count_value = native_current_image.get("image_token_count", None)
    if native_image_token_count_value is not None:
      if (
        isinstance(native_image_token_count_value, bool)
        or not isinstance(native_image_token_count_value, int)
        or native_image_token_count_value <= 0
      ):
        raise ValueError(f"{path}:{line_number}: native_current_image.image_token_count must be a positive integer")
      native_image_token_count = int(native_image_token_count_value)

  # include_current_image_block 控制 prompt 是否包含当前图像块。
  include_current_image_block = payload.get("include_current_image_block", False)
  if not isinstance(include_current_image_block, bool):
    raise ValueError(f"{path}:{line_number}: include_current_image_block must be a boolean when provided")

  # native current image 必须配套 current image block。
  if native_current_image is not None:
    if not include_current_image_block:
      raise ValueError(f"{path}:{line_number}: native_current_image requires include_current_image_block=true")

    # prompt 中 image token 个数必须和 metadata 声明一致。
    prompt_image_token_count = sum(1 for token_id in current_image_ids if token_id == native_image_token_id)
    if native_image_token_count is not None and prompt_image_token_count != native_image_token_count:
      raise ValueError(
        f"{path}:{line_number}: current_image_ids must contain exactly "
        f"{native_image_token_count} native image token ids"
      )
    if native_image_token_count is None and prompt_image_token_count <= 0:
      raise ValueError(f"{path}:{line_number}: current_image_ids must contain native image token ids")

  # metadata 可选；None 视为空对象。
  metadata = payload.get("metadata", {})
  if metadata is None:
    metadata = {}
  if not isinstance(metadata, dict):
    raise ValueError(f"{path}:{line_number}: metadata must be an object when provided")

  # 交给 GuiActionSupervisedSample 统一构造 prompt 和校验 target action。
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

  # 返回带行号和 metadata 的记录。
  return GuiActionJsonlRecord(line_number=line_number, sample=sample, metadata=dict(metadata))


def _required_list(payload: dict[str, Any], name: str, *, line_number: int, path: Path) -> list[Any]:
  # 必需字段缺失直接报错。
  if name not in payload:
    raise ValueError(f"{path}:{line_number}: missing {name}")

  # 字段必须是 JSON list。
  value = payload[name]
  if not isinstance(value, list):
    raise ValueError(f"{path}:{line_number}: {name} must be a list")
  return value


def _optional_list(payload: dict[str, Any], name: str, *, line_number: int, path: Path) -> list[Any]:
  # 可选 list 字段缺省为 []。
  value = payload.get(name, [])

  # None 也按空列表处理，方便 JSON 生成端省略内容。
  if value is None:
    return []

  # 如果提供，必须是 list。
  if not isinstance(value, list):
    raise ValueError(f"{path}:{line_number}: {name} must be a list when provided")
  return value
