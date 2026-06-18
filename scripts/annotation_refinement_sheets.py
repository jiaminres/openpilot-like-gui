from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

from PIL import Image, ImageDraw, ImageFont


def main() -> int:
  parser = argparse.ArgumentParser(description="Build contact sheets for reviewing existing DNF annotations.")
  parser.add_argument("--session-dir", type=Path, required=True)
  parser.add_argument("--output-prefix", type=Path, required=True)
  parser.add_argument(
    "--mode",
    choices=("coarse", "click", "task-ui", "movement"),
    required=True,
    help="Candidate selector.",
  )
  parser.add_argument("--start-ms", type=int, default=0)
  parser.add_argument("--end-ms", type=int, default=10**12)
  parser.add_argument("--max-count", type=int, default=0)
  parser.add_argument("--stride", type=int, default=1)
  parser.add_argument("--cols", type=int, default=2)
  parser.add_argument("--rows", type=int, default=4)
  parser.add_argument("--thumb-width", type=int, default=220)
  parser.add_argument("--thumb-height", type=int, default=124)
  args = parser.parse_args()

  root = args.session_dir
  session = _load_json(root / "session.json")
  steps = _load_steps(root / session.get("steps_path", "steps.jsonl"))
  excluded = _training_excluded_ranges(session)
  candidates = [
    candidate
    for candidate in _iter_candidates(steps, session, mode=args.mode, excluded=excluded)
    if args.start_ms <= int(candidate["timestamp_ms"]) < args.end_ms
  ]
  if args.stride > 1:
    candidates = candidates[:: args.stride]
  if args.max_count > 0:
    candidates = candidates[: args.max_count]

  args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
  page_size = args.cols * args.rows
  for page_number, start in enumerate(range(0, len(candidates), page_size), start=1):
    page_candidates = candidates[start : start + page_size]
    output_path = args.output_prefix.with_name(f"{args.output_prefix.name}_page_{page_number:02d}.png")
    _write_contact_sheet(
      output_path,
      root=root,
      steps=steps,
      candidates=page_candidates,
      title=f"{args.mode} annotation review page {page_number}",
      cols=args.cols,
      rows=args.rows,
      thumb_size=(args.thumb_width, args.thumb_height),
    )

  csv_path = args.output_prefix.with_suffix(".csv")
  with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
    writer = csv.DictWriter(
      handle,
      fieldnames=[
        "step_index",
        "timestamp",
        "timestamp_ms",
        "new_keys",
        "new_buttons",
        "cursor",
        "target_cursor",
        "text",
        "frame_path",
      ],
    )
    writer.writeheader()
    for candidate in candidates:
      writer.writerow(
        {
          "step_index": candidate["step_index"],
          "timestamp": _format_timestamp(int(candidate["timestamp_ms"]), include_ms=True),
          "timestamp_ms": candidate["timestamp_ms"],
          "new_keys": " ".join(candidate["new_keys"]),
          "new_buttons": " ".join(candidate["new_buttons"]),
          "cursor": _cursor_summary(candidate.get("cursor")),
          "target_cursor": _cursor_summary(candidate.get("target_cursor")),
          "text": candidate["text"],
          "frame_path": candidate["frame_path"],
        }
      )

  summary_path = args.output_prefix.with_name(f"{args.output_prefix.name}_summary.json")
  summary_path.write_text(
    json.dumps(
      {
        "session_dir": str(root),
        "mode": args.mode,
        "start_ms": args.start_ms,
        "end_ms": args.end_ms,
        "candidate_count": len(candidates),
        "page_count": math.ceil(len(candidates) / page_size) if page_size > 0 else 0,
        "csv": str(csv_path),
      },
      ensure_ascii=False,
      indent=2,
    ),
    encoding="utf-8",
  )
  print(json.dumps({"candidate_count": len(candidates), "summary": str(summary_path), "csv": str(csv_path)}, ensure_ascii=False))
  return 0


def _load_json(path: Path) -> dict[str, Any]:
  return json.loads(path.read_text(encoding="utf-8"))


def _load_steps(path: Path) -> list[dict[str, Any]]:
  steps = []
  with path.open("r", encoding="utf-8") as handle:
    for line in handle:
      line = line.strip()
      if line:
        steps.append(json.loads(line))
  return steps


def _training_excluded_ranges(session: Mapping[str, Any]) -> tuple[tuple[int, int], ...]:
  ranges = []
  for segment in session.get("training_segments", ()):
    if not isinstance(segment, Mapping) or segment.get("mode") != "exclude":
      continue
    ranges.append((int(segment["start_step"]), int(segment["end_step"])))
  return tuple(ranges)


def _is_excluded(step_index: int, ranges: Iterable[tuple[int, int]]) -> bool:
  return any(start <= step_index < end for start, end in ranges)


def _state(step: Mapping[str, Any]) -> Mapping[str, Any]:
  state = step.get("input_state")
  return state if isinstance(state, Mapping) else {}


def _set_field(state: Mapping[str, Any], name: str) -> set[str]:
  return {str(item) for item in state.get(name, ())}


def _cursor(state: Mapping[str, Any]) -> Mapping[str, Any] | None:
  cursor = state.get("cursor")
  return cursor if isinstance(cursor, Mapping) else None


def _cursor_summary(cursor: Any) -> str:
  if not isinstance(cursor, Mapping):
    return ""
  return f"{cursor.get('x')},{cursor.get('y')}"


def _intent_text(value: Any) -> str:
  if isinstance(value, Mapping):
    return str(value.get("text", ""))
  return str(value)


def _iter_candidates(
  steps: list[dict[str, Any]],
  session: Mapping[str, Any],
  *,
  mode: str,
  excluded: tuple[tuple[int, int], ...],
) -> Iterable[dict[str, Any]]:
  frame_intents = session.get("frame_intent_overrides", {})
  for key, value in sorted(frame_intents.items(), key=lambda item: int(item[0])):
    step_index = int(key)
    if step_index < 0 or step_index + 1 >= len(steps) or _is_excluded(step_index, excluded):
      continue
    text = _intent_text(value)
    if not _matches_mode(mode, text, steps, step_index):
      continue
    current = steps[step_index]
    target = steps[step_index + 1]
    current_state = _state(current)
    target_state = _state(target)
    yield {
      "step_index": step_index,
      "timestamp_ms": int(current["timestamp_ms"]),
      "frame_path": str(current["frame"]["path"]),
      "text": text,
      "new_keys": sorted(_set_field(target_state, "keys_down") - _set_field(current_state, "keys_down")),
      "new_buttons": sorted(_set_field(target_state, "mouse_buttons_down") - _set_field(current_state, "mouse_buttons_down")),
      "cursor": _cursor(current_state),
      "target_cursor": _cursor(target_state),
    }


def _matches_mode(mode: str, text: str, steps: list[dict[str, Any]], step_index: int) -> bool:
  current_state = _state(steps[step_index])
  target_state = _state(steps[step_index + 1])
  new_keys = _set_field(target_state, "keys_down") - _set_field(current_state, "keys_down")
  new_buttons = _set_field(target_state, "mouse_buttons_down") - _set_field(current_state, "mouse_buttons_down")
  if mode == "coarse":
    return text in {"清怪。", "清怪"}
  if mode == "click":
    return "点击" in text or "MOUSE_LEFT" in new_buttons
  if mode == "task-ui":
    needles = ("任务", "手册", "地图", "NPC", "对话", "剧情", "选项", "接取", "完成")
    return any(needle in text for needle in needles)
  if mode == "movement":
    movement_words = ("进入下个房间", "下个房间", "右上角地图", "地图", "移动", "前进", "探索", "入口", "房间")
    movement_keys = {"KEY_LEFT", "KEY_RIGHT", "KEY_UP", "KEY_DOWN", "KEY_A", "KEY_D", "KEY_W", "KEY_S"}
    attack_keys = {"KEY_X", "KEY_C", "KEY_Z", "KEY_Q", "KEY_E", "KEY_R", "KEY_F", "KEY_G", "KEY_H", "KEY_V"}
    return any(word in text for word in movement_words) or (bool(new_keys & movement_keys) and not bool(new_keys & attack_keys))
  raise ValueError(mode)


def _write_contact_sheet(
  output_path: Path,
  *,
  root: Path,
  steps: list[dict[str, Any]],
  candidates: list[Mapping[str, Any]],
  title: str,
  cols: int,
  rows: int,
  thumb_size: tuple[int, int],
) -> None:
  margin = 18
  gap_x = 18
  gap_y = 30
  title_h = 34
  label_h = 82
  frames_per_candidate = 3
  inner_gap = 5
  item_w = thumb_size[0] * frames_per_candidate + inner_gap * (frames_per_candidate - 1)
  item_h = thumb_size[1] + label_h
  width = margin * 2 + cols * item_w + (cols - 1) * gap_x
  height = margin * 2 + title_h + rows * item_h + (rows - 1) * gap_y
  sheet = Image.new("RGB", (width, height), "#F3F6FA")
  draw = ImageDraw.Draw(sheet)
  font = ImageFont.load_default()
  draw.text((margin, margin), _safe_ascii(title), fill="#1B2430", font=font)

  for offset, candidate in enumerate(candidates):
    row = offset // cols
    col = offset % cols
    x = margin + col * (item_w + gap_x)
    y = margin + title_h + row * (item_h + gap_y)
    step_index = int(candidate["step_index"])
    for neighbor_offset, label in ((-1, "prev"), (0, "mark"), (1, "next")):
      neighbor_index = max(0, min(len(steps) - 1, step_index + neighbor_offset))
      frame = Image.open(root / str(steps[neighbor_index]["frame"]["path"])).convert("RGB")
      frame = _make_thumb_with_cursor(
        frame,
        thumb_size=thumb_size,
        cursor=candidate.get("cursor") if neighbor_offset == 0 else None,
        target_cursor=candidate.get("target_cursor") if neighbor_offset in (0, 1) else None,
      )
      frame_x = x + (neighbor_offset + 1) * (thumb_size[0] + inner_gap)
      sheet.paste(frame, (frame_x, y))
      draw.rectangle((frame_x, y, frame_x + thumb_size[0] - 1, y + thumb_size[1] - 1), outline="#61758A")
      draw.text((frame_x + 4, y + 4), label, fill="#FFFFFF", font=font)

    timestamp = _format_timestamp(int(candidate["timestamp_ms"]), include_ms=True)
    action = " ".join(list(candidate["new_keys"]) + list(candidate["new_buttons"]))
    draw.text((x, y + thumb_size[1] + 7), _safe_ascii(f"{step_index} {timestamp} {action}"), fill="#1B2430", font=font)
    draw.text(
      (x, y + thumb_size[1] + 24),
      _safe_ascii(f"cur {candidate.get('cursor') and _cursor_summary(candidate.get('cursor'))} -> {candidate.get('target_cursor') and _cursor_summary(candidate.get('target_cursor'))}"),
      fill="#4D6075",
      font=font,
    )
    draw.text((x, y + thumb_size[1] + 41), _safe_ascii(str(candidate["text"])[:92]), fill="#4D6075", font=font)

  sheet.save(output_path)


def _make_thumb_with_cursor(
  frame: Image.Image,
  *,
  thumb_size: tuple[int, int],
  cursor: Any,
  target_cursor: Any,
) -> Image.Image:
  original_w, original_h = frame.size
  scale = min(thumb_size[0] / original_w, thumb_size[1] / original_h)
  new_size = (max(1, round(original_w * scale)), max(1, round(original_h * scale)))
  frame = frame.resize(new_size, Image.Resampling.BILINEAR)
  canvas = Image.new("RGB", thumb_size, "#0E1726")
  offset = ((thumb_size[0] - new_size[0]) // 2, (thumb_size[1] - new_size[1]) // 2)
  canvas.paste(frame, offset)
  draw = ImageDraw.Draw(canvas)
  _draw_cursor(draw, cursor, original_size=(original_w, original_h), scale=scale, offset=offset, color="#FFD84A")
  _draw_cursor(draw, target_cursor, original_size=(original_w, original_h), scale=scale, offset=offset, color="#FF304F")
  return canvas


def _draw_cursor(
  draw: ImageDraw.ImageDraw,
  cursor: Any,
  *,
  original_size: tuple[int, int],
  scale: float,
  offset: tuple[int, int],
  color: str,
) -> None:
  if not isinstance(cursor, Mapping):
    return
  x = cursor.get("x")
  y = cursor.get("y")
  ref_w = cursor.get("reference_width", 1500) or 1500
  ref_h = cursor.get("reference_height", 1500) or 1500
  if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
    return
  px = offset[0] + x / ref_w * original_size[0] * scale
  py = offset[1] + y / ref_h * original_size[1] * scale
  r = 5
  draw.line((px - r, py, px + r, py), fill=color, width=2)
  draw.line((px, py - r, px, py + r), fill=color, width=2)
  draw.ellipse((px - r, py - r, px + r, py + r), outline=color, width=2)


def _safe_ascii(text: str) -> str:
  return text.encode("ascii", errors="backslashreplace").decode("ascii")


def _format_timestamp(timestamp_ms: int, *, include_ms: bool = False) -> str:
  total_seconds = max(0, timestamp_ms // 1000)
  if include_ms:
    return f"{total_seconds // 60:02d}:{total_seconds % 60:02d}.{timestamp_ms % 1000:03d}"
  return f"{total_seconds // 60:02d}:{total_seconds % 60:02d}"


if __name__ == "__main__":
  raise SystemExit(main())
