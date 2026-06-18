from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

from PIL import Image, ImageDraw, ImageFont


def main() -> int:
  parser = argparse.ArgumentParser(description="Build contact sheets for unannotated recording press-edge frames.")
  parser.add_argument("--session-dir", type=Path, required=True)
  parser.add_argument("--output-prefix", type=Path, required=True)
  parser.add_argument("--start-ms", type=int, required=True)
  parser.add_argument("--end-ms", type=int, required=True)
  parser.add_argument("--cols", type=int, default=4)
  parser.add_argument("--rows", type=int, default=5)
  parser.add_argument("--thumb-width", type=int, default=300)
  parser.add_argument("--thumb-height", type=int, default=170)
  parser.add_argument("--title", type=str, default="")
  args = parser.parse_args()

  root = args.session_dir
  session = _load_json(root / "session.json")
  steps = _load_steps(root / session.get("steps_path", "steps.jsonl"))
  excluded = _training_excluded_ranges(session)
  existing_intents = {int(key) for key in session.get("frame_intent_overrides", {}).keys()}
  candidates = [
    candidate
    for candidate in _iter_press_edge_candidates(steps, excluded=excluded, existing_intents=existing_intents)
    if args.start_ms <= candidate["timestamp_ms"] < args.end_ms
  ]

  args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
  page_size = args.cols * args.rows
  for page_number, start in enumerate(range(0, len(candidates), page_size), start=1):
    page_candidates = candidates[start : start + page_size]
    output_path = args.output_prefix.with_name(f"{args.output_prefix.name}_page_{page_number:02d}.png")
    _write_contact_sheet(
      output_path,
      root=root,
      candidates=page_candidates,
      title=args.title or f"unannotated press_edge candidates {args.start_ms}-{args.end_ms}ms page {page_number}",
      cols=args.cols,
      rows=args.rows,
      thumb_size=(args.thumb_width, args.thumb_height),
    )
  summary_path = args.output_prefix.with_name(f"{args.output_prefix.name}_summary.json")
  summary_path.write_text(
    json.dumps(
      {
        "session_dir": str(root),
        "start_ms": args.start_ms,
        "end_ms": args.end_ms,
        "candidate_count": len(candidates),
        "page_count": math.ceil(len(candidates) / page_size) if page_size > 0 else 0,
      },
      ensure_ascii=False,
      indent=2,
    ),
    encoding="utf-8",
  )
  print(json.dumps({"candidate_count": len(candidates), "summary": str(summary_path)}, ensure_ascii=False))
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


def _iter_press_edge_candidates(
  steps: list[dict[str, Any]],
  *,
  excluded: tuple[tuple[int, int], ...],
  existing_intents: set[int],
) -> Iterable[dict[str, Any]]:
  for current, target in zip(steps, steps[1:]):
    step_index = int(current["step_index"])
    if step_index in existing_intents or _is_excluded(step_index, excluded):
      continue
    current_state = _state(current)
    target_state = _state(target)
    new_keys = sorted(_set_field(target_state, "keys_down") - _set_field(current_state, "keys_down"))
    new_buttons = sorted(_set_field(target_state, "mouse_buttons_down") - _set_field(current_state, "mouse_buttons_down"))
    if not new_keys and not new_buttons:
      continue
    yield {
      "step_index": step_index,
      "timestamp_ms": int(current["timestamp_ms"]),
      "frame_path": str(current["frame"]["path"]),
      "labels": new_keys + new_buttons,
    }


def _write_contact_sheet(
  output_path: Path,
  *,
  root: Path,
  candidates: list[Mapping[str, Any]],
  title: str,
  cols: int,
  rows: int,
  thumb_size: tuple[int, int],
) -> None:
  margin = 18
  gap_x = 16
  gap_y = 40
  title_h = 34
  label_h = 54
  item_w = thumb_size[0]
  item_h = thumb_size[1] + label_h
  width = margin * 2 + cols * item_w + (cols - 1) * gap_x
  height = margin * 2 + title_h + rows * item_h + (rows - 1) * gap_y
  sheet = Image.new("RGB", (width, height), "#F3F6FA")
  draw = ImageDraw.Draw(sheet)
  font = ImageFont.load_default()
  draw.text((margin, margin), title, fill="#1B2430", font=font)
  for offset, candidate in enumerate(candidates):
    row = offset // cols
    col = offset % cols
    x = margin + col * (item_w + gap_x)
    y = margin + title_h + row * (item_h + gap_y)
    frame = Image.open(root / str(candidate["frame_path"])).convert("RGB")
    frame.thumbnail(thumb_size, Image.Resampling.BILINEAR)
    frame_x = x + (thumb_size[0] - frame.width) // 2
    frame_y = y
    sheet.paste(frame, (frame_x, frame_y))
    labels = " ".join(str(label) for label in candidate["labels"])
    timestamp = _format_timestamp(int(candidate["timestamp_ms"]))
    line1 = f"{candidate['step_index']} {timestamp} {labels}"
    line2 = f"frame {candidate['frame_path']}"
    draw.text((x, y + thumb_size[1] + 7), line1, fill="#1B2430", font=font)
    draw.text((x, y + thumb_size[1] + 24), line2, fill="#4D6075", font=font)
  sheet.save(output_path)


def _format_timestamp(timestamp_ms: int) -> str:
  total_seconds = max(0, timestamp_ms // 1000)
  return f"{total_seconds // 60:02d}:{total_seconds % 60:02d}"


if __name__ == "__main__":
  raise SystemExit(main())
