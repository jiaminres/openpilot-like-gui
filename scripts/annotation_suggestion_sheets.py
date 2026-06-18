from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from PIL import Image, ImageDraw, ImageFont


# === DNF Game Context Classifier ===
# Understands DNF game phases from keystroke patterns and timing context

def classify_game_context(steps: list[dict[str, Any]], step_idx: int, task_segments: list[dict[str, Any]]) -> str:
    """Classify the game context at a given step."""
    if step_idx < 0 or step_idx >= len(steps) - 1:
        return "unknown"

    current = steps[step_idx]
    target = steps[step_idx + 1]
    cs = _state(current)
    ts = _state(target)
    new_keys = _keys_set(ts) - _keys_set(cs)
    new_buttons = _buttons_set(ts) - _buttons_set(cs)
    task = _segment_for_step(task_segments, step_idx)
    task_text = str(task.get("user_instruction", "")).lower() if task else ""

    # Detect dungeon vs town based on key patterns
    all_keys = _keys_set(ts)
    is_in_combat = bool({"KEY_X", "KEY_Z", "KEY_C", "KEY_V", "KEY_SPACE"} & all_keys)
    is_moving = bool({"KEY_LEFT", "KEY_RIGHT", "KEY_UP", "KEY_DOWN"} & all_keys)

    # Town indicators: mouse-heavy, no combat keys
    mouse_clicks_nearby = 0
    for i in range(max(0, step_idx - 20), min(len(steps) - 1, step_idx + 20)):
        c = steps[i]
        n = steps[i + 1]
        cs2 = _state(c)
        ns2 = _state(n)
        if _buttons_set(ns2) - _buttons_set(cs2):
            mouse_clicks_nearby += 1

    # Dialog context: ESC + SPACE patterns
    if "KEY_ESC" in new_keys and "KEY_SPACE" in new_keys:
        return "dialog_skip_with_confirm"
    if "KEY_ESC" in new_keys:
        # Check if nearby are SPACE/ESC patterns - indicates dialog
        nearby_esc_space = 0
        for i in range(max(0, step_idx - 5), min(len(steps) - 1, step_idx + 5)):
            nk = _keys_set(_state(steps[i + 1])) - _keys_set(_state(steps[i]))
            if "KEY_ESC" in nk or "KEY_SPACE" in nk:
                nearby_esc_space += 1
        if nearby_esc_space >= 3:
            return "dialog_skip"
        return "menu_or_dialog_esc"

    if "KEY_SPACE" in new_keys:
        nearby_esc = 0
        for i in range(max(0, step_idx - 3), min(len(steps) - 1, step_idx + 3)):
            nk = _keys_set(_state(steps[i + 1])) - _keys_set(_state(steps[i]))
            if "KEY_ESC" in nk:
                nearby_esc += 1
        if nearby_esc >= 1:
            return "quest_confirm_or_dialog_advance"
        return "space_press"

    # Mouse click context
    if "MOUSE_LEFT" in new_buttons:
        # Check cursor position to guess what's being clicked
        cursor = ts.get("cursor", {})
        x, y = cursor.get("x", 0), cursor.get("y", 0)
        if x < 400 and y < 200:
            return "click_top_left_ui"
        if x > 1100 and y < 200:
            return "click_top_right_ui"
        if x > 900 and y > 900:
            return "click_bottom_right"
        # Check nearby context
        if mouse_clicks_nearby > 15:
            return "click_ui_navigation"
        return "click_game_area"

    # Combat/movement keys
    attack_keys = {"KEY_X", "KEY_Z", "KEY_C", "KEY_Q", "KEY_E", "KEY_R", "KEY_F", "KEY_G", "KEY_H", "KEY_V"}
    skill_keys = attack_keys & new_keys
    move_keys = {"KEY_LEFT", "KEY_RIGHT", "KEY_UP", "KEY_DOWN"} & new_keys

    if skill_keys and not move_keys:
        return "skill_stand"
    if skill_keys and move_keys:
        return "skill_move"
    if move_keys and not skill_keys:
        if is_in_combat:
            return "move_combat"
        return "move_explore"

    if "KEY_SHIFT" in new_keys:
        return "shift_key"

    return "other_input"


def suggest_intent(steps: list[dict[str, Any]], step_idx: int, task_segments: list[dict[str, Any]]) -> str:
    """Suggest intent annotation based on game context and operation."""
    ctx = classify_game_context(steps, step_idx, task_segments)
    task = _segment_for_step(task_segments, step_idx)
    task_text = str(task.get("user_instruction", "")) if task else ""

    # Check nearby annotations for consistency
    current = steps[step_idx]
    target = steps[step_idx + 1]
    cs = _state(current)
    ts = _state(target)
    new_keys = _keys_set(ts) - _keys_set(cs)
    new_buttons = _buttons_set(ts) - _buttons_set(cs)
    cursor = ts.get("cursor", {})

    suggestions = {
        "dialog_skip_with_confirm": "跳过对话并确认选项",
        "dialog_skip": "跳过对话",
        "menu_or_dialog_esc": "按ESC关闭菜单或对话框",
        "quest_confirm_or_dialog_advance": "确认任务或推进对话",
        "space_press": "按空格确认",
        "click_top_left_ui": "点击界面左上角选项",
        "click_top_right_ui": "点击界面右上角选项",
        "click_bottom_right": "点击右下角确认",
        "click_ui_navigation": "在UI界面中点击选择",
        "click_game_area": "点击游戏区域",
        "skill_stand": "释放技能清怪",
        "skill_move": "移动中释放技能清怪",
        "move_combat": "在战斗中调整位置",
        "move_explore": "进入下个房间",
        "shift_key": "按住Shift",
        "other_input": "",
    }

    base = suggestions.get(ctx, "")

    # Refine based on specific key patterns
    if ctx == "dialog_skip" and "KEY_SPACE" not in new_keys:
        if "任务" in task_text or "NPC" in task_text or "对话" in task_text:
            base = "按ESC跳过对话"
        else:
            base = "关闭当前界面"

    if ctx == "move_explore":
        # Check direction
        if "KEY_RIGHT" in new_keys:
            base = "向右进入下个房间"
        elif "KEY_LEFT" in new_keys:
            base = "向左移动"
        elif "KEY_UP" in new_keys:
            base = "向上进入下个房间"
        elif "KEY_DOWN" in new_keys:
            base = "向下移动"

    if ctx == "skill_stand" or ctx == "skill_move":
        if "KEY_X" in new_keys:
            base = "普通攻击清怪"
        elif "KEY_Z" in new_keys:
            base = "释放技能清怪"

    if ctx == "click_game_area":
        # Check cursor for NPC interaction
        if cursor.get("x", 0) > 500 and cursor.get("y", 0) > 500:
            base = "靠近NPC或交互点"

    return base


def _state(step: Mapping[str, Any]) -> Mapping[str, Any]:
    s = step.get("input_state")
    return s if isinstance(s, Mapping) else {}


def _keys_set(state: Mapping[str, Any]) -> set[str]:
    return {str(k) for k in state.get("keys_down", ())}


def _buttons_set(state: Mapping[str, Any]) -> set[str]:
    return {str(b) for b in state.get("mouse_buttons_down", ())}


def _segment_for_step(segments: Sequence[Mapping[str, Any]], step: int) -> dict[str, Any] | None:
    for seg in segments:
        if int(seg.get("start_step", 0)) <= step < int(seg.get("end_step", 0)):
            return dict(seg)
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate annotation suggestion contact sheets for DNF recording")
    parser.add_argument("--session-dir", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--start-ms", type=int, default=0)
    parser.add_argument("--end-ms", type=int, default=10**12)
    parser.add_argument("--only-unannotated", action="store_true", default=True)
    parser.add_argument("--cols", type=int, default=3)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--thumb-width", type=int, default=200)
    parser.add_argument("--thumb-height", type=int, default=112)
    parser.add_argument("--max-pages", type=int, default=20)
    args = parser.parse_args()

    root = args.session_dir
    session = _load_json(root / "session.json")
    steps = _load_steps(root / session.get("steps_path", "steps.jsonl"))
    frame_intents = session.get("frame_intent_overrides", {})
    task_segments = session.get("task_segments", [])
    training_segments = session.get("training_segments", [])

    excluded = set()
    for seg in training_segments:
        if seg.get("mode") == "exclude":
            for i in range(int(seg["start_step"]), int(seg["end_step"])):
                excluded.add(i)

    # Build candidates
    candidates = []
    for t in range(len(steps) - 1):
        if t in excluded:
            continue
        ts_ms = int(steps[t].get("timestamp_ms", 0))
        if not (args.start_ms <= ts_ms < args.end_ms):
            continue

        current = steps[t]
        target = steps[t + 1]
        cs = _state(current)
        ts = _state(target)
        new_keys = _keys_set(ts) - _keys_set(cs)
        new_buttons = _buttons_set(ts) - _buttons_set(cs)

        if not new_keys and not new_buttons:
            continue

        has_intent = str(t) in frame_intents
        if args.only_unannotated and has_intent:
            continue

        intent_text = ""
        if has_intent:
            override = frame_intents[str(t)]
            intent_text = str(override.get("text", "")) if isinstance(override, Mapping) else str(override)

        suggested = suggest_intent(steps, t, task_segments)

        candidates.append({
            "step_index": t,
            "timestamp_ms": ts_ms,
            "new_keys": sorted(new_keys),
            "new_buttons": sorted(new_buttons),
            "has_intent": has_intent,
            "intent_text": intent_text,
            "suggested_intent": suggested,
            "context": classify_game_context(steps, t, task_segments),
            "cursor": ts.get("cursor"),
        })

    print(f"Found {len(candidates)} candidates for time range {args.start_ms}-{args.end_ms}ms")

    if not candidates:
        return 0

    # Write CSV with suggestions
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_prefix.with_suffix(".csv")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "step_index", "timestamp_ms", "timestamp", "context",
            "new_keys", "new_buttons", "cursor_x", "cursor_y",
            "has_intent", "existing_intent", "suggested_intent",
        ])
        writer.writeheader()
        for c in candidates:
            cur = c["cursor"] or {}
            writer.writerow({
                "step_index": c["step_index"],
                "timestamp_ms": c["timestamp_ms"],
                "timestamp": _format_ts(c["timestamp_ms"]),
                "context": c["context"],
                "new_keys": " ".join(c["new_keys"]),
                "new_buttons": " ".join(c["new_buttons"]),
                "cursor_x": cur.get("x", ""),
                "cursor_y": cur.get("y", ""),
                "has_intent": c["has_intent"],
                "existing_intent": c["intent_text"][:80] if c["has_intent"] else "",
                "suggested_intent": c["suggested_intent"],
            })

    # Generate contact sheets
    page_size = args.cols * args.rows
    pages = 0
    for start in range(0, len(candidates), page_size):
        if args.max_pages > 0 and pages >= args.max_pages:
            break
        page = candidates[start:start + page_size]
        output_path = args.output_prefix.with_name(f"{args.output_prefix.name}_page_{pages + 1:03d}.png")
        _write_contact_sheet(output_path, root=root, steps=steps, candidates=page,
                             cols=args.cols, rows=args.rows,
                             thumb_size=(args.thumb_width, args.thumb_height))
        pages += 1

    print(f"Wrote {pages} contact sheet pages to {args.output_prefix.parent}")
    return 0


def _write_contact_sheet(output_path: Path, *, root: Path, steps: list[dict[str, Any]],
                         candidates: list[dict[str, Any]], cols: int, rows: int,
                         thumb_size: tuple[int, int]) -> None:
    margin = 14
    gap_x = 12
    gap_y = 14
    title_h = 28
    label_h = 70
    item_w = thumb_size[0] + 4
    item_h = thumb_size[1] + label_h
    width = margin * 2 + cols * item_w + (cols - 1) * gap_x
    height = margin * 4 + title_h + rows * item_h + (rows - 1) * gap_y
    sheet = Image.new("RGB", (width, height), "#1E1E2E")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("consola.ttf", 12)
    except Exception:
        font = ImageFont.load_default()
    try:
        font_small = ImageFont.truetype("consola.ttf", 10)
    except Exception:
        font_small = font

    for offset, candidate in enumerate(candidates):
        row = offset // cols
        col = offset % cols
        x = margin + col * (item_w + gap_x)
        y = margin * 2 + title_h + row * (item_h + gap_y)
        step_idx = int(candidate["step_index"])
        ts_str = _format_ts(int(candidate["timestamp_ms"]))

        # Load and render frame
        try:
            frame_path = root / str(steps[step_idx]["frame"]["path"])
            frame = Image.open(frame_path).convert("RGB")
            frame = _make_thumb(frame, thumb_size=thumb_size, cursor=candidate.get("cursor"))
            sheet.paste(frame, (x + 2, y))
            draw.rectangle((x + 2, y, x + 2 + thumb_size[0] - 1, y + thumb_size[1] - 1), outline="#44475A")
        except Exception:
            draw.rectangle((x + 2, y, x + 2 + thumb_size[0] - 1, y + thumb_size[1] - 1), fill="#2A2A3A")

        # Info lines
        keys_str = " ".join(candidate["new_keys"])
        btns_str = " ".join(candidate["new_buttons"])
        action = f"{keys_str} {btns_str}".strip()
        ctx = candidate["context"]
        suggested = candidate["suggested_intent"][:55]

        y_text = y + thumb_size[1] + 3
        draw.text((x, y_text), f"#{step_idx} {ts_str}", fill="#CDD6F4", font=font)
        draw.text((x, y_text + 16), f"{ctx}", fill="#89B4FA", font=font_small)
        draw.text((x, y_text + 30), f"act:{action[:40]}", fill="#A6E3A1", font=font_small)
        if suggested:
            draw.text((x, y_text + 44), f"sug:{suggested}", fill="#F9E2AF", font=font_small)
        if candidate["has_intent"]:
            draw.text((x, y_text + 58), f"EXISTING:{candidate['intent_text'][:45]}", fill="#F38BA8", font=font_small)

    sheet.save(output_path)


def _make_thumb(frame: Image.Image, *, thumb_size: tuple[int, int], cursor: Any) -> Image.Image:
    ow, oh = frame.size
    scale = min(thumb_size[0] / ow, thumb_size[1] / oh)
    ns = (max(1, round(ow * scale)), max(1, round(oh * scale)))
    frame = frame.resize(ns, Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", thumb_size, "#1A1A2E")
    ox = (thumb_size[0] - ns[0]) // 2
    oy = (thumb_size[1] - ns[1]) // 2
    canvas.paste(frame, (ox, oy))
    if isinstance(cursor, Mapping):
        draw = ImageDraw.Draw(canvas)
        cx = ox + cursor.get("x", 0) / cursor.get("reference_width", 1500) * ow * scale
        cy = oy + cursor.get("y", 0) / cursor.get("reference_height", 1500) * oh * scale
        r = 4
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline="#F9E2AF", width=2)
    return canvas


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_steps(path: Path) -> list[dict[str, Any]]:
    steps = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                steps.append(json.loads(line))
    return steps


def _format_ts(ms: int) -> str:
    s = ms // 1000
    return f"{s // 60:02d}:{s % 60:02d}"


if __name__ == "__main__":
    raise SystemExit(main())
