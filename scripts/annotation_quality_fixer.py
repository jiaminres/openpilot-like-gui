from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze and fix input_state quality on annotated frames")
    parser.add_argument("--session-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/dnf_annotation_work"))
    parser.add_argument("--apply-fixes", action="store_true", default=False)
    args = parser.parse_args()

    root = args.session_dir
    session = _load_json(root / "session.json")
    steps = _load_steps(root / session.get("steps_path", "steps.jsonl"))
    frame_intents = session.get("frame_intent_overrides", {})

    issues = []
    fixes_needed = {}

    for step_str, intent_value in sorted(frame_intents.items(), key=lambda x: int(x[0])):
        t = int(step_str)
        if t < 0 or t + 1 >= len(steps):
            continue

        intent_text = str(intent_value.get("text", "")) if isinstance(intent_value, Mapping) else str(intent_value)
        current = steps[t]
        target = steps[t + 1]
        cs = _state(current)
        ts = _state(target)
        new_keys = _keys_set(ts) - _keys_set(cs)
        new_buttons = _buttons_set(ts) - _buttons_set(cs)
        all_target_keys = _keys_set(ts)
        all_target_buttons = _buttons_set(ts)

        ts_ms = int(current.get("timestamp_ms", 0))
        ts_str = f"{ts_ms // 60000:02d}:{ts_ms // 1000 % 60:02d}"

        issue_list = []

        # 1. Redundant ESC + SPACE on intent frame
        if "KEY_ESC" in new_keys and "KEY_SPACE" in new_keys:
            issue_list.append("redundant_esc_space")
            # Fix: Remove SPACE, keep ESC (ESC is typically the primary skip key)
            if args.apply_fixes:
                fixes_needed[step_str] = {
                    "type": "remove_keys",
                    "keys_to_remove": ["KEY_SPACE"],
                    "reason": "Intent frame has ESC+SPACE together, ESC is primary dialog skip",
                }

        # 2. Dialog skip intent without ESC or SPACE
        if ("跳过" in intent_text or "ESC" in intent_text) and "KEY_ESC" not in new_keys and "KEY_SPACE" not in new_keys:
            issue_list.append("dialog_skip_no_esc_space")
            # Can't auto-fix - need to inspect frame to know correct key

        # 3. "点击" intent without MOUSE_LEFT
        if "点击" in intent_text and "MOUSE_LEFT" not in new_buttons:
            issue_list.append("click_intent_no_mouse")

        # 4. Redundant direction keys (LEFT+RIGHT or UP+DOWN together)
        if "KEY_LEFT" in new_keys and "KEY_RIGHT" in new_keys:
            issue_list.append("redundant_left_right")
            if args.apply_fixes:
                fixes_needed[step_str] = {
                    "type": "remove_keys",
                    "keys_to_remove": ["KEY_LEFT"],
                    "reason": "LEFT+RIGHT pressed simultaneously on intent frame",
                }
        if "KEY_UP" in new_keys and "KEY_DOWN" in new_keys:
            issue_list.append("redundant_up_down")
            if args.apply_fixes:
                fixes_needed[step_str] = {
                    "type": "remove_keys",
                    "keys_to_remove": ["KEY_UP"],
                    "reason": "UP+DOWN pressed simultaneously on intent frame",
                }

        # 5. Missing cursor on mouse-intensive frames (out of bounds)
        cursor = ts.get("cursor", {})
        if isinstance(cursor, Mapping):
            cx, cy = cursor.get("x"), cursor.get("y")
            ref_w = cursor.get("reference_width", 1500)
            ref_h = cursor.get("reference_height", 1500)
            if isinstance(cx, (int, float)) and isinstance(cy, (int, float)):
                if cx < -100 or cx > ref_w + 100 or cy < -100 or cy > ref_h + 100:
                    issue_list.append(f"cursor_out_of_bounds_x={cx}_y={cy}")

        if issue_list:
            issues.append({
                "step": t,
                "ts_str": ts_str,
                "intent": intent_text,
                "issues": issue_list,
                "new_keys": sorted(new_keys),
                "new_buttons": sorted(new_buttons),
            })

    # Report
    args.output_dir.mkdir(parents=True, exist_ok=True)

    issue_types = defaultdict(int)
    for iss in issues:
        for i in iss["issues"]:
            issue_types[i] += 1

    report = {
        "total_annotated_frames": len(frame_intents),
        "frames_with_issues": len(issues),
        "issue_distribution": dict(issue_types),
        "samples": issues[:100],
        "fixes_count": len(fixes_needed),
    }

    report_path = args.output_dir / "input_state_quality_report_v3.0.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.apply_fixes and fixes_needed:
        # Apply input_state fixes to steps.jsonl
        _apply_input_fixes(root, session, steps, fixes_needed)
        print(f"Applied {len(fixes_needed)} input_state fixes")
    elif fixes_needed:
        fixes_path = args.output_dir / "input_state_fixes_v3.0.json"
        fixes_path.write_text(json.dumps(fixes_needed, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Found {len(fixes_needed)} fixes available. Use --apply-fixes to apply.")

    print(json.dumps({
        "total_annotated": len(frame_intents),
        "frames_with_issues": len(issues),
        "issue_types": dict(issue_types),
        "fixes_available": len(fixes_needed),
        "report": str(report_path),
    }, ensure_ascii=False, indent=2))
    return 0


def _apply_input_fixes(root: Path, session: dict[str, Any], steps: list[dict[str, Any]],
                       fixes: dict[str, Any]) -> None:
    """Apply input_state fixes by modifying steps.jsonl in place."""
    import time
    steps_path = root / session.get("steps_path", "steps.jsonl")

    # Backup
    backup_path = root / f"steps.jsonl.bak_fix_v3.0_{time.strftime('%Y%m%d_%H%M%S')}"
    import shutil
    shutil.copy2(steps_path, backup_path)

    for step_str, fix in fixes.items():
        t = int(step_str)
        target = steps[t + 1]
        ts = target.get("input_state", {})
        if fix["type"] == "remove_keys":
            keys = list(ts.get("keys_down", []))
            for k in fix["keys_to_remove"]:
                if k in keys:
                    keys.remove(k)
            ts["keys_down"] = keys

    # Rewrite steps.jsonl
    with steps_path.open("w", encoding="utf-8") as f:
        for step in steps:
            f.write(json.dumps(step, ensure_ascii=False, sort_keys=True) + "\n")


def _state(step: Mapping[str, Any]) -> Mapping[str, Any]:
    s = step.get("input_state")
    return s if isinstance(s, Mapping) else {}


def _keys_set(state: Mapping[str, Any]) -> set[str]:
    return {str(k) for k in state.get("keys_down", ())}


def _buttons_set(state: Mapping[str, Any]) -> set[str]:
    return {str(b) for b in state.get("mouse_buttons_down", ())}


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


if __name__ == "__main__":
    raise SystemExit(main())
