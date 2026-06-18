from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any


def main() -> int:
    parser = argparse.ArgumentParser(description="Build intent_segments for DNF dungeon clearing phases")
    parser.add_argument("--session-dir", type=Path, required=True)
    parser.add_argument("--output-batch", type=Path, required=True)
    parser.add_argument("--apply", action="store_true", default=False)
    args = parser.parse_args()

    root = args.session_dir
    session = _load_json(root / "session.json")
    steps = _load_steps(root / session.get("steps_path", "steps.jsonl"))
    task_segments = session.get("task_segments", [])

    # Identify dungeon clearing segments and generate intent_segments
    intent_segments = []

    for task in task_segments:
        start = int(task["start_step"])
        end = int(task["end_step"])
        task_text = str(task.get("user_instruction", ""))
        task_id = str(task.get("task_id", ""))

        # Count attack keys in this task range to determine if it's dungeon clearing
        attack_count = 0
        move_count = 0
        mouse_count = 0
        esc_count = 0
        for t in range(start, min(end, len(steps) - 1)):
            s = steps[t]
            ns = steps[t + 1]
            cs = _state(s)
            ts = _state(ns)
            new_keys = _keys_set(ts) - _keys_set(cs)
            new_buttons = _buttons_set(ts) - _buttons_set(cs)
            attack_keys = {"KEY_X", "KEY_Z", "KEY_C", "KEY_Q", "KEY_W", "KEY_E", "KEY_R",
                          "KEY_A", "KEY_S", "KEY_D", "KEY_F", "KEY_G", "KEY_H", "KEY_V"}
            move_keys = {"KEY_LEFT", "KEY_RIGHT", "KEY_UP", "KEY_DOWN"}
            if new_keys & attack_keys:
                attack_count += 1
            if new_keys & move_keys:
                move_count += 1
            if "MOUSE_LEFT" in new_buttons:
                mouse_count += 1
            if "KEY_ESC" in new_keys:
                esc_count += 1

        total_presses = attack_count + move_count + mouse_count + esc_count
        if total_presses < 5:
            continue

        attack_pct = attack_count / total_presses * 100 if total_presses > 0 else 0
        move_pct = move_count / total_presses * 100 if total_presses > 0 else 0

        # Classify task segment type
        if attack_pct > 20 or move_pct > 50:
            # Dungeon clearing segment
            if "地下城" in task_text or "副本" in task_text or "刷图" in task_text:
                intent_segments.append({
                    "intent_id": f"intent_dungeon_{task_id}",
                    "start_step": start,
                    "end_step": end,
                    "text": "在地下城中清怪、拾取金币并推进房间",
                    "source": "auto",
                    "confidence": 0.9,
                    "notes": f"Auto-generated dungeon clearing intent segment. attacks={attack_count} moves={move_count}",
                })
            elif "任务" in task_text and (attack_pct > 20):
                intent_segments.append({
                    "intent_id": f"intent_quest_dungeon_{task_id}",
                    "start_step": start,
                    "end_step": end,
                    "text": "接取任务后进入地下城清怪并完成目标",
                    "source": "auto",
                    "confidence": 0.85,
                    "notes": f"Auto-generated quest dungeon intent segment. attacks={attack_count} moves={move_count}",
                })

        elif "对话" in task_text or "NPC" in task_text or "任务" in task_text:
            if esc_count > 10:
                intent_segments.append({
                    "intent_id": f"intent_dialog_{task_id}",
                    "start_step": start,
                    "end_step": end,
                    "text": "与NPC对话、跳过对话并完成任务交接",
                    "source": "auto",
                    "confidence": 0.85,
                    "notes": f"Auto-generated dialog intent segment. esc={esc_count}",
                })

        elif "装备" in task_text or "背包" in task_text or "整理" in task_text:
            intent_segments.append({
                "intent_id": f"intent_equip_{task_id}",
                "start_step": start,
                "end_step": end,
                "text": "整理背包和装备，优先保留高名望装备",
                "source": "auto",
                "confidence": 0.85,
                "notes": f"Auto-generated equipment management intent segment. mouse={mouse_count}",
            })

        elif "城镇" in task_text or "地图" in task_text or "选择" in task_text:
            intent_segments.append({
                "intent_id": f"intent_town_{task_id}",
                "start_step": start,
                "end_step": end,
                "text": "在城镇中选择地下城、查看任务手册或使用地图传送",
                "source": "auto",
                "confidence": 0.8,
                "notes": f"Auto-generated town navigation intent segment.",
            })

    # Write batch
    args.output_batch.parent.mkdir(parents=True, exist_ok=True)
    batch = {
        "description": "Auto-generated intent_segments for DNF recording",
        "session_dir": str(root),
        "intent_segments": intent_segments,
    }
    args.output_batch.write_text(json.dumps(batch, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Generated {len(intent_segments)} intent_segments")
    for seg in intent_segments:
        start_s = int(seg["start_step"]) * 130 // 1000
        end_s = int(seg["end_step"]) * 130 // 1000
        print(f"  {seg['intent_id']}: [{seg['start_step']}, {seg['end_step']}) "
              f"~{start_s//60:02d}:{start_s%60:02d}-{end_s//60:02d}:{end_s%60:02d} => {seg['text'][:60]}")

    if args.apply:
        # Apply to session.json
        session_path = root / "session.json"
        backup_path = root / f"session.json.bak_intent_segments_v3.0_{time.strftime('%Y%m%d_%H%M%S')}"
        import shutil
        shutil.copy2(session_path, backup_path)
        session["intent_segments"] = intent_segments
        session_path.write_text(json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Applied {len(intent_segments)} intent_segments to session.json (backup: {backup_path})")

    return 0


def _state(step: dict[str, Any]) -> dict[str, Any]:
    s = step.get("input_state")
    return s if isinstance(s, dict) else {}


def _keys_set(state: dict[str, Any]) -> set[str]:
    return {str(k) for k in state.get("keys_down", ())}


def _buttons_set(state: dict[str, Any]) -> set[str]:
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
