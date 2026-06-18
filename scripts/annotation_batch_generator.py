from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate high-quality intent annotations for DNF recording")
    parser.add_argument("--session-dir", type=Path, required=True)
    parser.add_argument("--output-batch", type=Path, required=True)
    parser.add_argument("--start-ms", type=int, default=0)
    parser.add_argument("--end-ms", type=int, default=10**12)
    parser.add_argument("--only-unannotated", action="store_true", default=True)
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

    # Build context windows for better understanding
    annotations = {}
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
            continue  # Not a press_edge

        if args.only_unannotated and str(t) in frame_intents:
            continue  # Already annotated

        # Get task context
        task = _segment_for_step(task_segments, t)
        task_text = str(task.get("user_instruction", "")) if task else ""

        # Build adjacent context window
        prev_keys = _keys_set(cs)
        all_new_keys = _keys_set(ts)
        cursor = ts.get("cursor", {})

        # Classify and generate precise annotation
        intent = _classify_and_annotate(
            step_idx=t, ts_ms=ts_ms,
            new_keys=new_keys, new_buttons=new_buttons,
            all_held_keys=all_new_keys, prev_keys=prev_keys,
            cursor=cursor, steps=steps, task_text=task_text,
            task_segments=task_segments,
        )
        if intent:
            annotations[str(t)] = {"text": intent, "mode": "text"}

    # Write batch
    args.output_batch.parent.mkdir(parents=True, exist_ok=True)
    batch = {
        "description": f"DNF intent annotation batch for {args.start_ms}-{args.end_ms}ms",
        "session_dir": str(root),
        "frame_intent_overrides": annotations,
    }
    args.output_batch.write_text(json.dumps(batch, ensure_ascii=False, indent=2), encoding="utf-8")

    # Statistics
    intent_dist = defaultdict(int)
    for v in annotations.values():
        intent_dist[v["text"]] += 1

    print(json.dumps({
        "total_annotations": len(annotations),
        "unique_intents": len(intent_dist),
        "top_intents": sorted(intent_dist.items(), key=lambda x: -x[1])[:20],
        "output": str(args.output_batch),
    }, ensure_ascii=False, indent=2))
    return 0


def _classify_and_annotate(
    *, step_idx: int, ts_ms: int,
    new_keys: set[str], new_buttons: set[str],
    all_held_keys: set[str], prev_keys: set[str],
    cursor: Mapping[str, Any], steps: list[dict[str, Any]],
    task_text: str, task_segments: list[dict[str, Any]],
) -> str:
    """Generate precise intent annotation based on full game context."""

    # === TOWN / UI / PREPARATION PHASES ===

    # Mouse click in character/skill UI (cursor in middle area, no combat keys held)
    if "MOUSE_LEFT" in new_buttons and not ("KEY_X" in all_held_keys or "KEY_Z" in all_held_keys):
        cx, cy = cursor.get("x", 750), cursor.get("y", 750)

        # Character select / skill tree area (top-left quadrant)
        if cx < 500 and cy < 500:
            # Very early recording - character/role selection
            if step_idx < 400:
                return "选择角色并进入游戏"
            return "在角色界面中点击选择"

        # Skill tree management (middle area, lots of consecutive clicks)
        if 400 <= cx <= 900 and 600 <= cy <= 1500:
            # Look at nearby frames for pattern
            nearby_clicks = 0
            for i in range(max(0, step_idx - 30), min(len(steps) - 1, step_idx + 30)):
                if i == step_idx:
                    continue
                ns = _state(steps[i + 1])
                s = _state(steps[i])
                if "MOUSE_LEFT" in (_buttons_set(ns) - _buttons_set(s)):
                    nearby_clicks += 1

            if nearby_clicks >= 8:
                if step_idx < 300:
                    return "在技能树界面自动加点，强化角色技能"
                return "在技能栏中调整或学习技能"

            if cy > 1200:
                return "确认技能加点并保存"
            return "点击技能树界面操作"

        # Quest board / dungeon selection (left-side list area)
        if cx < 500 and 400 <= cy <= 800:
            if "KEY_ESC" in new_keys:
                return "按ESC关闭任务手册"

            # Check if nearby ESC+SPACE patterns
            nearby_esc = sum(1 for i in range(max(0, step_idx - 10), min(len(steps) - 1, step_idx + 10))
                           if "KEY_ESC" in (_keys_set(_state(steps[i + 1])) - _keys_set(_state(steps[i]))))
            if nearby_esc >= 2:
                return "在任务手册中选择并确认主线任务"

            if step_idx < 600:
                return "在任务面板中选择当前主线任务"
            return "在城镇中点击任务入口或NPC"

        # Bottom-right area - confirm buttons
        if cx > 800 and cy > 1000:
            return "确认选择并进入地下城"

        # General UI clicks in town
        if step_idx < 500:
            return "在角色准备界面中点击操作"
        return "在城镇界面中操作"

    # === QUEST / DIALOG INTERACTIONS ===

    # ESC = dialog skip or menu close
    if "KEY_ESC" in new_keys:
        # ESC+SPACE simultaneous = aggressive dialog skip
        if "KEY_SPACE" in new_keys:
            return "跳过对话并确认选项"

        # Check nearby context: frequent ESC+SPACE = dialog phase
        nearby_esc_space = 0
        nearby_attack = 0
        for i in range(max(0, step_idx - 6), min(len(steps) - 1, step_idx + 6)):
            nk = _keys_set(_state(steps[i + 1])) - _keys_set(_state(steps[i]))
            if "KEY_ESC" in nk or "KEY_SPACE" in nk:
                nearby_esc_space += 1
            if nk & {"KEY_X", "KEY_Z", "KEY_C"}:
                nearby_attack += 1

        # Town/NPC dialog area
        if nearby_esc_space >= 4:
            return "跳过NPC对话"

        # After dungeon: close result/settlement screen
        if "结算" in task_text or "回城" in task_text:
            return "按ESC关闭地下城结算界面"

        # In dungeon but not attacking - likely menu
        if nearby_attack >= 2:
            return "按ESC关闭战斗中的弹窗"

        # Quest panel close
        if step_idx < 1000:
            return "按ESC关闭任务面板或菜单"

        return "按ESC关闭当前界面"

    # SPACE = confirm quest, advance dialog, or enter dungeon
    if "KEY_SPACE" in new_keys:
        nearby_esc = sum(1 for i in range(max(0, step_idx - 4), min(len(steps) - 1, step_idx + 4))
                        if "KEY_ESC" in (_keys_set(_state(steps[i + 1])) - _keys_set(_state(steps[i]))))

        if nearby_esc >= 2:
            return "确认任务或推进NPC对话"

        # Check if entering dungeon (common pattern: mouse select then SPACE to enter)
        nearby_mouse = sum(1 for i in range(max(0, step_idx - 15), step_idx)
                          if "MOUSE_LEFT" in (_buttons_set(_state(steps[i + 1])) - _buttons_set(_state(steps[i]))))
        if nearby_mouse >= 1:
            return "确认选择并进入地下城"

        return "按空格确认当前选项"

    # === DUNGEON COMBAT PHASE ===

    attack_keys = {"KEY_X", "KEY_Z", "KEY_C", "KEY_Q", "KEY_W", "KEY_E", "KEY_R",
                   "KEY_A", "KEY_S", "KEY_D", "KEY_F", "KEY_G", "KEY_H", "KEY_V", "KEY_T"}
    move_keys = {"KEY_LEFT", "KEY_RIGHT", "KEY_UP", "KEY_DOWN"}
    skill_hit = (new_keys & attack_keys)
    move_hit = (new_keys & move_keys)

    # Pure skill usage (standing still)
    if skill_hit and not move_hit:
        if "KEY_X" in new_keys:
            return "普通攻击清怪"
        if "KEY_Z" in new_keys:
            return "释放技能清怪"
        if "KEY_C" in new_keys:
            return "释放技能清怪"
        if "KEY_S" in new_keys:
            return "释放技能清怪"
        if "KEY_R" in new_keys:
            return "释放技能清怪"
        if "KEY_D" in new_keys:
            return "释放技能清怪"
        if "KEY_Q" in new_keys:
            return "释放技能清怪"
        if "KEY_F" in new_keys:
            return "释放技能清怪"
        if "KEY_G" in new_keys:
            return "释放技能清怪"
        if "KEY_H" in new_keys:
            return "释放技能清怪"
        if "KEY_V" in new_keys:
            return "释放技能清怪"
        if "KEY_T" in new_keys:
            return "释放技能清怪"
        if "KEY_A" in new_keys:
            return "释放技能清怪"
        if "KEY_E" in new_keys:
            return "释放技能清怪"
        if "KEY_W" in new_keys:
            return "释放技能清怪"
        skill_name = ", ".join(sorted(skill_hit))
        return f"释放技能清怪"

    # Skill + movement simultaneously
    if skill_hit and move_hit:
        dirs = {"KEY_RIGHT": "右", "KEY_LEFT": "左", "KEY_UP": "上", "KEY_DOWN": "下"}
        dir_str = "+".join(dirs.get(k, k) for k in sorted(move_hit))
        return f"向{dir_str}移动并释放技能清怪"

    # Pure movement with combat keys held
    if move_hit and (attack_keys & all_held_keys):
        if "KEY_RIGHT" in new_keys:
            return "在战斗中向右调整位置"
        if "KEY_LEFT" in new_keys:
            return "在战斗中向左调整位置"
        if "KEY_UP" in new_keys:
            return "在战斗中向上调整位置"
        if "KEY_DOWN" in new_keys:
            return "在战斗中向下调整位置"
        return "在战斗中调整位置"

    # Pure movement - dungeon exploration
    if move_hit:
        # Check if this is a room transition or just small positioning
        # Room transitions: consecutive same-direction movements, longer holds
        same_dir_steps = 0
        primary_key = next(iter(move_hit))
        for i in range(step_idx, min(len(steps) - 1, step_idx + 15)):
            nk = _keys_set(_state(steps[i + 1])) - _keys_set(_state(steps[i]))
            if primary_key in nk:
                same_dir_steps += 1
            elif nk & attack_keys:
                same_dir_steps = 0
                break

        # Determine whether dungeon or town
        nearby_attacks = sum(1 for i in range(max(0, step_idx - 40), min(len(steps) - 1, step_idx + 40))
                            if (_keys_set(_state(steps[i + 1])) - _keys_set(_state(steps[i]))) & attack_keys)

        is_dungeon = nearby_attacks >= 3

        if is_dungeon:
            if "KEY_RIGHT" in new_keys:
                return "向右进入下个房间"
            if "KEY_LEFT" in new_keys:
                return "向左进入下个房间"
            if "KEY_UP" in new_keys:
                return "向上进入下个房间"
            if "KEY_DOWN" in new_keys:
                return "向下进入下个房间"
            return "在地下城中探索移动"
        else:
            # Town movement = following quest indicator
            if "KEY_RIGHT" in new_keys:
                return "根据任务提示向右移动"
            if "KEY_LEFT" in new_keys:
                return "根据任务提示向左移动"
            if "KEY_UP" in new_keys:
                return "根据任务提示向上移动"
            if "KEY_DOWN" in new_keys:
                return "根据任务提示向下移动"
            return "根据任务提示移动"

    # Other special keys
    if "KEY_F1" in new_keys:
        return "使用F1功能键"
    if "KEY_SHIFT" in new_keys:
        return "按住Shift键"

    # Mouse clicks during combat
    if "MOUSE_LEFT" in new_buttons:
        nearby_attacks = sum(1 for i in range(max(0, step_idx - 10), min(len(steps) - 1, step_idx + 10))
                            if (_keys_set(_state(steps[i + 1])) - _keys_set(_state(steps[i]))) & attack_keys)
        if nearby_attacks >= 2:
            return "在战斗中点击操作"
        return "点击游戏界面"

    # Fallback
    if new_keys:
        return f"按下按键"
    if new_buttons:
        return f"点击鼠标"
    return ""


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
