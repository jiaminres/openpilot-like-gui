from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping


COARSE_TEXTS = {"清怪。", "清怪"}
DIRECTION_KEYS = {
  "KEY_LEFT": "左",
  "KEY_RIGHT": "右",
  "KEY_UP": "上",
  "KEY_DOWN": "下",
}
SKILL_KEYS = {
  "KEY_A",
  "KEY_S",
  "KEY_D",
  "KEY_F",
  "KEY_G",
  "KEY_H",
  "KEY_Q",
  "KEY_W",
  "KEY_E",
  "KEY_R",
  "KEY_T",
  "KEY_Y",
  "KEY_U",
  "KEY_Z",
  "KEY_X",
  "KEY_C",
  "KEY_V",
}


MANUAL_REPLACEMENTS = {
  933: "任务完成：下一步从结算页开始下个任务，继续推进主线任务链。",
  1314: "任务完成：下一步从结算页开始下个任务，继续做主线升级流程。",
  1655: "任务完成：下一步从结算页开始下个任务，进入后续主线任务。",
  1772: "根据任务要求靠近目标 NPC，准备触发对话交互。",
  1837: "继续靠近泰达·贝欧纳，准备完成当前任务对话。",
  2363: "任务完成：下一步从结算页开始下个任务，继续推进主线任务。",
  2705: "任务完成：下一步从结算页开始下个任务，继续主线升级流程。",
  3093: "任务完成：下一步从结算页开始下个任务，继续后续主线地下城。",
  3398: "从结算页继续下个主线任务，进入冰雪区域后续地下城。",
  3788: "从结算页继续主线任务，保持冰雪区域地下城推进节奏。",
  4210: "从结算页开始后续主线阶段，进入室内地下城继续清怪。",
  4683: "从结算页继续当前主线地下城任务链。",
  5109: "从结算页继续主线任务，准备进入下一轮地下城。",
  5562: "从结算页开始后续主线阶段，继续地下城清怪推进。",
  5956: "从结算页继续当前主线地下城阶段。",
  6326: "从结算页继续主线刷图，准备进入下一阶段。",
  7927: "从结算页继续新区域主线任务。",
  8283: "从结算页继续当前主线地下城任务链。",
  8619: "从结算页继续主线地下城，按任务提示推进下一阶段。",
  11833: "根据任务提示靠近相关 NPC 或交互点。",
  12268: "从结算页继续雪山主线任务链。",
  13070: "根据任务提示靠近相关 NPC 或交互点。",
  14395: "进入任务区域后靠近目标 NPC 或交互点。",
  447: "在菜单中点击“任务”，打开任务手册接取当前主线。",
  452: "在任务手册中选择当前可接取主线并点击接取。",
  545: "点击任务入口，查看主线“探索[圣域外围]”的地下城目标。",
  681: "根据右上角小地图和房间出口，向上进入下个地图。",
  823: "根据右上角小地图和房间出口，向右进入下个地图。",
  18420: "任务完成：下一步在任务手册中完成主线“午夜行动”，并接取“击退杂技团”继续根特主线。",
  18421: "在任务手册中识别已完成主线“午夜行动”，准备提交并接取后续任务。",
  18432: "任务手册弹出可进行任务“击退杂技团”，按 ESC 关闭确认弹窗。",
  18437: "识别主线“击退杂技团”：目标是打败杂技团，按 ESC 关闭任务手册。",
  20551: "在任务手册中识别主线“到达心脏的利刃”，点击“任务提示”恢复目标引导。",
  20555: "确认主线“到达心脏的利刃”后，按 ESC 关闭任务手册回到城镇行动。",
  20590: "在地图/区域界面确认前往“次元风暴”相关目标，接续主线行动。",
  23048: "打开任务手册并选择主线“寻找线索”，确认目标是前往新皇都根特找皇帝艾丽婕谈谈。",
  23052: "识别主线“寻找线索”的对话说明，按 ESC 快速跳过任务对话。",
  23586: "在地下城地图中移动选择“决战哈尔特山”入口。",
  23592: "点击地图中的“决战哈尔特山”地下城入口，开始剧情冒险。",
  23604: "在菜单中点击“任务”，打开任务手册查看主线“哈尔特山追击战”。",
  23618: "任务完成：下一步根据主线“哈尔特山追击战”，前往哈尔特山敌人据点找回研究资料。",
  23619: "在任务手册中选择主线“哈尔特山追击战”，查看敌人据点目标。",
  23624: "识别主线“哈尔特山追击战”：前往哈尔特山的敌人据点，找回七神之鞘翅的研究资料。",
  24201: "识别主线“苦恼加深”：找皇帝艾丽婕谈论诺斯匹斯军，按 ESC 跳过对话。",
  24203: "确认主线“苦恼加深”任务对话，领取当前奖励并继续后续主线。",
  24206: "任务手册弹出可进行任务，按 ESC 关闭确认弹窗以继续接取后续主线。",
  24207: "确认可进行任务弹窗，继续接取后续主线。",
  25186: "任务完成：下一步点击开始下个任务，接续主线“坚强的意志”进入泽尔峡谷。",
  25187: "从结算页选择开始下个任务，进入泽尔峡谷并接续主线“坚强的意志”。",
  25231: "进入泽尔峡谷后触发主线“坚强的意志”对话，准备与琳赛·罗森一起再次进入。",
  25234: "按 ESC 跳过琳赛·罗森关于泽尔峡谷警备减少的任务对话。",
  25262: "按 ESC 跳过地下城内任务 NPC 对话，继续主线推进。",
  25264: "按空格确认地下城内任务 NPC 对话，继续主线推进。",
  25287: "按 ESC 继续跳过地下城内任务对话。",
  25289: "按空格继续确认地下城内任务对话。",
  23306: "在背包中右键选择装备，比较或整理掉落。",
}

EXCLUDE_START_FIXES = {
  9554: 9553,
  26396: 26395,
}


def main() -> int:
  parser = argparse.ArgumentParser(description="Apply the second-pass DNF annotation refinements.")
  parser.add_argument("--session-dir", type=Path, required=True)
  parser.add_argument("--batch-output", type=Path, required=True)
  parser.add_argument("--version", default="v2.0")
  parser.add_argument("--dry-run", action="store_true")
  args = parser.parse_args()

  session_path = args.session_dir / "session.json"
  session = _load_json(session_path)
  steps = _load_steps(args.session_dir / session.get("steps_path", "steps.jsonl"))
  frame_intents = session.setdefault("frame_intent_overrides", {})
  task_terminal_frames = {
    int(segment["end_step"]) - 1
    for segment in session.get("task_segments", ())
    if isinstance(segment, Mapping) and "end_step" in segment
  }
  excluded = _training_excluded_ranges(session)

  replacements: list[dict[str, Any]] = []
  coarse_steps = _coarse_steps(frame_intents, steps, excluded=excluded, task_terminal_frames=task_terminal_frames)
  cluster_positions = _cluster_positions(coarse_steps, steps)
  for step_index in coarse_steps:
    key = str(step_index)
    old = _intent_text(frame_intents[key])
    new_text = _coarse_replacement(steps, step_index, cluster_positions[step_index])
    if new_text == old:
      continue
    replacements.append({"step": step_index, "old": old, "new": new_text, "kind": "coarse_split"})

  for step_index, new_text in MANUAL_REPLACEMENTS.items():
    key = str(step_index)
    if key not in frame_intents:
      continue
    old = _intent_text(frame_intents[key])
    if old == new_text:
      continue
    replacements.append({"step": step_index, "old": old, "new": new_text, "kind": "manual_task_or_click"})

  replacements.sort(key=lambda item: (int(item["step"]), item["kind"]))
  training_range_updates = _training_range_updates(session)
  batch = {
    "version": args.version,
    "created_at": datetime.now().isoformat(timespec="seconds"),
    "session_dir": str(args.session_dir),
    "replacement_count": len(replacements),
    "replacement_kinds": dict(Counter(str(item["kind"]) for item in replacements)),
    "training_range_updates": training_range_updates,
    "replacements": replacements,
  }

  args.batch_output.parent.mkdir(parents=True, exist_ok=True)
  args.batch_output.write_text(json.dumps(batch, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
  if args.dry_run:
    print(json.dumps({"dry_run": True, "replacement_count": len(replacements)}, ensure_ascii=False))
    return 0

  backup_path = session_path.with_name(f"session.json.bak_before_intent_refine_v2_0_{datetime.now():%Y%m%d_%H%M%S}")
  shutil.copy2(session_path, backup_path)
  for item in replacements:
    frame_intents[str(item["step"])] = {"mode": "text", "text": str(item["new"])}
  _apply_training_range_updates(session, training_range_updates)
  session_path.write_text(json.dumps(session, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
  print(
    json.dumps(
      {
        "applied": True,
        "replacement_count": len(replacements),
        "backup": str(backup_path),
        "batch": str(args.batch_output),
      },
      ensure_ascii=False,
    )
  )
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


def _training_range_updates(session: Mapping[str, Any]) -> list[dict[str, Any]]:
  updates = []
  for segment in session.get("training_segments", ()):
    if not isinstance(segment, Mapping) or segment.get("mode") != "exclude":
      continue
    start = int(segment["start_step"])
    new_start = EXCLUDE_START_FIXES.get(start)
    if new_start is None or new_start == start:
      continue
    updates.append(
      {
        "training_segment_id": segment.get("training_segment_id"),
        "old_start_step": start,
        "new_start_step": new_start,
        "end_step": int(segment["end_step"]),
        "reason": segment.get("reason"),
      }
    )
  return updates


def _apply_training_range_updates(session: dict[str, Any], updates: list[dict[str, Any]]) -> None:
  by_id = {str(update.get("training_segment_id")): update for update in updates if update.get("training_segment_id")}
  for segment in session.get("training_segments", ()):
    if not isinstance(segment, dict):
      continue
    update = by_id.get(str(segment.get("training_segment_id")))
    if not update:
      continue
    segment["start_step"] = int(update["new_start_step"])
    notes = str(segment.get("notes", ""))
    if "源帧" not in notes:
      segment["notes"] = f"{notes} 已向前扩一帧，排除通往中断/外部覆盖的越界鼠标动作源帧。".strip()


def _is_excluded(step_index: int, ranges: tuple[tuple[int, int], ...]) -> bool:
  return any(start <= step_index < end for start, end in ranges)


def _intent_text(value: Any) -> str:
  if isinstance(value, Mapping):
    return str(value.get("text", ""))
  return str(value)


def _coarse_steps(
  frame_intents: Mapping[str, Any],
  steps: list[dict[str, Any]],
  *,
  excluded: tuple[tuple[int, int], ...],
  task_terminal_frames: set[int],
) -> list[int]:
  result = []
  for key, value in frame_intents.items():
    step_index = int(key)
    if step_index < 0 or step_index + 1 >= len(steps):
      continue
    if step_index in task_terminal_frames or _is_excluded(step_index, excluded):
      continue
    if _intent_text(value) in COARSE_TEXTS:
      result.append(step_index)
  return sorted(result)


def _cluster_positions(coarse_steps: list[int], steps: list[dict[str, Any]]) -> dict[int, tuple[int, int]]:
  positions: dict[int, tuple[int, int]] = {}
  cluster: list[int] = []
  for step_index in coarse_steps:
    if not cluster or int(steps[step_index]["timestamp_ms"]) - int(steps[cluster[-1]]["timestamp_ms"]) <= 15000:
      cluster.append(step_index)
      continue
    _store_positions(positions, cluster)
    cluster = [step_index]
  if cluster:
    _store_positions(positions, cluster)
  return positions


def _store_positions(positions: dict[int, tuple[int, int]], cluster: list[int]) -> None:
  last = len(cluster) - 1
  for index, step_index in enumerate(cluster):
    positions[step_index] = (index, last)


def _coarse_replacement(steps: list[dict[str, Any]], step_index: int, position: tuple[int, int]) -> str:
  new_keys = _new_keys(steps, step_index)
  direction_keys = [key for key in new_keys if key in DIRECTION_KEYS]
  skill_keys = [key for key in new_keys if key in SKILL_KEYS]
  index, last = position
  direction = _direction_text(direction_keys)

  if index == 0:
    if direction:
      return f"进入新房间后向{direction}移动，靠近怪物并确认房间路线。"
    if skill_keys:
      return "进入新房间后释放技能，开始清理当前房间怪物。"
    return "进入新房间后开始清理当前房间怪物。"

  if index == last and direction:
    return f"清怪完成后，根据右上角小地图和房间出口向{direction}进入下个房间。"

  if direction and not skill_keys:
    return f"在当前房间内向{direction}移动，调整站位靠近怪物。"

  if "KEY_SPACE" in new_keys and not skill_keys and not direction:
    return "在地下城内按空格处理掉落或任务交互。"

  if "KEY_X" in skill_keys and len(skill_keys) == 1:
    return "使用普通攻击补刀，清理当前房间怪物。"

  if skill_keys:
    return "释放技能清理当前房间怪物。"

  return "清理当前房间怪物。"


def _new_keys(steps: list[dict[str, Any]], step_index: int) -> list[str]:
  current = _state(steps[step_index])
  target = _state(steps[step_index + 1])
  return sorted(_set_field(target, "keys_down") - _set_field(current, "keys_down"))


def _state(step: Mapping[str, Any]) -> Mapping[str, Any]:
  state = step.get("input_state")
  return state if isinstance(state, Mapping) else {}


def _set_field(state: Mapping[str, Any], name: str) -> set[str]:
  return {str(item) for item in state.get(name, ())}


def _direction_text(keys: list[str]) -> str:
  if not keys:
    return ""
  return "、".join(DIRECTION_KEYS[key] for key in keys if key in DIRECTION_KEYS)


if __name__ == "__main__":
  raise SystemExit(main())
