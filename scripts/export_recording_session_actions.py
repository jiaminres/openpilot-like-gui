from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

# 允许直接执行 scripts 下的入口文件时导入本仓库 guipilot 包。
sys.path.insert(0, str(ROOT / "guipilot"))

from guipilot.data import export_recording_session_gui_action_jsonl  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
  # ------------------------------- 输入与输出路径 -------------------------------
  parser = argparse.ArgumentParser(description="把录制 session 导出为 GUI action JSONL")

  # session-dir 必须包含 session.json、steps.jsonl 和 frames/。
  parser.add_argument("--session-dir", type=Path, required=True)

  # output-jsonl 为空时固定写到 session 目录下的 gui_actions.jsonl。
  parser.add_argument("--output-jsonl", type=Path, default=None)

  # ------------------------------- 导出序列配置 -------------------------------
  # task-token-id 可重复传入，顺序就是导出记录使用的任务 token 序列。
  parser.add_argument("--task-token-id", type=int, action="append", dest="task_token_ids")

  # 两个 no-* 开关只控制离线导出字段，不修改原始录制 session。
  parser.add_argument("--no-action-history", action="store_true")
  parser.add_argument("--no-native-current-image", action="store_true")

  # max-history-token-count 限制每条离线记录携带的历史 action token 数。
  parser.add_argument("--max-history-token-count", type=int, default=2048)

  # json 模式输出完整机器可读摘要，默认输出精简行协议。
  parser.add_argument("--json", action="store_true", dest="json_output")
  return parser


def main(argv: list[str] | None = None) -> int:
  # ------------------------------- 解析并规范化导出配置 -------------------------------
  args = build_arg_parser().parse_args(argv)

  # 没有显式文件名时把导出物放在源 session 内，方便和录制内容一起移动。
  output_jsonl = args.output_jsonl or args.session_dir / "gui_actions.jsonl"

  # 101 仅是旧离线导出工具的默认任务 token；生产 session 训练不经过本入口。
  task_token_ids = tuple(args.task_token_ids or [101])

  # ------------------------------- 执行流式导出 -------------------------------
  # exporter 逐条读取 steps 并写 JSONL，返回实际落盘记录数。
  count = export_recording_session_gui_action_jsonl(
    args.session_dir,
    output_jsonl,
    task_token_ids=task_token_ids,
    include_action_history=not args.no_action_history,
    include_native_current_image=not args.no_native_current_image,
    max_history_token_count=args.max_history_token_count,
  )

  # payload 汇总输入、输出和影响序列内容的全部开关。
  payload = {
    "ok": True,
    "session_dir": str(args.session_dir),
    "output_jsonl": str(output_jsonl),
    "record_count": count,
    "task_token_ids": list(task_token_ids),
    "include_action_history": not args.no_action_history,
    "include_native_current_image": not args.no_native_current_image,
    "max_history_token_count": args.max_history_token_count,
  }

  # ------------------------------- 输出结果 -------------------------------
  if args.json_output:
    # JSON 供自动化脚本直接解析。
    print(json.dumps(payload, ensure_ascii=False, indent=2))
  else:
    # 默认保留稳定 key=value 行，便于终端和父进程读取。
    print("recording_session_export=ok")
    print(f"output_jsonl={output_jsonl}")
    print(f"record_count={count}")

  # 导出完整成功后返回 0。
  return 0


if __name__ == "__main__":
  # 直接执行脚本时把 main 返回码交给操作系统。
  raise SystemExit(main())
