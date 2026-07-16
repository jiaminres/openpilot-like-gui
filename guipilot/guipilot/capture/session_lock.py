from __future__ import annotations

import contextlib
import json
import os
import time
from pathlib import Path
from typing import BinaryIO, Iterator


# RECORDING_LOCK_NAME 是录制进程和标注事务共同使用的目录级互斥文件。
RECORDING_LOCK_NAME = "recording.lock"


class RecordingDirectoryLockedError(RuntimeError):
  """目标 session 目录当前正由另一个录制或标注事务独占。"""


@contextlib.contextmanager
def recording_output_lock(
  output_dir: str | Path,
  *,
  kind: str = "guipilot-production-recording",
) -> Iterator[Path]:
  """在整个录制或标注事务内持有 session 目录的跨进程文件锁。"""

  # ------------------------------- 打开稳定锁文件 -------------------------------
  # 锁文件允许长期存在；真正的所有权由操作系统字节锁决定，进程崩溃后会自动释放。
  root = Path(output_dir)
  root.mkdir(parents=True, exist_ok=True)
  lock_path = root / RECORDING_LOCK_NAME

  # touch 只负责并发安全地确保路径存在；真正读写不能使用追加模式，否则 seek(0) 后仍会把 JSON 写到占位字节末尾。
  lock_path.touch(exist_ok=True)

  # r+b 允许持锁后从文件开头覆盖诊断 payload，同时保留进程退出后的持久锁文件。
  handle = lock_path.open("r+b", buffering=0)

  try:
    # Windows 字节锁要求目标范围至少有一个字节；空文件先写入占位字节。
    handle.seek(0, os.SEEK_END)
    if handle.tell() == 0:
      handle.write(b"\0")

    # 非阻塞获取首字节独占锁；失败时不能等待 UI 或第二个录制进程无限挂起。
    try:
      acquire_platform_file_lock(handle)
    except OSError as exc:
      owner = read_recording_lock_payload(lock_path)
      owner_pid = owner.get("pid") if owner is not None else None
      owner_kind = owner.get("kind") if owner is not None else None
      detail = "" if owner_pid is None else f" by pid {owner_pid} ({owner_kind})"
      raise RecordingDirectoryLockedError(
        f"recording output directory is already locked{detail}: {lock_path}"
      ) from exc

    # ------------------------------- 发布锁持有者信息 -------------------------------
    # payload 只用于错误提示和人工排查；互斥正确性不依赖 PID 或文件是否残留。
    payload = {
      "pid": os.getpid(),
      "started_at": time.time(),
      "kind": str(kind),
    }
    encoded_payload = (json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    handle.seek(0)
    handle.write(encoded_payload)
    handle.truncate(len(encoded_payload))

    # 调用方在 yield 范围内完成 PNG/JSONL/session.json 的完整事务。
    yield lock_path
  finally:
    # ------------------------------- 释放系统锁和文件句柄 -------------------------------
    # 未取得锁时 release 会由平台实现安全跳过；关闭句柄是崩溃之外的最终兜底释放动作。
    try:
      release_platform_file_lock(handle)
    finally:
      handle.close()


def acquire_platform_file_lock(handle: BinaryIO) -> None:
  """非阻塞锁定文件首字节；冲突时抛出 OSError。"""

  # 每次 locking/flock 前回到首字节，Windows 的 msvcrt.locking 从当前文件位置开始计算范围。
  handle.seek(0)

  if os.name == "nt":
    # LK_NBLCK 立即返回，不能让第二个 GUI/录制进程在后台无期限等待。
    import msvcrt

    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    return

  # POSIX 使用 flock 的非阻塞独占模式；文件描述符关闭时内核自动释放。
  import fcntl

  fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def release_platform_file_lock(handle: BinaryIO) -> None:
  """释放由 acquire_platform_file_lock 取得的首字节独占锁。"""

  # 已关闭句柄通常只出现在异常清理的重复调用中，无需再次解锁。
  if handle.closed:
    return

  handle.seek(0)
  if os.name == "nt":
    import msvcrt

    try:
      msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    except OSError:
      # 获取锁失败的路径同样进入 finally；此时当前句柄没有可释放的锁。
      return
    return

  import fcntl

  try:
    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
  except OSError:
    # 未成功获取锁时 close 仍会释放句柄，不需要覆盖原始冲突异常。
    return


def read_recording_lock_payload(path: str | Path) -> dict[str, object] | None:
  """尽力读取锁持有者信息；损坏或并发改写时返回 None。"""

  try:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
  except (FileNotFoundError, json.JSONDecodeError, OSError, UnicodeError):
    return None
  return payload if isinstance(payload, dict) else None
