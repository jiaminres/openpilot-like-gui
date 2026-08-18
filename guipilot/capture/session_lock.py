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

    # touch 只负责并发安全地确保路径存在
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
    """非阻塞获取跨进程独占文件锁；锁冲突时立即抛出 OSError。"""

    # ------------------------------- 统一锁定起点 -------------------------------

    # 将文件读写指针移动到文件开头。
    #
    # Windows 的 msvcrt.locking() 与 POSIX flock() 行为不同：
    # - Windows locking() 从“当前文件位置”开始锁指定长度；
    # - POSIX flock() 直接对整个文件描述符对应的文件加锁。
    #
    # 因此这里统一 seek(0)，确保 Windows 始终锁第 0 个字节，
    # 不受此前 read()/write()/seek() 改变文件位置的影响。
    handle.seek(0)

    # ------------------------------- Windows 文件锁 -------------------------------

    # os.name == "nt" 表示当前运行环境属于 Windows NT 系列。
    if os.name == "nt":
        # msvcrt 是 Python 在 Windows 上提供的 Microsoft C Runtime 接口，
        # 其中 locking() 可以对文件中的一段字节范围加跨进程锁。
        import msvcrt

        # handle.fileno()
        #   将 Python 文件对象转换为底层文件描述符，
        #   msvcrt.locking() 不能直接接收 Python 的 file 对象。
        #
        # msvcrt.LK_NBLCK
        #   NB = non-blocking，表示“非阻塞独占锁”：
        #   - 当前字节没有被其它进程锁住：立即取得锁；
        #   - 已被其它进程锁住：立即抛出 OSError；
        #   不会停在这里无限等待。
        #
        # 最后的 1
        #   表示从当前文件位置开始锁 1 个字节。
        #   因为前面已经 seek(0)，实际锁定范围就是文件首字节 [0, 1)。
        #
        # 虽然只锁一个字节，但所有本项目进程都约定锁同一个首字节，
        # 因此这个字节就可以代表“整个 recording output directory 的所有权”。
        msvcrt.locking(
            handle.fileno(),
            msvcrt.LK_NBLCK,
            1,
        )

        # locking() 正常返回就表示锁已经取得。
        # Windows 分支执行完毕，不再继续执行下面的 POSIX flock。
        return

    # ------------------------------- POSIX 文件锁 -------------------------------

    # Linux、macOS 等 POSIX 系统使用 fcntl.flock()。
    import fcntl

    # flock() 作用于整个文件，而不是像 Windows locking() 那样锁某个字节范围。
    #
    # handle.fileno()
    #   取得底层文件描述符。
    #
    # fcntl.LOCK_EX
    #   EX = exclusive，独占锁。
    #   同一时刻只能有一个进程成功持有该文件的独占锁。
    #
    # fcntl.LOCK_NB
    #   NB = non-blocking，非阻塞。
    #   如果其它进程已经持有冲突锁，则立即抛出 OSError，
    #   而不是一直等待锁释放。
    #
    # 使用位或 | 将两个标志组合：
    #
    #   LOCK_EX | LOCK_NB
    #
    # 即：“申请一个非阻塞的独占锁”。
    fcntl.flock(
        handle.fileno(),
        fcntl.LOCK_EX | fcntl.LOCK_NB,
    )

    # flock() 正常返回表示锁已经取得。
    #
    # 后续只要这个文件描述符仍然保持打开，锁就持续有效；
    # 调用 release_platform_file_lock() 或关闭 handle 后，锁会被释放。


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
