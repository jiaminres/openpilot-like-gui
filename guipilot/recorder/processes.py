"""录制与训练子进程的生命周期和控制命令。"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from .constants import (
    PROCESS_TERMINATION_TIMEOUT_SECONDS,
    RECORDER_CONTROL_COMMANDS,
)


def terminate_process_tree(process: subprocess.Popen) -> None:
    """终止指定子进程及其后代，并等待系统进程句柄完成回收。"""

    # ------------------------------- 忽略已退出进程 -------------------------------

    # 已退出进程不再发送终止信号，避免 PID 已被系统复用时误伤其它进程。
    if process.poll() is not None:
        return

    # ------------------------------- 请求终止完整进程树 -------------------------------
    if sys.platform == "win32":
        # taskkill /T 递归结束子进程，/F 避免训练进程忽略普通关闭请求。
        subprocess.run(
            # /PID 指定直接子进程，/T 递归进程树，/F 强制结束。
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            # 终止命令的正常输出不进入客户端日志。
            stdout=subprocess.DEVNULL,
            # 失败由后续 process.wait/poll 统一判断，不打印 taskkill 文本。
            stderr=subprocess.DEVNULL,
            # taskkill 非零退出码不能在此处覆盖后续更准确的进程存活检查。
            check=False,
        )
    else:
        # 非 Windows 使用 Popen 的普通终止信号；超时后再升级为 kill。
        process.terminate()

    # ------------------------------- 确认进程句柄已经退出 -------------------------------
    try:
        process.wait(timeout=PROCESS_TERMINATION_TIMEOUT_SECONDS)
        return
    except subprocess.TimeoutExpired:
        # taskkill/terminate 未生效时至少强制结束直接子进程，不能让客户端静默留下后台任务。
        process.kill()

    # kill 后再次等待并回收系统进程句柄；第二次超时会明确向调用方报告。
    process.wait(timeout=PROCESS_TERMINATION_TIMEOUT_SECONDS)


def write_recorder_control_command(
    path: str | Path,
    command: str,
    *,
    control_generation: str | None = None,
    data: Mapping[str, object] | None = None,
) -> None:
    """向录制进程的原子命令队列追加一条控制命令。"""

    # ------------------------------- 解析命令队列位置 -------------------------------

    # resolved 只是命令队列的稳定基名；每条真实命令使用独立后缀文件。
    resolved = Path(path)

    # 控制目录可能尚未随 session 创建，写命令前递归补齐。
    resolved.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------- 校验命令内容 -------------------------------

    # command 必须是录制状态机支持的生产控制动作。
    value = str(command).strip().lower()

    # 未知命令不能写入队列，否则录制进程只能静默跳过。
    if value not in RECORDER_CONTROL_COMMANDS:
        raise ValueError(
            "recorder control command must be one of "
            f"{sorted(RECORDER_CONTROL_COMMANDS)}"
        )

    # data 保存任务文本、任务 ID 或边界 Step；保留键不能由调用方覆盖。
    command_data = {} if data is None else dict(data)
    if any(key in command_data for key in ("command", "generation")):
        raise ValueError("recorder control data cannot contain command or generation")

    # ------------------------------- 校验录制代次 -------------------------------

    # generation 同时进入文件名和 payload；子进程启动清理可以保留本轮提前到达的命令。
    generation = (
        "legacy" if control_generation is None else str(control_generation).strip()
    )

    # generation 进入文件名，只允许跨平台安全的 ASCII 字符。
    if not generation or any(
        character
        not in "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ-_"
        for character in generation
    ):
        raise ValueError("control generation contains unsupported characters")

    # ------------------------------- 构造唯一命令文件 -------------------------------

    # 单调时钟负责进程内顺序，UUID 消除同一纳秒或多线程同时写入的文件名冲突。
    queue_path = resolved.with_name(
        f"{resolved.name}.{generation}.{time.perf_counter_ns():020d}.{uuid.uuid4().hex}.command"
    )

    # temp_path 与最终命令位于同一目录，replace 可以保持原子发布语义。
    temp_path = queue_path.with_suffix(queue_path.suffix + ".tmp")

    # ------------------------------- 原子发布命令 -------------------------------

    try:
        # 临时文件完整写入后再原子发布，录制进程不会读取半条 JSON 命令。
        payload = {"command": value, **command_data}

        # 旧协议不传 generation；新协议把代次同时写入 payload 供消费者复核。
        if control_generation is not None:
            payload["generation"] = generation

        # ensure_ascii=False 保留未来可能加入的中文诊断字段。
        temp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        # replace 在同一文件系统内原子发布完整命令。
        temp_path.replace(queue_path)
    finally:
        # 任一步失败都清理未发布的临时命令。
        temp_path.unlink(missing_ok=True)
