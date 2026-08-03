"""事件驱动桌面录制进程、异步帧写入和控制命令协议。"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import queue
import sys
import threading
import time
from datetime import datetime
from numbers import Integral
from pathlib import Path
from typing import Iterator

import numpy as np

from guipilot.capture import (
    GuiInputSnapshot,
    PillowScreenSource,
    RECORDING_CAPTURE_MODE_INPUT_EVENTS,
    RecordingSessionWriter,
    RecordingTimelineSummary,
    ScreenCaptureRegion,
    WindowsRawInputStatePoller,
    configure_windows_dpi_awareness,
    recording_output_lock,
)

from .constants import RECORDING_CONTROL_POLL_INTERVAL_MS


def build_arg_parser() -> argparse.ArgumentParser:
    """构造生产录制进程的命令行参数解析器。"""

    # ------------------------------- 输出与事件采样 -------------------------------

    # parser 是 guipilot-record CLI 的唯一参数入口。
    parser = argparse.ArgumentParser(description="录制生产级 GUI 操作轨迹")

    # output-dir 是 session.json、steps.jsonl 和 frames/ 的唯一根目录。
    parser.add_argument("--output-dir", type=Path, required=True)

    # input-poll-ms 是底层诊断入口；统一桌面客户端始终使用内部固定周期。
    parser.add_argument(
        "--input-poll-ms",
        type=int,
        default=RECORDING_CONTROL_POLL_INTERVAL_MS,
    )

    # control-file 是有序 pause/resume/finish 命令队列的稳定基名。
    parser.add_argument("--control-file", type=Path, default=None)

    # control-generation 隔离不同录制进程的控制队列，由统一桌面客户端自动生成。
    parser.add_argument("--control-generation", default=None)

    # ------------------------------- 屏幕捕获与坐标协议 -------------------------------

    # 四个 viewport 参数必须成组出现，left/top 允许多显示器负坐标。
    parser.add_argument("--viewport-left", type=int, dest="left")

    # viewport-top 是捕获区域在虚拟桌面物理坐标中的上边界。
    parser.add_argument("--viewport-top", type=int, dest="top")

    # viewport-width 是捕获区域物理像素宽度。
    parser.add_argument("--viewport-width", type=int, dest="capture_width")

    # viewport-height 是捕获区域物理像素高度。
    parser.add_argument("--viewport-height", type=int, dest="capture_height")

    # reference 尺寸定义持久化鼠标坐标的归一化整数空间，当前生产默认 1500x1500。
    parser.add_argument("--coordinate-reference-width", type=int, default=1500)

    # reference-height 与宽度共同定义鼠标动作 token 的设备无关坐标空间。
    parser.add_argument("--coordinate-reference-height", type=int, default=1500)

    # PNG 0 级压缩优先实时吞吐，仍保持无损像素格式。
    parser.add_argument("--png-compression-level", type=int, default=0)

    # ------------------------------- Session 元数据与输出格式 -------------------------------

    # title 是本次录制会话的人工可读标题。
    parser.add_argument("--title", default="")

    # description 保存可选的会话级补充说明。
    parser.add_argument("--description", default="")

    # task 在录制开始时创建 active task segment，正常结束时使用 task-status 封口。
    parser.add_argument("--task", default="")

    # task-status 是本次进程正常结束时写入 active task segment 的终态。
    parser.add_argument(
        "--task-status",
        choices=("achieved", "failed", "aborted", "invalid"),
        default="achieved",
    )

    # overwrite 清除同目录旧录制；默认严格续录并校验原 viewport/capture mode。
    parser.add_argument("--overwrite", action="store_true")

    # json 适合脚本消费完整结果；默认输出少量人工可读摘要和稳定完成标记。
    parser.add_argument("--json", action="store_true", dest="json_output")

    # 返回完整解析器供入口和测试共用。
    return parser


def main(argv: list[str] | None = None) -> int:
    # ------------------------------- 解析并执行唯一生产录制路径 -------------------------------

    # args 保存 CLI 解析后的录制配置。
    args = build_arg_parser().parse_args(argv)

    # payload 是录制成功且所有资源关闭后生成的会话摘要。
    payload = run_recording_session(args)

    # JSON 模式一次输出完整结果对象。
    if args.json_output:
        # ensure_ascii=False 保留中文任务和状态文本，便于直接检查导出结果。
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        # 默认模式保持一行一个字段，便于终端查看和父进程按行解析。
        print("GUI 录制完成")

        # session_json 是会话元数据文件路径。
        print(f"session_json={payload['session_json']}")

        # steps_jsonl 是完整录制时间轴路径。
        print(f"steps_jsonl={payload['steps_jsonl']}")

        # step_count 是跨续录后的总步骤数。
        print(f"step_count={payload['step_count']}")

        # frame_count 是已经原子提交的原始 PNG 数。
        print(f"frame_count={payload['frame_count']}")

        # thumbnail_count 仅在录制进程启用即时缩略图时非零。
        print(f"thumbnail_count={payload['thumbnail_count']}")

        # dt_max_ms 便于终端快速发现异常长的输入间隔。
        print(f"dt_max_ms={payload['recording_metrics']['dt_max_ms']}")

        # 稳定完成标记供 GUI 父进程和自动化脚本解析。
        print("record_session=ok")

    # 录制和全部 writer 关闭成功后返回进程成功码。
    return 0


def run_recording_session(
    args: argparse.Namespace,
    *,
    frame_source: PillowScreenSource | None = None,
    input_poller: WindowsRawInputStatePoller | None = None,
    realtime: bool = True,
) -> dict[str, object]:
    """执行一次事件驱动录制，并在全部帧落盘后返回会话摘要。"""

    # ------------------------------- 校验配置并构造采集源 -------------------------------

    # 所有参数在创建目录、线程和 Windows 句柄之前完成校验。
    _validate_args(args)

    # 截图进程必须与 GUI 选框共享物理像素坐标；无法确认时拒绝录制，避免持久化错位坐标。
    if not configure_windows_dpi_awareness():
        raise RuntimeError("无法启用 Windows DPI 感知，录制区域与鼠标坐标可能错位")

    # requested_task 是本次录制唯一规范任务文本；创建、续录比较和完成封口必须使用同一值。
    requested_task = args.task.strip()

    # region 是 Pillow 使用的物理像素捕获矩形；None 只供全屏/测试调用。
    region = _region_from_args(args)

    # capture_region 是写入 session.json 的 JSON 可序列化版本。
    capture_region = (
        None
        if region is None
        else {
            "left": region.left,
            "top": region.top,
            "width": region.width,
            "height": region.height,
        }
    )

    # 生产固定使用 Pillow ImageGrab；测试可以注入具有相同 frame 方法的确定性截图源。
    source = frame_source or PillowScreenSource(region=region)

    # owns_input_poller 标记 poller 是否由本函数创建；外部注入测试 poller 的生命周期仍由调用方负责。
    owns_input_poller = input_poller is None

    # metrics 只保留常量内存聚合值和少量控制事件。
    metrics = RecordingLoopMetrics()

    # writer capture 尺寸与实际截图区域保持一致。
    writer_capture_width = None if region is None else region.width
    writer_capture_height = None if region is None else region.height

    # ------------------------------- 建立受控资源生命周期 -------------------------------
    # ExitStack 按获取顺序登记目录锁、Raw Input 和 writer，任一后续初始化失败都会逆序释放已成功资源。
    with contextlib.ExitStack() as resources:
        # 同一输出目录只允许一个生产录制进程，避免两个 writer 交错写 PNG/JSONL。
        resources.enter_context(recording_output_lock(args.output_dir))

        # 取得目录锁后再创建 Windows Raw Input 线程；抢锁失败不会留下后台消息窗口。
        poller = input_poller or _default_input_poller()

        # 仅登记本函数自行创建的 poller；外部注入对象的所有权仍属于调用方。
        resources.enter_context(
            owned_input_poller_lifetime(poller, owned=owns_input_poller)
        )

        # 启动前删除上次进程遗留命令，不能一启动就执行旧 finish/pause。
        _clear_control_file(
            args.control_file,
            preserve_generation=getattr(args, "control_generation", None),
        )

        # writer 构造、首次 JSONL 扫描和最终 close 都由同一个 ExitStack 管理。
        writer = resources.enter_context(
            RecordingSessionWriter(
                # output_dir 是本次录制唯一事务目录。
                args.output_dir,
                # title 是会话列表和审核页展示的名称。
                title=args.title,
                # description 是会话级人工说明。
                description=args.description,
                # 新录制只在输入边缘产生帧，不写入不存在的固定截图周期。
                interval_ms=None,
                # capture_mode 固定声明生产数据采用输入事件驱动。
                capture_mode=RECORDING_CAPTURE_MODE_INPUT_EVENTS,
                # source 标识 observation 来自真实桌面截图。
                source="screen",
                # capture_width 固定原始帧横向像素数。
                capture_width=writer_capture_width,
                # capture_height 固定原始帧纵向像素数。
                capture_height=writer_capture_height,
                # capture_region 保存虚拟桌面物理像素矩形。
                capture_region=capture_region,
                # recording_viewport 与捕获矩形一致，供坐标映射和审核页读取。
                recording_viewport=capture_region,
                # coordinate_reference_width 定义持久化鼠标横坐标的参考宽度。
                coordinate_reference_width=args.coordinate_reference_width,
                # coordinate_reference_height 定义持久化鼠标纵坐标的参考高度。
                coordinate_reference_height=args.coordinate_reference_height,
                # 生产录制不在实时路径重复生成审核缩略图。
                thumbnail_enabled=False,
                # PNG 压缩等级由 CLI 显式控制，默认 0 优先录制吞吐。
                png_compression_level=int(getattr(args, "png_compression_level", 0)),
                # overwrite 决定清空旧目录还是严格续录。
                overwrite=args.overwrite,
            )
        )

        # ------------------------------- 准备任务段与异步写线程 -------------------------------

        # 进程异常退出后可能留下 active segment；续录必须显式提供并匹配原任务，不能把新帧静默接入旧任务。
        active_segment = next(
            (
                segment
                for segment in writer.session_payload["task_segments"]
                if segment.get("status") == "active"
            ),
            None,
        )

        if active_segment is not None and not requested_task:
            # 空 --task 无法证明调用方确实要恢复该任务，拒绝后可避免旧 active 区间无限向后延伸。
            raise ValueError(
                "existing session has an active task; provide the same --task to resume it: "
                f"existing={active_segment.get('user_instruction')!r}"
            )

        if requested_task:
            if active_segment is None:
                # 当前 session 没有开放任务时，从下一条待写 step 建立新任务边界。
                writer.start_task(requested_task)
            elif str(active_segment.get("user_instruction", "")) != requested_task:
                # 不同任务不能接到旧 active segment 后面，避免任务边界静默错位。
                raise ValueError(
                    "existing session has a different active task; finish it or start a new session: "
                    f"existing={active_segment.get('user_instruction')!r} requested={requested_task!r}"
                )

        # ------------------------------- 初始化首帧状态 -------------------------------

        # 先完成可能失败的 Raw Input 首次采样，再启动异步 writer，避免初始化异常遗留阻塞线程。
        # 续录首帧只比旧尾部前进 1ms；进程停机时间和已经废除的固定截图周期都不进入训练时间轴。
        session_offset_ms = (
            0 if writer.last_timestamp_ms is None else writer.last_timestamp_ms + 1
        )

        # pending_snapshot 与即将捕获的当前帧配对；下一次采样结果留给下一帧。
        pending_snapshot = _initial_snapshot(poller, realtime=realtime)

        # timeline_origin_s 是本进程事件时间轴原点；后续 step 直接使用 Raw Input 事件时间计算真实 dt。
        timeline_origin_s = float(pending_snapshot.timestamp_s)

        # pending_observation 描述该输入状态是如何取得的，供后续对齐审计。
        pending_observation = {
            "strategy": "initial_snapshot",
            "timestamp_ms": session_offset_ms,
            "changed": False,
        }

        # paused_effective_ms 从本次进程时间轴扣除全部暂停时长。
        paused_effective_ms = 0

        # run_step_index 只统计本次进程帧数；writer.step_count 是跨续录的全局 step 数。
        run_step_index = 0

        # enqueued_step_count 包含已持久化和已入异步队列的 step，用于控制事件定位。
        enqueued_step_count = writer.step_count

        # last_enqueued_timestamp_ms 同时覆盖已持久化尾部和本次尚在异步队列中的尾部时间戳。
        last_enqueued_timestamp_ms = writer.last_timestamp_ms

        # 所有同步初始化完成后才启动唯一 PNG/JSONL 消费线程；后续路径统一由 finally 关闭。
        # 生产实时录制在四帧缓冲耗尽时中止，不能在输入采样后等待磁盘并把旧状态配给未来截图。
        # 确定性测试没有真实时间轴，允许等待消费者以免线程调度影响测试结果。
        async_writer = AsyncRecordingStepWriter(writer, fail_on_full=realtime)
        async_writer.start()

        loop_error: BaseException | None = None

        try:
            # ------------------------------- 事件驱动截图主循环 -------------------------------
            while True:
                # frame_start_perf 只用于统计截图耗时；step 时间戳来自与该帧配对的输入事件。
                frame_start_perf = time.perf_counter()

                # run_timestamp_ms 使用 Raw Input 事件时间并扣除暂停，长时间无输入不会生成任何中间时间点。
                run_timestamp_ms = _run_timestamp_ms(
                    snapshot_timestamp_s=pending_snapshot.timestamp_s,
                    timeline_origin_s=timeline_origin_s,
                    paused_effective_ms=paused_effective_ms,
                )

                # timestamp_ms 加上续录 offset 后成为 session 全局时间戳。
                timestamp_ms = next_recording_timestamp_ms(
                    session_offset_ms + run_timestamp_ms,
                    previous_timestamp_ms=last_enqueued_timestamp_ms,
                )

                # frame 是当前 observation；生产源每次返回独立 RGB 数组供异步 writer 持有。
                frame = _source_frame(source, run_step_index)

                # 截图结束时刻用于单帧性能聚合。
                frame_captured_perf = time.perf_counter()

                # writer_queue_started_perf 只覆盖异步 writer 入队过程。
                writer_queue_started_perf = time.perf_counter()

                # input_observation 的时间戳最终以本帧严格递增后的 session 坐标为准。
                current_observation = dict(pending_observation)
                current_observation["timestamp_ms"] = timestamp_ms
                if (
                    "source_step" in current_observation
                    and last_enqueued_timestamp_ms is not None
                ):
                    current_observation["latency_ms"] = max(
                        0,
                        timestamp_ms - int(last_enqueued_timestamp_ms),
                    )

                # 当前帧配对进入循环前已有的 pending_snapshot；next_snapshot 留给下一帧。
                async_writer.write_step(
                    # frame 是本次输入边缘发生时抓取的原始桌面图像。
                    frame=frame,
                    # pending_snapshot 是该帧对应的完整键鼠保持状态。
                    input_snapshot=pending_snapshot,
                    # timestamp_ms 是严格递增的会话逻辑时间。
                    timestamp_ms=timestamp_ms,
                    # current_observation 描述触发本帧的输入事件及延迟。
                    input_observation=current_observation,
                )

                # 入队成功后发布当前逻辑尾部；后续帧即使毫秒取整碰撞也必须在它之后至少前进 1ms。
                last_enqueued_timestamp_ms = timestamp_ms

                # 全局逻辑 step 数前进，实际 PNG/JSONL 提交由有界后台队列串行完成。
                enqueued_step_count += 1

                # queued_perf 是当前帧完成有界队列入队的时刻；队列未满时该耗时应接近 0。
                queued_perf = time.perf_counter()
                metrics.observe(
                    frame_capture_ms=int(
                        round((frame_captured_perf - frame_start_perf) * 1000.0)
                    ),
                    writer_queue_delay_ms=int(
                        round((queued_perf - writer_queue_started_perf) * 1000.0)
                    ),
                )

                # 当前事件帧已经完成截图和入队；后续等待期间不再持有尚未提交的关键帧。
                run_step_index += 1

                # 当前帧安全入队后再等待下一键鼠事件；无输入期间只轮询 pause/finish，不再周期截图。
                next_snapshot, next_observation, control_action = (
                    _sample_or_poll_next_input_state(
                        # poller 提供生产 Raw Input 等待或测试快照采样。
                        poller,
                        # baseline 是当前已提交帧的键鼠状态，下一事件相对它判断变化。
                        baseline=pending_snapshot,
                        # args 提供控制文件、轮询周期和 generation。
                        args=args,
                        # source_step 指向刚刚入队的全局帧，供下一事件帧说明其 transition 起点。
                        frame_step=enqueued_step_count - 1,
                        # frame_timestamp_ms 是下一事件延迟计算的时间起点。
                        frame_timestamp_ms=timestamp_ms,
                        # realtime 决定使用 Raw Input 阻塞等待还是测试快照路径。
                        realtime=realtime,
                    )
                )

                # finish 在当前帧已安全入队后结束，避免丢失用户点击结束前的最后 observation。
                if control_action == "finish":
                    metrics.observe_control_event(
                        "finish",
                        step_index=enqueued_step_count - 1,
                        timestamp_ms=timestamp_ms,
                    )
                    break

                # pause 前先 flush，确保 writer.step_count 与 pause.resume_step 使用同一提交边界。
                if control_action == "pause":
                    # 命令被观察到时立即冻结 wall/perf 起点，后续 flush 耗时属于暂停区间。
                    pause_started_wall_time = datetime.now().astimezone()
                    pause_started_perf = time.perf_counter()

                    # flush 是逻辑提交屏障；执行期间主循环不再采样新帧，因此可安全使用上面冻结的暂停起点。
                    async_writer.flush()
                    metrics.observe_control_event(
                        "pause",
                        step_index=enqueued_step_count - 1,
                        timestamp_ms=timestamp_ms,
                    )
                    resume_snapshot, finish_requested, pause_duration_ms = (
                        _pause_until_resume_or_finish(
                            # writer 负责写入 pause segment 并在 resume 时开启新任务段。
                            writer,
                            # poller 在恢复时提供当前键鼠状态，避免暂停期间边缘丢失。
                            poller,
                            # args 提供控制文件、generation 和任务文本。
                            args=args,
                            # pause_started_wall_time 写入任务段的真实暂停时间。
                            pause_started_wall_time=pause_started_wall_time,
                            # pause_started_perf 用于计算不受系统时钟调整影响的暂停时长。
                            pause_started_perf=pause_started_perf,
                        )
                    )
                    paused_effective_ms += pause_duration_ms

                    # 暂停窗内收到 finish 时不再捕获恢复帧。
                    if finish_requested:
                        metrics.observe_control_event(
                            "finish_after_pause",
                            step_index=enqueued_step_count - 1,
                            timestamp_ms=timestamp_ms,
                        )
                        break

                    # 恢复后的最新保持态与下一张截图配对，暂停期间输入边缘不写入训练时间轴。
                    pending_snapshot = resume_snapshot
                    pending_observation = {
                        "strategy": "resume_snapshot",
                        "changed": False,
                    }

                    # 恢复后立即捕获一张新边界帧，不等待额外输入事件。
                    continue

                # 正常路径把本轮轮询结果推进成下一帧输入状态和来源说明。
                pending_snapshot = next_snapshot
                pending_observation = next_observation
        except BaseException as exc:
            # 保存主循环根因，finally 中的次生关闭错误不能覆盖它。
            loop_error = exc
            raise
        finally:
            # 无论截图、Raw Input、控制协议还是主循环发生何种异常，都排空队列并回收 worker。
            try:
                async_writer.close()
            except BaseException as close_error:
                if loop_error is None:
                    # 正常主循环结束时，写线程关闭失败就是本次录制的主错误。
                    raise

                # 主循环已经失败时，把关闭错误附加到原异常现场，不改变最终抛出的异常类型和 traceback。
                if hasattr(loop_error, "add_note"):
                    loop_error.add_note(
                        f"async recording writer close also failed: {close_error!r}"
                    )

        # 只有全部帧成功提交后才封口 active task；异常路径保留 active，便于严格续录恢复。
        if requested_task:
            writer.finish_task(status=args.task_status)

        # Writer 在首次续录扫描和每次提交时已维护完整时间轴摘要，无需结束后重读 JSONL。
        summary = writer.timeline_summary

        # session_payload 是当前内存中的规范 session 元数据深拷贝，避免结束后重复读取 session.json。
        session = writer.session_payload

    # ------------------------------- O(1) 汇总录制结果 -------------------------------

    # 每个已提交 step 必有一个原始 PNG；Writer 事务失败会同步回滚未提交帧。
    frame_count = summary.step_count

    # 启用缩略图时每个已提交 step 同样有一个缩略图；生产入口当前固定关闭。
    thumbnail_enabled = bool(
        session["session"]["recorder"].get("thumbnail_enabled", False)
    )
    thumbnail_count = summary.step_count if thumbnail_enabled else 0

    # ------------------------------- 返回录制产物摘要 -------------------------------

    # 返回值只保存小型元数据，不持有帧数组或后台线程。
    return {
        # ok=True 表示截图、异步写盘、任务封口和所有资源关闭均已成功。
        "ok": True,
        # output_dir 是规范化前由调用方传入的会话根目录文本。
        "output_dir": str(args.output_dir),
        # session_json 是会话元数据正式路径。
        "session_json": str(args.output_dir / "session.json"),
        # steps_jsonl 从 session 协议读取，避免重复硬编码未来可变文件名。
        "steps_jsonl": str(args.output_dir / session["steps_path"]),
        # source/input 描述 observation 和输入后端。
        "source": "screen",
        "input": "windows",
        # 三个计数均来自 Writer 常量内存摘要。
        "step_count": summary.step_count,
        "frame_count": frame_count,
        "thumbnail_count": thumbnail_count,
        # task_segments 是完成本次任务封口后的会话级区间表。
        "task_segments": session["task_segments"],
        # first_step/last_step 是用于快速诊断时间轴边界的小型摘要。
        "first_step": summary.first_step,
        "last_step": summary.last_step,
        # recording_metrics 合并时间轴间隔、实时采集延迟和控制边界。
        "recording_metrics": _recording_metrics_payload(summary, metrics),
    }


class RecordingLoopMetrics:
    """以常量内存聚合录制主循环耗时和少量控制边界。"""

    def __init__(self) -> None:
        # ------------------------------- 初始化性能聚合值 -------------------------------

        # observation_count 区分“最大值为 0”与“尚未采样”。
        self.observation_count = 0

        # 结束摘要只使用最大耗时；无需为长时间录制保存每一帧的耗时列表。
        self.frame_capture_max_ms = 0

        # writer_queue_delay_max_ms 记录生产线程入队等待的最坏耗时。
        self.writer_queue_delay_max_ms = 0

        # ------------------------------- 初始化控制事件列表 -------------------------------

        # 控制事件数量通常很小，保留完整列表便于复盘 pause/finish 边界。
        self.control_events: list[dict[str, int | str]] = []

    def observe(self, *, frame_capture_ms: int, writer_queue_delay_ms: int) -> None:
        """合并一帧截图和异步写入队列等待耗时。"""

        # ------------------------------- 更新观察计数 -------------------------------

        # 每帧只更新三个标量，内存占用不随录制时长增长。
        self.observation_count += 1

        # ------------------------------- 更新最大耗时 -------------------------------

        # frame_capture_max_ms 保留当前所有帧中的最大截图耗时。
        self.frame_capture_max_ms = max(
            self.frame_capture_max_ms, int(frame_capture_ms)
        )

        # writer_queue_delay_max_ms 保留当前所有帧中的最大入队等待耗时。
        self.writer_queue_delay_max_ms = max(
            self.writer_queue_delay_max_ms,
            int(writer_queue_delay_ms),
        )

    def observe_control_event(
        self, event_type: str, *, step_index: int, timestamp_ms: int
    ) -> None:
        """记录一次暂停、结束或暂停中结束的时间轴边界。"""

        # ------------------------------- 追加控制边界 -------------------------------

        # 控制事件按发生顺序追加，数量只与人工 pause/finish 次数相关。
        self.control_events.append(
            {
                # type 区分 pause、finish 和 pause 内 finish。
                "type": str(event_type),
                # step_index 指向控制动作生效前最后一个已入队 step。
                "step_index": int(step_index),
                # timestamp_ms 使用与录制 step 相同的 session 全局时间轴。
                "timestamp_ms": int(timestamp_ms),
            }
        )


class AsyncRecordingStepWriter:
    """使用一个有界队列把 PNG/JSONL 串行写盘移出实时输入采集线程。"""

    # _STOP 是只在本进程内使用的唯一队列结束哨兵。
    _STOP = object()

    def __init__(
        self,
        writer: RecordingSessionWriter,
        *,
        max_queue_size: int = 4,
        fail_on_full: bool = False,
    ) -> None:
        # ------------------------------- 校验队列配置 -------------------------------

        # 有界队列容量必须是真实正整数；bool/float 不能被 queue.Queue 隐式解释。
        if isinstance(max_queue_size, bool) or not isinstance(max_queue_size, Integral):
            raise ValueError("max_queue_size must be an integer")

        # 有界队列必须至少容纳一个待写 step。
        if max_queue_size <= 0:
            raise ValueError("max_queue_size must be positive")

        # fail_on_full 必须是明确布尔值；生产实时录制用 True 保护截图/输入对齐。
        if not isinstance(fail_on_full, bool):
            raise ValueError("fail_on_full must be a boolean")

        # ------------------------------- 保存 Writer 与队列 -------------------------------

        # writer 只在后台线程调用，避免主录制循环被 PNG 编码和磁盘 flush 阻塞。
        self.writer = writer

        # queue 对录制速度施加背压，磁盘持续落后时不会无限堆积 RGB 帧。
        self.queue: queue.Queue[dict[str, object] | object] = queue.Queue(
            maxsize=max_queue_size
        )

        # True 时缓冲耗尽立即失败；False 只供无真实时间语义的确定性测试或独立 writer 使用。
        self.fail_on_full = fail_on_full

        # ------------------------------- 创建唯一消费线程 -------------------------------

        # thread 是唯一消费线程，保证 RecordingSessionWriter 不发生并发写。
        self.thread = threading.Thread(
            target=self._run, name="recording-step-writer", daemon=True
        )

        # ------------------------------- 初始化异常与生命周期状态 -------------------------------

        # error 保存第一条后台异常，生产线程会尽快重新抛出。
        self.error: BaseException | None = None

        # error_lock 保证主线程读取和后台线程写入 error 时状态完整。
        self.error_lock = threading.Lock()

        # started/closed 明确约束 write、flush 和 close 的调用顺序。
        self.started = False

        # closed 一旦置 True 就不允许重新启动或继续写入。
        self.closed = False

    def start(self) -> None:
        """启动唯一后台消费线程；重复调用保持幂等。"""

        # ------------------------------- 校验生命周期 -------------------------------

        # close 后启动会产生永远等不到 STOP 的消费者线程，必须明确拒绝。
        if self.closed:
            raise RuntimeError("async recording writer is closed")

        # 重复 start 不创建第二个消费者线程。
        if self.started:
            return

        # ------------------------------- 启动消费线程 -------------------------------

        # 只有 Thread.start 成功后才发布 started；启动失败时 close 不能向无消费者队列投递 STOP。
        self.thread.start()

        # 启动成功后开放 write_step/flush。
        self.started = True

    def write_step(
        self,
        *,
        frame: np.ndarray,
        input_snapshot: GuiInputSnapshot,
        timestamp_ms: int,
        input_observation: dict[str, object],
    ) -> None:
        """把一帧及其输入快照原子加入有界后台写入队列。"""

        # ------------------------------- 校验生命周期 -------------------------------

        # 未启动时没有消费者，直接 put 可能在队列填满后永久阻塞。
        if not self.started:
            raise RuntimeError("async recording writer is not started")

        # close 后禁止再接收帧。
        if self.closed:
            raise RuntimeError("async recording writer is closed")

        # 入队前先传播后台已有写入异常。
        self._raise_if_failed()

        # ------------------------------- 构造并提交写入 Payload -------------------------------

        # 生产实时路径不允许在完成输入采样后等待空槽，否则下一张截图会与旧 input snapshot 错位。
        self._put_with_failure_checks(
            {
                # frame 是由截图源返回、由队列独占到写盘完成的 RGB 数组。
                "frame": frame,
                # input_snapshot 与该帧在主循环中已经完成配对。
                "input_snapshot": input_snapshot,
                # timestamp_ms 是严格递增的 session 全局时间。
                "timestamp_ms": int(timestamp_ms),
                # observation 使用副本，调用方后续修改不会影响后台写入。
                "input_observation": dict(input_observation),
            },
            wait_when_full=not self.fail_on_full,
        )

        # 入队后再次检查可并发发生的消费者异常。
        self._raise_if_failed()

    def flush(self) -> None:
        """等待当前队列内全部帧完成提交，并传播后台写入错误。"""

        # ------------------------------- 校验生命周期 -------------------------------

        # flush 只允许在已启动且尚未关闭时使用。
        if not self.started:
            raise RuntimeError("async recording writer is not started")

        # ------------------------------- 等待队列屏障 -------------------------------

        # Queue.join 等待当前已入队 payload 全部执行 task_done。
        self.queue.join()

        # ------------------------------- 传播后台错误 -------------------------------

        # 队列排空不代表写入成功，必须检查消费者保存的第一条错误。
        self._raise_if_failed()

    def close(self) -> None:
        """封闭生产入口，排空 FIFO，停止线程并传播后台根因。"""

        # ------------------------------- 处理重复关闭 -------------------------------

        # 重复 close 只重抛既有后台错误，不再次投递 STOP。
        if self.closed:
            self._raise_if_failed()
            return

        # ------------------------------- 封闭生产入口 -------------------------------

        # 先封闭生产入口，后续 write_step 会立即失败。
        self.closed = True

        # ------------------------------- 停止已经启动的消费线程 -------------------------------

        if self.started:
            # 即使后台已经记录错误，也必须投递 STOP 让线程结束；失败项会在 worker 中被丢弃并 task_done。
            self._put_with_failure_checks(self._STOP, check_failure=False)

            # STOP 位于 FIFO 尾部，join 返回时所有先前 payload 都已经提交或记录失败。
            self.queue.join()

            # 消费线程收到 STOP 后应立即退出；无超时 join 保证 writer 不与资源关闭并发。
            self.thread.join()

        # ------------------------------- 传播后台根因 -------------------------------

        # 最后把后台根因带到调用线程。
        self._raise_if_failed()

    def _run(self) -> None:
        """在唯一后台线程按 FIFO 顺序提交录制步骤。"""

        # ------------------------------- 串行消费录制 step -------------------------------

        # 消费线程持续运行到读取唯一 STOP 哨兵。
        while True:
            # queue.get 阻塞等待下一帧或停止信号。
            item = self.queue.get()

            try:
                # STOP 位于 FIFO 尾部，看到它时前面的所有 payload 都已处理。
                if item is self._STOP:
                    return

                # 第一条写错误后不再尝试写后续帧，只负责排空队列并让主线程结束。
                if self._get_error() is not None:
                    continue

                # payload 是当前待提交的 step 字典。
                payload = item

                # 队列只允许 step 字典和 STOP，出现其它对象说明内部协议损坏。
                if not isinstance(payload, dict):
                    raise TypeError("invalid async recording payload")

                # RecordingSessionWriter 串行写 PNG、JSONL 并更新内存时间轴摘要。
                self.writer.write_step(
                    # frame 是后台队列持有的当前原始截图。
                    payload["frame"],
                    # input_snapshot 是与截图同一逻辑时刻的键鼠保持状态。
                    input_snapshot=payload["input_snapshot"],
                    # timestamp_ms 已在主线程保证严格递增。
                    timestamp_ms=int(payload["timestamp_ms"]),
                    # input_observation 保存触发截图的输入边缘及采样延迟。
                    input_observation=payload["input_observation"],
                )
            except BaseException as exc:
                # 只保留第一条异常，它最接近根因；后续 close/flush 统一从主线程抛出。
                with self.error_lock:
                    # 已有根因时不覆盖。
                    if self.error is None:
                        self.error = exc
            finally:
                # 每个 get 都必须配对 task_done，Queue.join 才能形成可靠提交屏障。
                self.queue.task_done()

    def _raise_if_failed(self) -> None:
        """把后台线程保存的第一条异常包装后抛到调用线程。"""

        # ------------------------------- 读取稳定异常引用 -------------------------------

        # 在锁内取得稳定异常引用，离开锁后再 raise。
        error = self._get_error()

        # ------------------------------- 抛出后台根因 -------------------------------

        # 无错误时直接返回。
        if error is not None:
            raise RuntimeError("background recording writer failed") from error

    def _get_error(self) -> BaseException | None:
        """在线程锁保护下读取后台写入错误。"""

        # ------------------------------- 读取共享错误 -------------------------------

        # error_lock 同步后台消费者和前台录制循环。
        with self.error_lock:
            return self.error

    def _put_with_failure_checks(
        self,
        item: dict[str, object] | object,
        *,
        check_failure: bool = True,
        wait_when_full: bool = True,
    ) -> None:
        """向有界队列提交对象，并在等待期间持续检查消费者健康状态。"""

        # ------------------------------- 重试有界队列提交 -------------------------------

        # 有界队列满时以 100ms 为周期重试，期间检查后台写线程是否已经失败。
        while True:
            # 普通 payload 在每轮等待前传播消费者错误；STOP 可以显式跳过。
            if check_failure:
                self._raise_if_failed()

            # started worker 若已退出，队列不再有消费者；必须失败而不是永久等待空槽。
            if self.started and not self.thread.is_alive():
                self._raise_if_failed()
                raise RuntimeError("async recording writer thread exited unexpectedly")

            # ------------------------------- 尝试入队 -------------------------------

            try:
                # 等待模式使用短超时以便检查消费者错误；实时模式使用非阻塞 put 保持采集边界完整。
                if wait_when_full:
                    self.queue.put(item, timeout=0.1)
                else:
                    self.queue.put_nowait(item)

                # 入队成功后结束重试循环。
                return
            except queue.Full:
                # 实时模式禁止等待空槽。
                if not wait_when_full:
                    # 已经捕获的当前帧不提交，finally 会排空此前队列；session 保持连续并可用相同任务续录。
                    raise RuntimeError(
                        "recording writer queue is full; stopped to prevent input/frame misalignment"
                    )

                # 非实时等待路径下一轮会重新检查 error；消费者正常时继续等待空槽。
                continue


@contextlib.contextmanager
def owned_input_poller_lifetime(
    poller: WindowsRawInputStatePoller,
    *,
    owned: bool,
) -> Iterator[None]:
    """只关闭 run_recording_session 自行创建的输入 poller。"""

    # ------------------------------- 运行录制主体 -------------------------------

    try:
        # 录制主体直接使用外层 poller 引用，这个 context 只管理退出动作。
        yield
    except BaseException as body_error:
        # ------------------------------- 异常路径释放自有 Poller -------------------------------

        # 主体已经失败时仍要释放本函数拥有的 poller，但 close 错误不能覆盖真实录制根因。
        if owned:
            # 测试替身可不实现 close，因此通过属性查询兼容。
            close = getattr(poller, "close", None)

            # 只有可调用 close 时才执行资源释放。
            if callable(close):
                try:
                    close()
                except BaseException as close_error:
                    # Python 3.11+ 把次生关闭错误附加到原异常说明。
                    if hasattr(body_error, "add_note"):
                        body_error.add_note(
                            f"input poller close also failed: {close_error!r}"
                        )

        # 原始录制异常保持类型和 traceback 不变。
        raise
    else:
        # ------------------------------- 正常路径释放自有 Poller -------------------------------

        # 外部注入 poller 不归本函数关闭。
        if owned:
            # 正常路径中 close 失败就是资源回收主错误，应直接报告给调用方。
            close = getattr(poller, "close", None)

            # 测试替身可以省略 close。
            if callable(close):
                close()


def _source_frame(source: PillowScreenSource, step_index: int) -> np.ndarray:
    """从截图源读取与当前录制 step 对应的独立 RGB 帧。"""

    # ------------------------------- 捕获当前帧 -------------------------------

    # PillowScreenSource 使用统一 frame(step_index) 签名；step_index 仅供离线测试源复用调用路径。
    return source.frame(step_index)


def _region_from_args(args: argparse.Namespace) -> ScreenCaptureRegion | None:
    """把四个可选 viewport 参数转换为截图后端区域对象。"""

    # ------------------------------- 处理全屏路径 -------------------------------

    # left=None 只出现在全屏 CLI 或测试路径；四个字段成组约束由 _validate_args 保证。
    if args.left is None:
        return None

    # ------------------------------- 构造区域对象 -------------------------------

    # ScreenCaptureRegion 再次校验高宽并提供 Pillow 所需 bbox。
    return ScreenCaptureRegion(
        args.left, args.top, args.capture_width, args.capture_height
    )


def _validate_args(args: argparse.Namespace) -> None:
    """在创建目录、线程或系统句柄前完整校验录制配置。"""

    # ------------------------------- 控制轮询时序 -------------------------------

    # 非正输入轮询周期会让控制命令检查形成忙循环。
    if isinstance(args.input_poll_ms, bool) or not isinstance(
        args.input_poll_ms, Integral
    ):
        raise ValueError("input-poll-ms must be an integer")

    # 轮询周期必须大于 0ms。
    if args.input_poll_ms <= 0:
        raise ValueError("input-poll-ms must be positive")

    # ------------------------------- 坐标与图像编码 -------------------------------
    # 归一化坐标参考空间必须能表示至少一个有效坐标范围。
    if any(
        isinstance(value, bool) or not isinstance(value, Integral)
        for value in (args.coordinate_reference_width, args.coordinate_reference_height)
    ):
        raise ValueError("coordinate reference width/height must be integers")
    if args.coordinate_reference_width <= 0 or args.coordinate_reference_height <= 0:
        raise ValueError("coordinate reference width/height must be positive")

    # getattr 兼容只构造最小 Namespace 的单元测试。
    png_compression_level = getattr(args, "png_compression_level", 0)

    # bool/float/字符串不能被压缩配置静默转换为整数。
    if isinstance(png_compression_level, bool) or not isinstance(
        png_compression_level, Integral
    ):
        raise ValueError("png-compression-level must be an integer")

    # Pillow PNG compress_level 的合法闭区间是 [0, 9]。
    if png_compression_level < 0 or png_compression_level > 9:
        raise ValueError("png-compression-level must be in [0, 9]")

    # ------------------------------- 捕获区域完整性 -------------------------------
    # viewport 四字段必须全空或全有，不能用部分旧值拼出不确定矩形。
    region_values = [args.left, args.top, args.capture_width, args.capture_height]
    if any(value is not None for value in region_values) and any(
        value is None for value in region_values
    ):
        raise ValueError(
            "viewport-left, viewport-top, viewport-width, and viewport-height must be provided together"
        )

    # 完整 viewport 的四个字段必须是真实整数，不能截断浮点坐标或接受 bool。
    if all(value is not None for value in region_values) and any(
        isinstance(value, bool) or not isinstance(value, Integral)
        for value in region_values
    ):
        raise ValueError("viewport coordinates and dimensions must be integers")

    # 多显示器 left/top 允许为负，只有高宽必须为正。
    if args.capture_width is not None and (
        args.capture_width <= 0 or args.capture_height <= 0
    ):
        raise ValueError("viewport width/height must be positive")

    # ------------------------------- 控制命令协议 -------------------------------
    # generation 只有配合 control file 才有意义，单独传入通常表示 CLI 参数拼装错误。
    control_file = getattr(args, "control_file", None)
    control_generation = getattr(args, "control_generation", None)
    if control_generation is not None and control_file is None:
        raise ValueError("control-generation requires control-file")

    if control_generation is not None:
        # generation 会进入控制命令文件名，只允许稳定的 ASCII 字母、数字、连字符和下划线。
        if not isinstance(control_generation, str):
            raise ValueError("control-generation must be a string")
        generation = control_generation.strip()
        if not generation or any(
            not (character.isascii() and (character.isalnum() or character in "-_"))
            for character in generation
        ):
            raise ValueError(
                "control-generation may contain only ASCII letters, digits, '-' and '_'"
            )

        # 首尾空白虽然会被校验时忽略，但不能继续进入文件名形成肉眼难辨的不同 generation。
        if generation != control_generation:
            raise ValueError("control-generation cannot contain surrounding whitespace")

    # ------------------------------- Session 文本与状态 -------------------------------
    # 这些字段直接写入 session.json，必须保持稳定 JSON 类型。
    if (
        not isinstance(args.title, str)
        or not isinstance(args.description, str)
        or not isinstance(args.task, str)
    ):
        raise ValueError("title, description, and task must be strings")

    # task_status 只允许 parser 声明的终态，直接调用 run_recording_session 时同样执行约束。
    if args.task_status not in {"achieved", "failed", "aborted", "invalid"}:
        raise ValueError("task-status is invalid")

    # overwrite 必须是明确布尔配置，数字 0/1 不能被当成 API 布尔值。
    if not isinstance(args.overwrite, bool):
        raise ValueError("overwrite must be a boolean")


def _initial_snapshot(
    poller: WindowsRawInputStatePoller,
    *,
    realtime: bool,
) -> GuiInputSnapshot:
    """清空启动前积累的 Raw Input 边缘，并取得当前真实保持态。"""

    # ------------------------------- 查询队列边界能力 -------------------------------

    # Raw Input 线程可能在 writer 扫描旧 JSONL 时积累边缘；录制起点只保留此刻真实保持态。
    discard_pending_events = getattr(poller, "discard_pending_events", None)

    # ------------------------------- 生产 Poller 路径 -------------------------------

    # WindowsRawInputStatePoller 可以原子清空边缘并返回最新保持态。
    if callable(discard_pending_events):
        # 实时路径保留原单调时间；确定性测试固定起点为 0。
        return (
            discard_pending_events()
            if realtime
            else discard_pending_events(timestamp_s=0.0)
        )

    # ------------------------------- 测试替身路径 -------------------------------

    # 注入的确定性测试 poller 没有边界清理方法时使用普通 snapshot。
    return poller.snapshot() if realtime else poller.snapshot(timestamp_s=0.0)


def _sample_or_poll_next_input_state(
    poller: WindowsRawInputStatePoller,
    *,
    baseline: GuiInputSnapshot,
    args: argparse.Namespace,
    frame_step: int,
    frame_timestamp_ms: int,
    realtime: bool,
) -> tuple[GuiInputSnapshot, dict[str, object], str | None]:
    """按实时或确定性测试模式取得下一输入状态及其来源说明。"""

    # ------------------------------- 确定性测试采样 -------------------------------

    if not realtime:
        try:
            # 注入 poller 的每个快照代表一个离散测试事件，并自带确定性 timestamp_s。
            snapshot = poller.snapshot()
        except StopIteration:
            # 有限测试输入流耗尽等价于在当前已提交帧后发送 finish，不把测试终止条件带入生产配置。
            return (
                baseline,
                {
                    "strategy": "input_stream_finished_after_frame",
                    "source_step": frame_step,
                    "timestamp_ms": frame_timestamp_ms,
                    "latency_ms": 0,
                    "changed": False,
                    "poll_interval_ms": int(args.input_poll_ms),
                },
                "finish",
            )

        # changed 仍使用生产路径同一比较规则，保证测试元数据语义一致。
        changed = _snapshots_differ(baseline, snapshot)
        latency_ms = _snapshot_interval_ms(baseline, snapshot)
        return (
            snapshot,
            {
                "strategy": "input_event" if changed else "instant_snapshot",
                "source_step": frame_step,
                "timestamp_ms": frame_timestamp_ms + latency_ms,
                "latency_ms": latency_ms,
                "changed": changed,
                "poll_interval_ms": int(args.input_poll_ms),
                **(
                    {"event_type": snapshot.capture_reason}
                    if snapshot.capture_reason is not None
                    else {}
                ),
            },
            None,
        )

    # ------------------------------- 生产事件驱动采样 -------------------------------
    # realtime 路径没有截图 deadline，只等待下一输入边缘或控制命令。
    return _sample_next_input_state(
        # poller 是当前录制进程唯一 Raw Input 状态源。
        poller,
        # baseline 是上一张已提交帧对应的完整键鼠状态。
        baseline=baseline,
        # args 提供控制协议位置和输入轮询周期。
        args=args,
        # frame_step 是 baseline 所属的全局录制步骤。
        frame_step=frame_step,
        # frame_timestamp_ms 是下一输入事件延迟的基准时间。
        frame_timestamp_ms=frame_timestamp_ms,
    )


def _sample_next_input_state(
    poller: WindowsRawInputStatePoller,
    *,
    baseline: GuiInputSnapshot,
    args: argparse.Namespace,
    frame_step: int,
    frame_timestamp_ms: int,
) -> tuple[GuiInputSnapshot, dict[str, object], str | None]:
    """等待下一有效键鼠事件，同时按短周期响应暂停和结束命令。"""

    # ------------------------------- 解析 Poller 等待能力 -------------------------------

    # 生产 Raw Input poller 可通过 Condition 等待；测试替身没有该接口时退回短 sleep + snapshot。
    wait_for_event = getattr(poller, "wait_for_event", None)

    # ------------------------------- 等待输入事件或控制命令 -------------------------------
    while True:
        # 控制命令优先于下一输入边缘，pause/finish 与已经捕获的当前帧对齐。
        file_control = _consume_control_file_command(
            getattr(args, "control_file", None),
            allowed={"finish", "pause"},
            control_generation=getattr(args, "control_generation", None),
        )

        # 控制动作与已经提交的 baseline 配对，不生成额外输入帧。
        if file_control is not None:
            return (
                baseline,
                {
                    "strategy": f"control_{file_control}_after_frame",
                    "source_step": frame_step,
                    "timestamp_ms": frame_timestamp_ms,
                    "latency_ms": 0,
                    "changed": False,
                    "poll_interval_ms": int(args.input_poll_ms),
                },
                file_control,
            )

        # Condition 路径仅在真实事件到达时调用 snapshot；超时只用于再次检查控制命令。
        if callable(wait_for_event):
            # Condition 超时只表示本轮没有 Raw Input 事件。
            event_ready = bool(wait_for_event(args.input_poll_ms / 1000.0))

            # 超时后回到循环顶部检查控制命令。
            if not event_ready:
                continue
        else:
            # 简化测试 poller 没有 Condition，使用相同控制响应周期轮询。
            time.sleep(args.input_poll_ms / 1000.0)

        # snapshot 一次最多消费一个 Raw Input FIFO 事件，快速 down/up 会生成两个连续帧。
        snapshot = poller.snapshot()

        # 普通悬停移动不截图；键鼠边缘、滚轮和按钮按住时的拖拽移动立即触发。
        if _snapshot_requires_capture(baseline, snapshot):
            latency_ms = _snapshot_interval_ms(baseline, snapshot)
            return (
                snapshot,
                {
                    "strategy": "input_event",
                    "source_step": frame_step,
                    "timestamp_ms": frame_timestamp_ms + latency_ms,
                    "latency_ms": latency_ms,
                    "changed": True,
                    "poll_interval_ms": int(args.input_poll_ms),
                    **(
                        {"event_type": snapshot.capture_reason}
                        if snapshot.capture_reason is not None
                        else {}
                    ),
                },
                None,
            )


def _pause_until_resume_or_finish(
    writer: RecordingSessionWriter,
    poller: WindowsRawInputStatePoller,
    *,
    args: argparse.Namespace,
    pause_started_wall_time: datetime | None = None,
    pause_started_perf: float | None = None,
) -> tuple[GuiInputSnapshot, bool, int]:
    """暂停写入并等待 resume/finish，返回恢复保持态和暂停时长。"""

    # ------------------------------- 建立暂停事务 -------------------------------

    # writer.pause 接受命令到达时冻结的 wall/perf 起点；直接测试调用则使用 writer 当前时钟。
    writer.pause(
        started_wall_time=pause_started_wall_time,
        started_perf=pause_started_perf,
    )
    try:
        # 暂停起点以前尚未消费的边缘不属于后续训练时间轴；直接清空并保留当前真实保持态。
        last_snapshot = _snapshot_after_discarding_pending_events(poller)

        # ------------------------------- 暂停状态循环 -------------------------------
        while True:
            # 使用与普通录制相同的短轮询周期，控制窗响应不会被截图 interval 限制。
            time.sleep(args.input_poll_ms / 1000.0)

            # 暂停期间不记录任何输入边缘；每轮批量清空队列，避免长暂停把有界 Raw Input 队列堆满。
            last_snapshot = _snapshot_after_discarding_pending_events(
                poller,
                fallback=last_snapshot,
            )

            # 暂停态只接受 resume/finish，其它旧状态命令会被消费并丢弃。
            file_control = _consume_control_file_command(
                getattr(args, "control_file", None),
                allowed={"resume", "finish"},
                control_generation=getattr(args, "control_generation", None),
            )

            # finish 在暂停区间封口并返回最后真实保持态。
            if file_control == "finish":
                # 丢弃暂停期间尚未消费的尾部边缘，同时保留用户此刻真实按住态供返回值审计。
                last_snapshot = _snapshot_after_discarding_pending_events(
                    poller, fallback=last_snapshot
                )
                pause = writer.resume()
                return (
                    last_snapshot,
                    True,
                    int(0 if pause is None else pause["duration_ms"]),
                )

            # resume 结束暂停区间，并把清空边缘后的保持态交给下一张边界帧。
            if file_control == "resume":
                # 恢复后的第一帧必须从新边界开始，暂停期间动作不能泄漏进后续 transition。
                last_snapshot = _snapshot_after_discarding_pending_events(
                    poller, fallback=last_snapshot
                )
                pause = writer.resume()
                return (
                    last_snapshot,
                    False,
                    int(0 if pause is None else pause["duration_ms"]),
                )
    except BaseException:
        # 恢复失败不能覆盖 poll/sleep/control 的原始异常，否则现场只剩次生持久化错误。
        try:
            writer.resume()
        except BaseException:
            pass
        raise


def _snapshot_after_discarding_pending_events(
    poller: WindowsRawInputStatePoller,
    *,
    fallback: GuiInputSnapshot | None = None,
) -> GuiInputSnapshot:
    """在支持的生产 poller 上建立新边界；测试 poller 使用已取得快照。"""

    # ------------------------------- 查询队列边界能力 -------------------------------

    # WindowsRawInputStatePoller 提供该方法；确定性测试 poller 可以省略队列边界能力。
    discard_pending_events = getattr(poller, "discard_pending_events", None)

    # ------------------------------- 清空生产事件队列 -------------------------------

    # 生产 poller 原子丢弃所有旧边缘，并返回此刻真实保持态。
    if callable(discard_pending_events):
        return discard_pending_events()

    # ------------------------------- 复用测试快照 -------------------------------

    # 没有队列语义的测试 poller 优先复用已取得快照；首次调用时再读取一个离散测试状态。
    return fallback if fallback is not None else poller.snapshot()


def _snapshots_differ(first: GuiInputSnapshot, second: GuiInputSnapshot) -> bool:
    """判断两个快照的光标、保持态或新区间滚轮量是否不同。"""

    # ------------------------------- 比较完整输入状态 -------------------------------

    # 任一持久状态变化，或 second 携带新的区间滚轮事件，都表示两次快照不同。
    return (
        # 横坐标变化。
        first.cursor_x != second.cursor_x
        # 纵坐标变化。
        or first.cursor_y != second.cursor_y
        # 键盘按住集合变化。
        or set(first.keys_down) != set(second.keys_down)
        # 鼠标按钮按住集合变化。
        or set(first.mouse_buttons_down) != set(second.mouse_buttons_down)
        # wheel_delta 是区间事件而非保持态；只检查新 snapshot 是否携带滚轮量，不能把 1->0 当成新事件。
        or int(getattr(second, "wheel_delta_x", 0)) != 0
        # 垂直滚轮同样只检查新区间非零量。
        or int(getattr(second, "wheel_delta_y", 0)) != 0
    )


def _snapshot_has_non_cursor_input_change(
    first: GuiInputSnapshot, second: GuiInputSnapshot
) -> bool:
    """判断键盘、鼠标按钮或滚轮是否变化，故意忽略普通光标移动。"""

    # ------------------------------- 比较非光标输入 -------------------------------

    # 该谓词故意忽略 cursor；普通悬停移动不产生录制帧。
    return (
        # 键盘保持态集合变化。
        set(first.keys_down) != set(second.keys_down)
        # 鼠标按钮保持态集合变化。
        or set(first.mouse_buttons_down) != set(second.mouse_buttons_down)
        # baseline 中已经消费过的 wheel_delta 不参与比较；只有新 snapshot 的非零增量是新输入。
        or int(getattr(second, "wheel_delta_x", 0)) != 0
        # 垂直滚轮新区间量。
        or int(getattr(second, "wheel_delta_y", 0)) != 0
    )


def _snapshot_requires_capture(
    first: GuiInputSnapshot,
    second: GuiInputSnapshot,
) -> bool:
    """判断第二个状态是否对应需要立即截图的输入事件。"""

    # ------------------------------- 接受显式事件边缘 -------------------------------

    # 生产 Raw Input 队列只为有效边缘设置 capture_reason，可直接确认该快照不是普通状态轮询。
    if second.capture_reason is not None:
        return True

    # ------------------------------- 接受非光标输入变化 -------------------------------

    # 键盘、鼠标按钮和滚轮变化始终需要截图。
    if _snapshot_has_non_cursor_input_change(first, second):
        return True

    # ------------------------------- 判断拖拽中间态 -------------------------------

    # 只有两端都保持至少一个相同鼠标按钮时，坐标变化才是拖拽中间态。
    held_buttons = set(first.mouse_buttons_down) & set(second.mouse_buttons_down)

    # 普通悬停移动返回 False；按住同一按钮的移动返回 True。
    return bool(held_buttons) and (
        first.cursor_x != second.cursor_x or first.cursor_y != second.cursor_y
    )


def _snapshot_interval_ms(
    first: GuiInputSnapshot,
    second: GuiInputSnapshot,
) -> int:
    """返回两个单调输入事件之间的非负毫秒间隔。"""

    # ------------------------------- 转换单调时间差 -------------------------------

    # 浮点秒差四舍五入为毫秒，并收紧到非负值。
    return max(
        0,
        int(round((float(second.timestamp_s) - float(first.timestamp_s)) * 1000.0)),
    )


def _default_input_poller() -> WindowsRawInputStatePoller:
    """构造生产路径唯一允许的 Windows Raw Input 后端。"""

    # ------------------------------- 唯一生产输入后端 -------------------------------

    if sys.platform == "win32":
        # 生产录制固定使用 Raw Input；静默退回轮询会丢失滚轮和短促按键边缘。
        return WindowsRawInputStatePoller()

    # 屏幕录制生产入口只支持 Windows，非 Windows 必须显式注入测试 poller。
    raise OSError("production GUI input recording requires Windows Raw Input")


def _run_timestamp_ms(
    *,
    snapshot_timestamp_s: float,
    timeline_origin_s: float,
    paused_effective_ms: int,
) -> int:
    """把输入事件单调时间转换为扣除暂停区间的本进程毫秒时间。"""

    # ------------------------------- 计算本进程事件时间 -------------------------------

    # 生产和确定性测试都使用输入事件时间；暂停区间从 session 时间轴中扣除。
    elapsed_ms = int(
        round((float(snapshot_timestamp_s) - float(timeline_origin_s)) * 1000.0)
    )

    # ------------------------------- 扣除暂停并收紧 -------------------------------

    # 结果不得早于本进程时间轴原点。
    return max(0, elapsed_ms - int(paused_effective_ms))


def next_recording_timestamp_ms(
    candidate_timestamp_ms: int, *, previous_timestamp_ms: int | None
) -> int:
    """把单调时钟候选值转换为 steps.jsonl 使用的严格递增毫秒时间戳。"""

    # ------------------------------- 规范化候选值 -------------------------------

    # 候选值来自非负 session offset 和 perf_counter 差值，防御性拒绝调用方传入负数。
    candidate = int(candidate_timestamp_ms)

    # 负时间无法进入 session 全局时间轴。
    if candidate < 0:
        raise ValueError("candidate_timestamp_ms cannot be negative")

    # ------------------------------- 处理首帧 -------------------------------

    # 首帧没有前驱，直接保留候选值。
    if previous_timestamp_ms is None:
        return candidate

    # ------------------------------- 保证严格递增 -------------------------------

    # perf_counter 转毫秒时可能发生相同 round 结果；最小推进 1ms，避免产生零时长 transition。
    return max(candidate, int(previous_timestamp_ms) + 1)


def _recording_metrics_payload(
    summary: RecordingTimelineSummary,
    metrics: RecordingLoopMetrics,
) -> dict[str, object]:
    """把 Writer 时间轴摘要和主循环性能聚合值合并为 JSON 字段。"""

    # ------------------------------- 构造录制指标 Payload -------------------------------

    # dt 和逐帧性能都来自常量内存聚合值。
    return {
        # dt_min_ms 是相邻已提交步骤中的最小时间间隔。
        "dt_min_ms": summary.dt_min_ms,
        # dt_max_ms 是相邻已提交步骤中的最大时间间隔。
        "dt_max_ms": summary.dt_max_ms,
        # 没有相邻步骤时平均间隔没有定义。
        "dt_avg_ms": None
        if summary.dt_count == 0
        else round(summary.dt_sum_ms / summary.dt_count, 3),
        # 没有采样帧时截图最大耗时没有定义。
        "frame_capture_max_ms": None
        if metrics.observation_count == 0
        else metrics.frame_capture_max_ms,
        # 入队最大延迟同样只在至少观察一帧后有定义。
        "writer_queue_delay_max_ms": (
            None
            if metrics.observation_count == 0
            else metrics.writer_queue_delay_max_ms
        ),
        # 控制事件按实际生效顺序保留。
        "control_events": metrics.control_events,
    }


def _clear_control_file(
    path: Path | None,
    *,
    preserve_generation: str | None = None,
) -> None:
    """清理旧控制命令产物，并可保留当前 generation 已排队命令。"""

    # ------------------------------- 处理未启用控制协议 -------------------------------

    # 没有控制文件时无需清理。
    if path is None:
        return

    # ------------------------------- 构造当前代次标记 -------------------------------

    # 当前 generation 可能在子进程初始化前已经收到用户命令，不能被当成旧文件删除。
    generation_marker = (
        None if preserve_generation is None else f".{str(preserve_generation)}."
    )

    # ------------------------------- 清理旧命令产物 -------------------------------

    # 同时清理旧单文件命令、队列命令、临时文件和消费中间文件，避免新进程执行上次遗留动作。
    for candidate in _control_command_artifact_paths(path):
        # 当前 generation 文件可能由控制窗在录制器初始化期间写入，必须保留。
        if generation_marker is not None and generation_marker in candidate.name:
            continue

        try:
            # 控制文件只是进程间通知；杀毒软件等瞬时占用不能阻止录制器初始化，残留文件下次启动还会继续清理。
            candidate.unlink(missing_ok=True)
        except OSError:
            # 单个旧通知删除失败不影响截图和会话数据安全。
            continue


def _consume_control_file_command(
    path: Path | None,
    *,
    allowed: set[str],
    control_generation: str | None = None,
) -> str | None:
    """原子认领并解析队首控制命令，只返回当前状态允许的动作。"""

    # ------------------------------- 处理未启用控制协议 -------------------------------

    # path=None 表示本次录制没有启用客户端控制协议。
    if path is None:
        return None

    # ------------------------------- 选择并原子认领队首命令 -------------------------------

    # 旧版固定 path 仍可供人工紧急控制；生产 GUI 使用按文件名时间戳排序的独立命令队列。
    candidates: list[Path] = []

    # 旧版固定控制文件存在时优先消费。
    if path.is_file():
        candidates.append(path)

    # 新协议按文件名中的有序时间戳消费独立 command 文件。
    candidates.extend(
        sorted(
            path.parent.glob(f"{path.name}.*.command"),
            key=lambda candidate: candidate.name,
        )
    )

    # 多个轮询方理论上只存在一个；仍通过 replace 竞争保证同一命令只被消费一次。
    claim_path: Path | None = None

    # 从队首开始尝试原子认领。
    for candidate in candidates:
        # 每个公开命令对应当前进程和线程唯一的 consuming 路径。
        candidate_claim_path = _control_claim_path(candidate)

        try:
            # 同目录 replace 是认领操作，成功后其它消费者看不到公开文件。
            candidate.replace(candidate_claim_path)
        except FileNotFoundError:
            # 文件已被其它消费者认领时继续尝试下一条。
            continue

        # 保存成功认领的私有路径。
        claim_path = candidate_claim_path

        # 每轮最多消费一条命令。
        break

    # 当前没有可认领命令。
    if claim_path is None:
        # 当前没有待消费命令。
        return None

    # ------------------------------- 读取并删除已认领命令 -------------------------------

    try:
        # 去除首尾空白后解析命令正文。
        raw = claim_path.read_text(encoding="utf-8").strip()
    except OSError:
        # 无法读取已经认领的命令时丢弃该损坏消息，下一条新命令仍保留在公开 path。
        return None
    finally:
        try:
            # replace 后命令已从公开队列移除；Windows 瞬时删除失败只会留下不可重复消费的 .consuming 文件。
            claim_path.unlink(missing_ok=True)
        except OSError:
            # 私有 consuming 残留会在下次录制启动时清理。
            pass

    # ------------------------------- 解析命令正文 -------------------------------

    # 空文件不表示任何动作。
    if not raw:
        return None

    # GUI 写入 JSON object；纯文本兼容仅用于人工紧急控制。
    try:
        # JSON 解析结果可能是 object、array 或标量。
        payload = json.loads(raw)

        # JSON 控制协议必须是 object；数组/标量按损坏命令丢弃，不能让录制循环崩溃。
        command = payload.get("command", "") if isinstance(payload, dict) else ""
    except json.JSONDecodeError:
        # 非 JSON 文本按旧人工命令格式处理。
        payload = None
        command = raw

    # ------------------------------- 校验控制代次 -------------------------------

    # 启用 generation 后只接收本轮桌面客户端写入的 JSON 命令，旧进程和纯文本命令一律丢弃。
    if control_generation is not None:
        # 非 object payload 没有 generation，按 None 处理。
        payload_generation = (
            payload.get("generation") if isinstance(payload, dict) else None
        )

        # 代次不匹配时丢弃已经认领的旧命令。
        if str(payload_generation) != str(control_generation):
            return None

    # ------------------------------- 校验当前状态允许动作 -------------------------------

    # 命令名统一转小写并限制在当前状态允许的集合内。
    command = str(command).strip().lower()

    # 例如运行态只允许 pause/finish，暂停态只允许 resume/finish。
    if command not in allowed:
        return None

    # 返回已经完成原子消费和状态校验的命令。
    return command


def _control_claim_path(path: Path) -> Path:
    """为公开命令生成当前进程和线程唯一的原子认领路径。"""

    # ------------------------------- 构造私有认领路径 -------------------------------

    # claim 与公开控制文件位于同一目录，Path.replace 才能提供同文件系统原子认领。
    # pid/thread 后缀让两个意外并发消费者竞争同一 source，而不是互相覆盖同一个 claim 文件。
    return path.with_name(
        f"{path.name}.{os.getpid()}.{threading.get_ident()}.consuming"
    )


def _control_command_artifact_paths(path: Path) -> tuple[Path, ...]:
    """枚举一个控制基名可能遗留的旧版、队列、临时和消费中文件。"""

    # ------------------------------- 收集固定控制文件 -------------------------------

    # artifacts 覆盖旧固定文件以及当前队列协议可能产生的全部同名前缀文件。
    artifacts = {path, path.with_suffix(path.suffix + ".consuming")}

    # ------------------------------- 收集队列协议文件 -------------------------------

    # 已发布命令文件。
    artifacts.update(path.parent.glob(f"{path.name}.*.command"))

    # 原子发布前可能遗留的临时文件。
    artifacts.update(path.parent.glob(f"{path.name}.*.command.tmp"))

    # 任意进程或线程可能遗留的私有认领文件。
    artifacts.update(path.parent.glob(f"{path.name}*.consuming"))

    # 返回去重后的不可变路径集合；清理顺序不影响协议正确性。
    return tuple(artifacts)


# 直接执行录制模块时把 main 返回值转换为进程退出状态。
if __name__ == "__main__":
    raise SystemExit(main())
