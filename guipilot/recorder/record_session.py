"""事件驱动桌面录制进程、异步帧写入和控制命令协议。"""

from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
from contextlib import ExitStack, contextmanager
from datetime import datetime
from numbers import Integral
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from guipilot.capture import (
    GuiInputSnapshot,
    PillowScreenSource,
    RecordingSessionWriter,
    RecordingTimelineSummary,
    ScreenCaptureRegion,
    WindowsRawInputStatePoller,
    configure_windows_dpi_awareness,
    recording_output_lock,
)

from .constants import (
    DEFAULT_RECORDER_ANNOTATION_HOTKEY,
    MOUSE_DRAG_CAPTURE_MIN_INTERVAL_MS,
    RECORDER_TASK_CONTROL_COMMANDS,
    RECORDING_CONTROL_POLL_INTERVAL_MS,
    RECORDING_WRITER_QUEUE_RECOVERY_TIMEOUT_SECONDS,
)
from .recording_config import normalize_recorder_annotation_hotkey


class RecorderControlCommand(str):
    """保留字符串比较语义，同时携带结构化控制命令参数。"""

    # data 保存 JSON 命令中除 command/generation 之外的业务字段。
    data: dict[str, object]

    def __new__(
        cls,
        command: str,
        data: dict[str, object] | None = None,
    ) -> RecorderControlCommand:
        # str.__new__ 构造不可变命令文本，既有 pause/finish 比较无需改写。
        instance = super().__new__(cls, command)

        # 复制参数，调用方不能在命令发布后原位改变消费结果。
        instance.data = {} if data is None else dict(data)

        # 返回兼容 str 的结构化命令对象。
        return instance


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

    # system-prompt 是整个会话唯一的系统级模型定位，不允许生产录制器使用默认值。
    parser.add_argument("--system-prompt", required=True)

    # annotation-hotkey 是客户端呼出实时任务圆盘的全局功能键。
    parser.add_argument(
        "--annotation-hotkey",
        default=DEFAULT_RECORDER_ANNOTATION_HOTKEY,
    )

    # controller-process-id 是桌面工作台进程；其浮层获得焦点时 Raw Input 不进入训练时间轴。
    parser.add_argument("--controller-process-id", type=int, default=None)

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
) -> dict[str, object]:
    """执行一次事件驱动录制，并在全部帧落盘后返回会话摘要。"""

    # ------------------------------- 校验配置并构造采集源 -------------------------------

    # 所有参数在创建目录、线程和 Windows 句柄之前完成校验。
    _validate_args(args)

    # 截图进程必须与 GUI 选框共享物理像素坐标；无法确认时拒绝录制，避免持久化错位坐标。
    if not configure_windows_dpi_awareness():
        raise RuntimeError("无法启用 Windows DPI 感知，录制区域与鼠标坐标可能错位")

    # requested_system_prompt 是本次录制提交的会话级提示词；续录时会覆盖旧值。
    requested_system_prompt = args.system_prompt.strip()

    # region 是 Pillow 使用的物理像素捕获矩形；None 表示捕获整个虚拟桌面。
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

    # 生产固定使用 Pillow ImageGrab，并按 GUI 选定的物理像素区域截图。
    source = PillowScreenSource(region=region)

    # metrics 只保留常量内存聚合值和少量控制事件。
    metrics = RecordingLoopMetrics()

    # writer capture 尺寸与实际截图区域保持一致。
    writer_capture_width = None if region is None else region.width
    writer_capture_height = None if region is None else region.height

    # ------------------------------- 建立受控资源生命周期 -------------------------------
    # ExitStack 按获取顺序登记目录锁、Raw Input 和 writer，任一后续初始化失败都会逆序释放已成功资源。
    with ExitStack() as resources:
        # 同一输出目录只允许一个生产录制进程，避免两个 writer 交错写 PNG/JSONL。
        resources.enter_context(recording_output_lock(args.output_dir))

        # 取得目录锁后再创建生产 Windows Raw Input 线程；抢锁失败不会留下后台消息窗口。
        poller = _default_input_poller(
            controller_process_id=getattr(
                args,
                "controller_process_id",
                None,
            )
        )

        # Poller 始终归当前录制任务所有，退出资源作用域时关闭其消息线程和窗口。
        resources.enter_context(input_poller_lifetime(poller))

        # 启动前删除上次进程遗留命令，不能一启动就执行旧 finish/pause。
        clear_control_file(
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
                # system_prompt 是整个会话唯一的系统级模型定位；续录时覆盖原值。
                system_prompt=requested_system_prompt,
                # source 标识 observation 来自真实桌面截图。
                source="screen",
                # capture_width 是本轮录制帧的横向像素数；续录可采用新的窗口尺寸。
                capture_width=writer_capture_width,
                # capture_height 是本轮录制帧的纵向像素数；每条 Step 还会独立保存实际尺寸。
                capture_height=writer_capture_height,
                # capture_region 定义本轮实际截图范围和写入 Step 前的鼠标坐标归一化区域。
                capture_region=capture_region,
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

        # ------------------------------- 初始化首帧状态 -------------------------------

        # 先完成可能失败的 Raw Input 首次采样，再启动异步 writer，避免初始化异常遗留阻塞线程。
        # 续录首帧只比旧尾部前进 1ms；进程停机时间和已经废除的固定截图周期都不进入训练时间轴。
        session_offset_ms = (
            0 if writer.last_timestamp_ms is None else writer.last_timestamp_ms + 1
        )

        # pending_snapshot 与即将捕获的当前帧配对；下一次采样结果留给下一帧。
        pending_snapshot = snapshot_after_discarding_pending_events(
            poller,
            ignored_key=args.annotation_hotkey,
        )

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

        # enqueued_step_count 包含已持久化和已入异步队列的 step，用于控制事件定位。
        enqueued_step_count = writer.step_count

        # last_enqueued_timestamp_ms 同时覆盖已持久化尾部和本次尚在异步队列中的尾部时间戳。
        last_enqueued_timestamp_ms = writer.last_timestamp_ms

        # 所有同步初始化完成后才启动唯一 PNG/JSONL 消费线程；后续路径统一由 finally 关闭。
        # 队列只允许短暂恢复；持续拥塞会停止录制，不能把旧输入状态配给未来截图。
        async_writer = AsyncRecordingStepWriter(writer)
        async_writer.start()

        # recording_finished_normally 只在明确收到 finish 时为 True；异常退出保留活动任务供续录继续。
        recording_finished_normally = False

        # task_control_handler 把结构化实时标注命令绑定到当前 Writer 和异步提交屏障。
        def task_control_handler(command: RecorderControlCommand) -> bool:
            # 返回值决定主循环是否立即捕获一张新的任务边界帧。
            return apply_live_task_control_command(
                # command 包含命令名和 JSON 业务参数。
                command,
                # writer 持有当前 session.json 与已提交 Step 边界。
                writer=writer,
                # async_writer 提供修改任务元数据前必须经过的 flush 屏障。
                async_writer=async_writer,
                # args 保存可在录制期间更新的 annotation_hotkey。
                args=args,
            )

        loop_error: BaseException | None = None

        try:
            # ------------------------------- 事件驱动截图主循环 -------------------------------

            # 每轮只处理一个已经确定的 pending_snapshot：先计算会话坐标并截图，
            # 再把图像、输入保持态和触发来源作为一个 payload 入队，最后才等待下一事件。
            while True:
                # ------------------------------- 计算当前事件的会话时间 -------------------------------

                # frame_start_perf 只用于统计截图耗时；step 时间戳来自与该帧配对的输入事件。
                frame_start_perf = time.perf_counter()

                # run_timestamp_ms 把 Raw Input 单调时间转换成本次进程内时间，并扣除已经结束的暂停区间。
                # 长时间无输入不会生成中间时间点；下一次真实输入直接携带与上一帧之间的完整 dt。
                run_timestamp_ms = _run_timestamp_ms(
                    # snapshot_timestamp_s 是当前输入边沿实际进入 Raw Input 队列的单调时间。
                    snapshot_timestamp_s=pending_snapshot.timestamp_s,
                    # timeline_origin_s 是本次录制或续录进程首个 snapshot 的单调时间原点。
                    timeline_origin_s=timeline_origin_s,
                    # paused_effective_ms 是本进程已经结束的全部暂停区间总时长。
                    paused_effective_ms=paused_effective_ms,
                )

                # timestamp_ms 在本次进程时间上叠加续录 offset，得到跨多次启动保持连续的 Session 全局时间。
                timestamp_ms = next_recording_timestamp_ms(
                    # session_offset_ms 把本轮 0 点接到旧会话最后一个 Step 之后。
                    session_offset_ms + run_timestamp_ms,
                    # previous_timestamp_ms 防止多个边沿落入同一毫秒后产生重复时间戳。
                    previous_timestamp_ms=last_enqueued_timestamp_ms,
                )

                # ------------------------------- 捕获当前事件对应的桌面图像 -------------------------------

                # frame 是当前 observation；生产源每次返回独立 RGB 数组供异步 writer 持有。
                frame = source.frame()

                # 截图结束时刻用于单帧性能聚合。
                frame_captured_perf = time.perf_counter()

                # ------------------------------- 组装输入观察元数据 -------------------------------

                # writer_queue_started_perf 只覆盖异步 writer 入队过程。
                writer_queue_started_perf = time.perf_counter()

                # pending_observation 来自首次状态、输入事件或恢复边界；这里复制后再补充最终 Session 坐标。
                current_observation = dict(pending_observation)

                # observation.timestamp_ms 必须和即将写入 Step 的 timestamp_ms 完全一致。
                current_observation["timestamp_ms"] = timestamp_ms

                # source_step 只出现在相对上一帧产生的输入事件中；首帧和恢复边界不需要该字段。
                if (
                    "source_step" in current_observation
                    and last_enqueued_timestamp_ms is not None
                ):
                    # latency_ms 表示当前事件与上一入队 Step 的逻辑时间间隔，不包含后台 PNG 写盘耗时。
                    current_observation["latency_ms"] = max(
                        0,
                        timestamp_ms - int(last_enqueued_timestamp_ms),
                    )

                # ------------------------------- 原子提交异步写入 Payload -------------------------------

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

                # write_step 返回只表示完整 payload 已进入有界队列；PNG/JSONL 仍可能正在后台串行提交。

                # 入队成功后发布当前逻辑尾部；后续帧即使毫秒取整碰撞也必须在它之后至少前进 1ms。
                last_enqueued_timestamp_ms = timestamp_ms

                # 全局逻辑 step 数前进，实际 PNG/JSONL 提交由有界后台队列串行完成。
                enqueued_step_count += 1

                # ------------------------------- 聚合截图与入队性能 -------------------------------

                # queued_perf 是当前帧完成有界队列入队的时刻；队列未满时该耗时应接近 0。
                queued_perf = time.perf_counter()

                # metrics 只保存最大值等常量内存统计，不为每个 Step 留一份性能记录。
                metrics.observe(
                    # frame_capture_ms 覆盖本轮桌面抓取及 RGB 数组构造。
                    frame_capture_ms=int(
                        round((frame_captured_perf - frame_start_perf) * 1000.0)
                    ),
                    # writer_queue_delay_ms 覆盖 payload 等待有界队列空槽的时间。
                    writer_queue_delay_ms=int(
                        round((queued_perf - writer_queue_started_perf) * 1000.0)
                    ),
                )

                # ------------------------------- 等待下一输入边沿或控制命令 -------------------------------

                # 当前帧安全入队后再等待下一键鼠事件；无输入期间只轮询 pause/finish，不再周期截图。
                next_snapshot, next_observation, control_action = (
                    _sample_next_input_state(
                        # poller 是当前录制进程唯一的 Windows Raw Input 状态源。
                        poller,
                        # baseline 是当前已经配对并入队的键鼠状态，下一事件相对它判断变化。
                        baseline=pending_snapshot,
                        # args 提供控制文件、轮询周期和 generation。
                        args=args,
                        # source_step 指向刚刚入队的全局帧，供下一事件帧说明其 transition 起点。
                        frame_step=enqueued_step_count - 1,
                        # frame_timestamp_ms 是下一事件延迟计算的时间起点。
                        frame_timestamp_ms=timestamp_ms,
                        # task_control_handler 在已提交边界原子应用实时任务标注。
                        task_control_handler=task_control_handler,
                    )
                )

                # ------------------------------- 处理正常结束命令 -------------------------------

                # finish 在当前帧已安全入队后结束，避免丢失用户点击结束前的最后 observation。
                if control_action == "finish":
                    # 只有显式 finish 才会在队列排空后关闭仍活动的任务段。
                    recording_finished_normally = True

                    # finish 事件定位到当前逻辑尾部；finally 中的 async_writer.close 会排空所有已入队帧。
                    metrics.observe_control_event(
                        # event_type 标识普通录制状态下收到结束命令。
                        "finish",
                        # step_index 是结束命令之前最后一个已入队 Step。
                        step_index=enqueued_step_count - 1,
                        # timestamp_ms 与该尾部 Step 使用同一 Session 时间坐标。
                        timestamp_ms=timestamp_ms,
                    )
                    break

                # ------------------------------- 处理暂停与恢复事务 -------------------------------

                # pause 前先 flush，确保 writer.step_count 与 pause.resume_step 使用同一提交边界。
                if control_action == "pause":
                    # 命令被观察到时立即冻结 wall/perf 起点，后续 flush 耗时属于暂停区间。
                    pause_started_wall_time = datetime.now().astimezone()
                    pause_started_perf = time.perf_counter()

                    # flush 是逻辑提交屏障；执行期间主循环不再采样新帧，因此可安全使用上面冻结的暂停起点。
                    async_writer.flush()

                    # 只有队列完整提交后才发布 pause 事件，避免 resume_step 指向尚未落盘的 Step。
                    metrics.observe_control_event(
                        # event_type 标识普通录制状态下进入暂停。
                        "pause",
                        # 暂停边界位于当前最后一个已提交 Step 之后。
                        step_index=enqueued_step_count - 1,
                        # 暂停事件沿用边界 Step 的 Session 时间。
                        timestamp_ms=timestamp_ms,
                    )

                    # 暂停循环不截图，只丢弃暂停期间输入边沿并等待 resume 或 finish。
                    resume_snapshot, finish_requested, pause_duration_ms = (
                        _pause_until_resume_or_finish(
                            # writer 负责把暂停起止时间写入 session.pause_segments。
                            writer,
                            # poller 在恢复时提供当前键鼠状态，避免暂停期间边缘丢失。
                            poller,
                            # args 提供控制文件、generation 和内部命令轮询周期。
                            args=args,
                            # 暂停期间仍允许切段、补意图和调整已有任务边界。
                            task_control_handler=task_control_handler,
                            # pause_started_wall_time 写入 pause segment 的真实暂停起点。
                            pause_started_wall_time=pause_started_wall_time,
                            # pause_started_perf 用于计算不受系统时钟调整影响的暂停时长。
                            pause_started_perf=pause_started_perf,
                        )
                    )

                    # 暂停时长从后续输入事件的 Session 时间坐标中扣除。
                    paused_effective_ms += pause_duration_ms

                    # 暂停窗内收到 finish 时不再捕获恢复帧。
                    if finish_requested:
                        # 暂停状态下的 finish 同样属于正常完成。
                        recording_finished_normally = True

                        # finish_after_pause 区分普通结束和暂停窗口内结束，便于录制摘要诊断。
                        metrics.observe_control_event(
                            "finish_after_pause",
                            step_index=enqueued_step_count - 1,
                            timestamp_ms=timestamp_ms,
                        )
                        break

                    # ------------------------------- 建立恢复后的新输入边界 -------------------------------

                    # 恢复后的最新保持态与下一张截图配对，暂停期间输入边缘不写入训练时间轴。
                    pending_snapshot = resume_snapshot

                    # resume_snapshot 明确说明下一帧不是某个按下/释放事件，而是恢复时的完整保持态。
                    pending_observation = {
                        "strategy": "resume_snapshot",
                        "changed": False,
                    }

                    # 恢复后立即捕获一张新边界帧，不等待额外输入事件。
                    continue

                # ------------------------------- 推进普通输入事件 -------------------------------

                # 正常路径把本轮轮询结果推进成下一帧输入状态和来源说明。
                pending_snapshot = next_snapshot
                pending_observation = next_observation

        # ------------------------------- 保存主循环异常 -------------------------------

        except BaseException as exc:
            # 保存主循环根因，finally 中的次生关闭错误不能覆盖它。
            loop_error = exc
            raise

        # ------------------------------- 排空异步队列并关闭 Worker -------------------------------

        finally:
            # 无论正常结束还是截图、Raw Input、控制协议发生异常，都向队列尾部提交 STOP 并等待 Worker。
            try:
                # close 按 FIFO 排空先前 payload，随后 join 唯一 PNG/JSONL 消费线程。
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

        # ------------------------------- 封闭正常结束时的活动任务 -------------------------------

        # 正常 finish 发生后所有帧均已提交，活动任务可以精确封口到最终 step_count。
        if recording_finished_normally:
            writer.finish_active_task()

        # ------------------------------- 发布已提交会话摘要 -------------------------------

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
        # ok=True 表示截图、异步写盘和所有资源关闭均已成功。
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
        # task_segments 同时包含录制期间实时切分和标注页后续调整后的任务区间。
        "task_segments": session["task_segments"],
        # first_step/last_step 是用于快速诊断时间轴边界的小型摘要。
        "first_step": summary.first_step,
        "last_step": summary.last_step,
        # recording_metrics 合并时间轴间隔、实时采集延迟和控制边界。
        "recording_metrics": _recording_metrics_payload(summary, metrics),
    }


class RecordingLoopMetrics:
    """汇总录制性能；统计内存不随帧数增长，仅额外保留暂停和结束事件。"""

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
    ) -> None:
        # ------------------------------- 校验队列配置 -------------------------------

        # 有界队列容量必须是真实正整数；bool/float 不能被 queue.Queue 隐式解释。
        if isinstance(max_queue_size, bool) or not isinstance(max_queue_size, Integral):
            raise ValueError("max_queue_size must be an integer")

        # 有界队列必须至少容纳一个待写 step。
        if max_queue_size <= 0:
            raise ValueError("max_queue_size must be positive")

        # ------------------------------- 保存 Writer 与队列 -------------------------------

        # writer 只在后台线程调用，避免主录制循环被 PNG 编码和磁盘 flush 阻塞。
        self.writer = writer

        # queue 对录制速度施加背压，磁盘持续落后时不会无限堆积 RGB 帧。
        self.queue: queue.Queue[dict[str, object] | object] = queue.Queue(
            maxsize=max_queue_size
        )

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

        # 生产实时路径只允许短暂等待空槽；持续落后会延迟未来截图并破坏输入时序。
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
            # 实时帧只等待一个有限恢复窗口，持续拥塞会停止录制以保护输入/图像对齐。
            wait_when_full=False,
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
                # 两种模式都使用短超时，让瞬时调度或磁盘抖动有机会恢复，同时仍可检查消费者错误。
                if wait_when_full:
                    self.queue.put(item, timeout=0.1)
                else:
                    self.queue.put(
                        item,
                        timeout=RECORDING_WRITER_QUEUE_RECOVERY_TIMEOUT_SECONDS,
                    )

                # 入队成功后结束重试循环。
                return
            except queue.Full:
                # 实时模式只允许上面的有界恢复窗口，不能因持续写盘落后而无限延迟后续截图。
                if not wait_when_full:
                    # 已经捕获的当前帧不提交，finally 会排空此前队列；session 保持连续并可用相同任务续录。
                    raise RuntimeError(
                        "recording writer queue is full; stopped to prevent input/frame misalignment"
                    )

                # STOP 等生命周期消息允许继续等待，消费者正常时最终会释放队列空槽。
                continue


@contextmanager
def input_poller_lifetime(
    poller: WindowsRawInputStatePoller,
) -> Iterator[None]:
    """在保留录制主异常的前提下关闭生产 Raw Input Poller。"""

    # ------------------------------- 运行录制主体 -------------------------------

    try:
        # 录制主体直接使用外层 poller 引用，这个 context 只管理退出动作。
        yield
    except BaseException as body_error:
        # ------------------------------- 异常路径释放自有 Poller -------------------------------

        # 主体已经失败时仍要关闭 Poller，但 close 错误不能覆盖真实录制根因。
        try:
            poller.close()
        except BaseException as close_error:
            # Python 3.11+ 把次生关闭错误附加到原异常说明。
            if hasattr(body_error, "add_note"):
                body_error.add_note(f"input poller close also failed: {close_error!r}")

        # 原始录制异常保持类型和 traceback 不变。
        raise
    else:
        # ------------------------------- 正常路径释放自有 Poller -------------------------------

        # 正常路径中 close 失败就是资源回收主错误，应直接报告给调用方。
        poller.close()


def _region_from_args(args: argparse.Namespace) -> ScreenCaptureRegion | None:
    """把四个可选 viewport 参数转换为截图后端区域对象。"""

    # ------------------------------- 处理全屏路径 -------------------------------

    # left=None 表示全屏录制；四个区域字段的成组约束由 _validate_args 保证。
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

    # annotation_hotkey 必须在创建 Raw Input 线程前规范化，后续过滤和热键注册使用同一名称。
    args.annotation_hotkey = normalize_recorder_annotation_hotkey(
        getattr(args, "annotation_hotkey", DEFAULT_RECORDER_ANNOTATION_HOTKEY)
    )

    # controller_process_id 只在统一桌面客户端启动子进程时存在。
    controller_process_id = getattr(args, "controller_process_id", None)
    if controller_process_id is not None and (
        isinstance(controller_process_id, bool)
        or not isinstance(controller_process_id, Integral)
        or controller_process_id <= 0
    ):
        raise ValueError("controller-process-id must be a positive integer")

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

    # ------------------------------- Session 文本与覆盖开关 -------------------------------
    # 这些字段直接写入 session.json，必须保持稳定 JSON 类型。
    if (
        not isinstance(args.title, str)
        or not isinstance(args.description, str)
        or not isinstance(args.system_prompt, str)
    ):
        raise ValueError("title, description, and system-prompt must be strings")

    # 生产录制不能隐式注入默认 system prompt；空白文本在创建任何产物前直接拒绝。
    if not args.system_prompt.strip():
        raise ValueError("system-prompt cannot be empty")

    # overwrite 必须是明确布尔配置，数字 0/1 不能被当成 API 布尔值。
    if not isinstance(args.overwrite, bool):
        raise ValueError("overwrite must be a boolean")


def apply_live_task_control_command(
    command: RecorderControlCommand,
    *,
    writer: RecordingSessionWriter,
    async_writer: AsyncRecordingStepWriter,
    args: argparse.Namespace,
) -> bool:
    """在已提交 Step 边界应用一条实时任务命令，并返回是否需要边界帧。"""

    # ------------------------------- 读取结构化命令参数 -------------------------------

    # data 是命令文件中除 command/generation 外的 JSON 字段副本。
    data = command.data

    # set_annotation_hotkey 只改变本进程后续 Raw Input 过滤键，不修改任务时间轴。
    if command == "set_annotation_hotkey":
        args.annotation_hotkey = normalize_recorder_annotation_hotkey(
            data.get("hotkey")
        )
        return False

    # ------------------------------- 校验任务切换参数 -------------------------------

    if command == "task_switch":
        # 空字符串表示开始一个已经分段、但意图文本留待后补的真实任务段。
        user_instruction = data.get("user_instruction", "")
        color = data.get("color", "")
        notes = data.get("notes", "")
        if not all(
            isinstance(value, str) for value in (user_instruction, color, notes)
        ):
            raise ValueError("task_switch text, color, and notes must be strings")

        # flush 让 Writer 的 step_count 精确等于本次切段边界。
        async_writer.flush()
        writer.switch_task(
            user_instruction,
            color=color,
            notes=notes,
        )
        return True

    # ------------------------------- 校验任务结束参数 -------------------------------

    if command == "task_end":
        # status 缺省为 achieved；没有活动任务时 Writer 保持幂等。
        status = data.get("status", "achieved")
        if not isinstance(status, str):
            raise ValueError("task_end status must be a string")

        # 任务末尾同样绑定已提交边界，随后生成一张不属于任何任务段的边界帧。
        async_writer.flush()
        finished_task = writer.finish_active_task(status=status)

        # 没有活动任务时命令保持幂等，也不为不存在的边界额外生成截图。
        return finished_task is not None

    # ------------------------------- 校验任务重命名参数 -------------------------------

    if command == "task_rename":
        # task_id 定位稳定区间；空 user_instruction 表示继续保留待补意图状态。
        task_id = data.get("task_id")
        user_instruction = data.get("user_instruction")
        if not isinstance(task_id, str) or not isinstance(user_instruction, str):
            raise ValueError("task_rename task_id and user_instruction must be strings")

        # 重命名不创建帧，但仍先等待已入队 Step，保证 session.updated_at 对应完整时间轴。
        async_writer.flush()
        writer.rename_task(task_id, user_instruction)
        return False

    # ------------------------------- 校验任务边界参数 -------------------------------

    if command == "task_move_boundary":
        # boundary_step 是用户拖动后吸附到的已提交 Step 下标。
        boundary_step = data.get("boundary_step")
        left_task_id = data.get("left_task_id")
        right_task_id = data.get("right_task_id")
        if isinstance(boundary_step, bool) or not isinstance(boundary_step, int):
            raise ValueError("task_move_boundary boundary_step must be an integer")
        if left_task_id is not None and not isinstance(left_task_id, str):
            raise ValueError("left_task_id must be a string or null")
        if right_task_id is not None and not isinstance(right_task_id, str):
            raise ValueError("right_task_id must be a string or null")

        # flush 防止用户拖到 UI 已预览、但 Writer 尚未提交的队列尾部。
        async_writer.flush()
        writer.move_task_boundary(
            boundary_step,
            left_task_id=left_task_id,
            right_task_id=right_task_id,
        )
        return False

    # ------------------------------- 校验常用意图参数 -------------------------------

    if command == "set_intent_presets":
        # values 必须是 JSON string array，不能把单个字符串拆成字符预设。
        values = data.get("values")
        if not isinstance(values, list) or any(
            not isinstance(value, str) for value in values
        ):
            raise ValueError("set_intent_presets values must be a string array")

        # 常用意图属于会话 annotation 元数据，不改变当前任务边界。
        async_writer.flush()
        writer.set_intent_text_presets(values)
        return False

    # 调用方只应把 RECORDER_TASK_CONTROL_COMMANDS 交给此处理器。
    raise ValueError(f"unsupported live task control command: {command}")


def _sample_next_input_state(
    poller: WindowsRawInputStatePoller,
    *,
    baseline: GuiInputSnapshot,
    args: argparse.Namespace,
    frame_step: int,
    frame_timestamp_ms: int,
    task_control_handler: Callable[[RecorderControlCommand], bool] | None = None,
) -> tuple[GuiInputSnapshot, dict[str, object], str | None]:
    """等待下一有效键鼠事件，同时响应生命周期和实时任务命令。"""

    # ------------------------------- 等待输入事件或控制命令 -------------------------------
    while True:
        # 控制命令优先于下一输入边缘，pause/finish 与已经捕获的当前帧对齐。
        file_control = _consume_control_file_command(
            getattr(args, "control_file", None),
            allowed={"finish", "pause", *RECORDER_TASK_CONTROL_COMMANDS},
            control_generation=getattr(args, "control_generation", None),
        )

        # pause/finish 与已经提交的 baseline 配对，不生成额外输入帧。
        if file_control is not None:
            if file_control in RECORDER_TASK_CONTROL_COMMANDS:
                if task_control_handler is None:
                    raise RuntimeError(
                        "live task control command has no configured handler"
                    )

                # handler 返回 True 表示切段或结束段，需要立即捕获新的时间轴边界帧。
                capture_boundary = task_control_handler(file_control)
                if not capture_boundary:
                    # 重命名、拖动边界和设置预设只改元数据，继续等待真实输入。
                    continue

                # 丢弃标注快捷键和控制窗操作产生的 Raw Input 边缘，只保留当前真实保持态。
                boundary_snapshot = snapshot_after_discarding_pending_events(
                    poller,
                    ignored_key=getattr(args, "annotation_hotkey", None),
                )
                return (
                    boundary_snapshot,
                    {
                        "strategy": "task_boundary",
                        "source_step": frame_step,
                        "timestamp_ms": frame_timestamp_ms,
                        "latency_ms": 0,
                        "changed": False,
                        "event_type": str(file_control),
                    },
                    None,
                )

            # 生命周期控制动作由主循环状态机处理。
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

        # Condition 只等待到下一个输入边沿或控制轮询期限，不在超时期间生成截图。
        event_ready = poller.wait_for_event(args.input_poll_ms / 1000.0)

        # 超时后回到循环顶部检查控制命令。
        if not event_ready:
            continue

        # snapshot 一次最多消费一个 Raw Input FIFO 事件，快速 down/up 会生成两个连续帧。
        snapshot = snapshot_without_ignored_key(
            poller.snapshot(),
            getattr(args, "annotation_hotkey", None),
        )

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
    task_control_handler: Callable[[RecorderControlCommand], bool] | None = None,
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
        last_snapshot = snapshot_after_discarding_pending_events(
            poller,
            ignored_key=getattr(args, "annotation_hotkey", None),
        )

        # ------------------------------- 暂停状态循环 -------------------------------
        while True:
            # 使用与普通录制相同的短轮询周期，控制窗响应不会被截图 interval 限制。
            time.sleep(args.input_poll_ms / 1000.0)

            # 暂停期间不记录任何输入边缘；每轮批量清空队列，避免长暂停把有界 Raw Input 队列堆满。
            last_snapshot = snapshot_after_discarding_pending_events(
                poller,
                ignored_key=getattr(args, "annotation_hotkey", None),
            )

            # 暂停态继续处理任务标注；生命周期只接受 resume/finish。
            file_control = _consume_control_file_command(
                getattr(args, "control_file", None),
                allowed={"resume", "finish", *RECORDER_TASK_CONTROL_COMMANDS},
                control_generation=getattr(args, "control_generation", None),
            )

            # 任务命令只修改当前已提交 Step 边界，暂停期间不额外捕获图像。
            if file_control in RECORDER_TASK_CONTROL_COMMANDS:
                if task_control_handler is None:
                    raise RuntimeError(
                        "paused live task control command has no configured handler"
                    )

                task_control_handler(file_control)

                # 编辑浮层产生的键鼠边沿不属于目标应用，提交命令后再次建立干净保持态。
                last_snapshot = snapshot_after_discarding_pending_events(
                    poller,
                    ignored_key=getattr(args, "annotation_hotkey", None),
                )
                continue

            # finish 在暂停区间封口并返回最后真实保持态。
            if file_control == "finish":
                # 丢弃暂停期间尚未消费的尾部边缘，同时保留用户此刻真实按住态供返回值审计。
                last_snapshot = snapshot_after_discarding_pending_events(
                    poller,
                    ignored_key=getattr(args, "annotation_hotkey", None),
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
                last_snapshot = snapshot_after_discarding_pending_events(
                    poller,
                    ignored_key=getattr(args, "annotation_hotkey", None),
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


def snapshot_after_discarding_pending_events(
    poller: WindowsRawInputStatePoller,
    *,
    ignored_key: str | None = None,
) -> GuiInputSnapshot:
    """清空待处理输入边沿，并返回当前真实键鼠保持态。"""

    # ------------------------------- 清空生产事件队列 -------------------------------

    # 生产 poller 原子丢弃所有旧边缘，并返回此刻真实保持态。
    snapshot = poller.discard_pending_events()

    # 标注热键属于录制控制协议，不应作为目标应用动作进入训练数据。
    return snapshot_without_ignored_key(snapshot, ignored_key)


def snapshot_without_ignored_key(
    snapshot: GuiInputSnapshot,
    ignored_key: str | None,
) -> GuiInputSnapshot:
    """从输入快照的键盘保持态移除一个录制控制功能键。"""

    # ------------------------------- 解析 Canonical 键名 -------------------------------

    # None 表示调用方没有启用实时标注快捷键，原快照可直接复用。
    if ignored_key is None:
        return snapshot

    # F8 等界面名称在录制协议中对应 KEY_F8 canonical key。
    canonical_key = f"KEY_{normalize_recorder_annotation_hotkey(ignored_key)}"

    # 快照不含控制键时保持对象身份，避免普通输入路径额外分配 dataclass。
    if canonical_key not in snapshot.keys_down:
        return snapshot

    # ------------------------------- 构造过滤后快照 -------------------------------

    # 只替换 keys_down；时间、鼠标、滚轮和真实事件来源保持原样。
    return GuiInputSnapshot(
        # timestamp_s 继续使用 Raw Input 边缘发生时的单调时间。
        timestamp_s=snapshot.timestamp_s,
        # cursor_x/cursor_y 保持事件发生时的物理桌面坐标。
        cursor_x=snapshot.cursor_x,
        cursor_y=snapshot.cursor_y,
        # keys_down 移除仅用于客户端控制的功能键。
        keys_down=tuple(key for key in snapshot.keys_down if key != canonical_key),
        # 鼠标按钮保持态不受键盘过滤影响。
        mouse_buttons_down=snapshot.mouse_buttons_down,
        # 滚轮增量仍归属同一个 Raw Input 事件。
        wheel_delta_x=snapshot.wheel_delta_x,
        wheel_delta_y=snapshot.wheel_delta_y,
        # capture_reason 保留原值；过滤后无实际变化时上层会跳过截图。
        capture_reason=snapshot.capture_reason,
    )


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

    # 拖拽移动事件可能远快于截图和无损写盘，只按内部上限保留中间轨迹；release 端点始终另行捕获。
    if second.capture_reason == "mouse_drag":
        # 两端必须保持同一个按钮，且坐标确实发生变化，才能构成有效拖拽中间态。
        held_buttons = set(first.mouse_buttons_down) & set(second.mouse_buttons_down)
        moved = first.cursor_x != second.cursor_x or first.cursor_y != second.cursor_y

        # 与上一张已捕获帧至少间隔 50ms，避免连续移动耗尽异步 PNG 队列。
        return (
            bool(held_buttons)
            and moved
            and _snapshot_interval_ms(first, second)
            >= MOUSE_DRAG_CAPTURE_MIN_INTERVAL_MS
        )

    # ------------------------------- 接受过滤后的真实输入变化 -------------------------------

    # capture_reason 只描述原始事件来源，不能单独强制截图：录制器 F8 等控制键会先从保持态移除。
    # 普通键盘、鼠标按钮和滚轮边缘在过滤后仍有真实状态变化，因此继续在这里触发截图。
    if _snapshot_has_non_cursor_input_change(first, second):
        return True

    # ------------------------------- 判断拖拽中间态 -------------------------------

    # 只有两端都保持至少一个相同鼠标按钮时，坐标变化才是拖拽中间态。
    held_buttons = set(first.mouse_buttons_down) & set(second.mouse_buttons_down)

    # 无显式事件类型的兼容 Poller 同样限制拖拽中间帧频率；普通悬停移动始终返回 False。
    return (
        bool(held_buttons)
        and (first.cursor_x != second.cursor_x or first.cursor_y != second.cursor_y)
        and _snapshot_interval_ms(first, second) >= MOUSE_DRAG_CAPTURE_MIN_INTERVAL_MS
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


def _default_input_poller(
    *,
    controller_process_id: int | None = None,
) -> WindowsRawInputStatePoller:
    """构造生产路径唯一允许的 Windows Raw Input 后端。"""

    # ------------------------------- 唯一生产输入后端 -------------------------------

    if sys.platform == "win32":
        # 生产录制固定使用 Raw Input；静默退回轮询会丢失滚轮和短促按键边缘。
        return WindowsRawInputStatePoller(
            excluded_foreground_process_ids=(
                () if controller_process_id is None else (int(controller_process_id),)
            )
        )

    # 屏幕录制生产入口固定依赖 Windows Raw Input。
    raise OSError("production GUI input recording requires Windows Raw Input")


def _run_timestamp_ms(
    *,
    snapshot_timestamp_s: float,
    timeline_origin_s: float,
    paused_effective_ms: int,
) -> int:
    """把输入事件单调时间转换为扣除暂停区间的本进程毫秒时间。"""

    # ------------------------------- 计算本进程事件时间 -------------------------------

    # 使用输入事件的单调时间，并从 Session 时间轴中扣除暂停区间。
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


def clear_control_file(
    path: Path | None,
    *,
    preserve_generation: str | None = None,
) -> None:
    """清理旧控制命令产物，并可保留当前 generation 已排队命令。"""

    # ------------------------------- 处理未启用控制协议 -------------------------------

    # path=None 表示本次没有使用控制文件协议，
    # 因此没有任何控制命令文件需要清理。
    if path is None:
        return

    # ------------------------------- 构造当前代次标记 -------------------------------

    # generation 用来区分不同录制会话。
    #
    # 例如当前 generation="abc123"，
    # 某些控制命令文件名可能包含：
    #
    #   .abc123.
    #
    # 当前录制进程正式初始化前，GUI 控制窗可能已经写入本轮命令，
    # 所以这些文件不能被误认为上一轮残留而删除。
    generation_marker = (
        None if preserve_generation is None else f".{str(preserve_generation)}."
    )

    # ------------------------------- 枚举所有控制命令产物 -------------------------------

    # _control_command_artifact_paths(path)
    # 返回与该控制文件相关的所有可能产物，例如：
    #
    # - 旧版单文件控制命令
    # - 当前队列中的命令文件
    # - 写入过程中的临时文件
    # - 消费命令时产生的中间文件
    #
    # 这些文件如果来自上一轮录制，就可能导致新进程误执行旧命令。
    for candidate in _control_command_artifact_paths(path):
        # ------------------------------- 保留当前 generation -------------------------------

        # 如果文件名中包含当前 generation 标记，
        # 说明它属于本轮录制，不能删除。
        if generation_marker is not None and generation_marker in candidate.name:
            continue

        # ------------------------------- 删除旧控制文件 -------------------------------

        try:
            # unlink() 删除文件。
            #
            # missing_ok=True：
            # 如果文件已经被其它线程/进程删除，不抛 FileNotFoundError。
            candidate.unlink(missing_ok=True)

        except OSError:
            # 删除失败通常可能因为：
            # - 杀毒软件临时占用
            # - 另一个进程短暂持有文件
            # - Windows 文件系统瞬时锁定
            #
            # 控制命令文件只是通知机制，不是正式录制数据，
            # 所以单个文件删除失败不应该阻止录制启动。
            continue


def _consume_control_file_command(
    path: Path | None,
    *,
    allowed: set[str],
    control_generation: str | None = None,
) -> RecorderControlCommand | None:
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

    # ------------------------------- 提取结构化业务参数 -------------------------------

    # 纯文本紧急命令没有业务参数；JSON object 则保留除协议保留键之外的字段。
    command_data = (
        {
            str(key): value
            for key, value in payload.items()
            if key not in {"command", "generation"}
        }
        if isinstance(payload, dict)
        else {}
    )

    # 返回兼容 str 比较的结构化命令，既有 pause/resume 调用不需要额外拆包。
    return RecorderControlCommand(command, command_data)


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
