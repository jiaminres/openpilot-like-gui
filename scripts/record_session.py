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
from typing import Iterator, Protocol

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "guipilot"))

from guipilot.capture import (  # noqa: E402
  GuiInputSnapshot,
  PillowScreenSource,
  RecordingSessionWriter,
  RecordingTimelineSummary,
  ScreenCaptureRegion,
  WindowsRawInputStatePoller,
  configure_windows_dpi_awareness,
  recording_output_lock,
)


class FrameSource(Protocol):
  """录制循环使用的 RGB 截图源最小接口。"""

  def frame(self, step_index: int = 0) -> np.ndarray:
    # 返回当前时刻独立拥有存储的 [H, W, 3] uint8 RGB 帧。
    ...


class InputPoller(Protocol):
  """录制循环使用的键鼠快照源最小接口。"""

  def snapshot(self, *, timestamp_s: float | None = None) -> GuiInputSnapshot:
    # timestamp_s 仅供确定性测试指定时间；生产 Raw Input 使用 perf_counter。
    ...


def build_arg_parser() -> argparse.ArgumentParser:
  # ------------------------------- 输出与采样周期 -------------------------------
  parser = argparse.ArgumentParser(description="录制生产级 GUI 操作轨迹")

  # output-dir 是 session.json、steps.jsonl 和 frames/ 的唯一根目录。
  parser.add_argument("--output-dir", type=Path, required=True)

  # max-steps 只用于有限录制或诊断；默认持续到控制端发送 finish。
  parser.add_argument("--max-steps", type=int, default=None)

  # interval-ms 是无输入时的最大截图间隔，输入边缘可提前触发下一帧。
  parser.add_argument("--interval-ms", type=int, default=130)

  # input-poll-ms 控制主循环检查 Raw Input 队列和控制命令的频率。
  parser.add_argument("--input-poll-ms", type=int, default=5)

  # control-file 是有序 pause/resume/finish 命令队列的稳定基名。
  parser.add_argument("--control-file", type=Path, default=None)

  # control-generation 隔离不同录制进程的控制队列，由统一桌面客户端自动生成。
  parser.add_argument("--control-generation", default=None)

  # ------------------------------- 屏幕捕获与坐标协议 -------------------------------
  # 四个 viewport 参数必须成组出现，left/top 允许多显示器负坐标。
  parser.add_argument("--viewport-left", type=int, dest="left")
  parser.add_argument("--viewport-top", type=int, dest="top")
  parser.add_argument("--viewport-width", type=int, dest="capture_width")
  parser.add_argument("--viewport-height", type=int, dest="capture_height")

  # reference 尺寸定义持久化鼠标坐标的归一化整数空间，当前生产默认 1500x1500。
  parser.add_argument("--coordinate-reference-width", type=int, default=1500)
  parser.add_argument("--coordinate-reference-height", type=int, default=1500)

  # PNG 0 级压缩优先实时吞吐，仍保持无损像素格式。
  parser.add_argument("--png-compression-level", type=int, default=0)

  # ------------------------------- Session 元数据与输出格式 -------------------------------
  parser.add_argument("--title", default="")
  parser.add_argument("--description", default="")

  # task 在录制开始时创建 active task segment，正常结束时使用 task-status 封口。
  parser.add_argument("--task", default="")
  parser.add_argument("--task-status", choices=("achieved", "failed", "aborted", "invalid"), default="achieved")

  # overwrite 清除同目录旧录制；默认严格续录并校验原 viewport/interval。
  parser.add_argument("--overwrite", action="store_true")

  # json 适合脚本消费完整结果；默认输出少量人工可读摘要和稳定完成标记。
  parser.add_argument("--json", action="store_true", dest="json_output")
  return parser


def main(argv: list[str] | None = None) -> int:
  # ------------------------------- 解析并执行唯一生产录制路径 -------------------------------
  args = build_arg_parser().parse_args(argv)
  payload = run_recording_session(args)

  # JSON 模式一次输出完整结果对象。
  if args.json_output:
    # ensure_ascii=False 保留中文任务和状态文本，便于直接检查导出结果。
    print(json.dumps(payload, indent=2, ensure_ascii=False))
  else:
    # 默认模式保持一行一个字段，便于终端查看和父进程按行解析。
    print("GUI 录制完成")
    print(f"session_json={payload['session_json']}")
    print(f"steps_jsonl={payload['steps_jsonl']}")
    print(f"step_count={payload['step_count']}")
    print(f"frame_count={payload['frame_count']}")
    print(f"thumbnail_count={payload['thumbnail_count']}")
    print(f"dt_max_ms={payload['recording_metrics']['dt_max_ms']}")
    print("record_session=ok")

  # 录制和全部 writer 关闭成功后返回进程成功码。
  return 0


def run_recording_session(
  args: argparse.Namespace,
  *,
  frame_source: FrameSource | None = None,
  input_poller: InputPoller | None = None,
  realtime: bool = True,
) -> dict[str, object]:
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
  capture_region = None if region is None else {"left": region.left, "top": region.top, "width": region.width, "height": region.height}

  # 生产默认使用 Pillow ImageGrab；测试可注入确定性 FrameSource。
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
    resources.enter_context(owned_input_poller_lifetime(poller, owned=owns_input_poller))

    # 启动前删除上次进程遗留命令，不能一启动就执行旧 finish/pause。
    _clear_control_file(
      args.control_file,
      preserve_generation=getattr(args, "control_generation", None),
    )

    # writer 构造、首次 JSONL 扫描和最终 close 都由同一个 ExitStack 管理。
    writer = resources.enter_context(
      RecordingSessionWriter(
        args.output_dir,
        title=args.title,
        description=args.description,
        interval_ms=args.interval_ms,
        source="screen",
        capture_width=writer_capture_width,
        capture_height=writer_capture_height,
        capture_region=capture_region,
        recording_viewport=capture_region,
        coordinate_reference_width=args.coordinate_reference_width,
        coordinate_reference_height=args.coordinate_reference_height,
        thumbnail_enabled=False,
        png_compression_level=int(getattr(args, "png_compression_level", 0)),
        overwrite=args.overwrite,
      )
    )
    # ------------------------------- 准备任务段与异步写线程 -------------------------------
    # 进程异常退出后可能留下 active segment；续录必须显式提供并匹配原任务，不能把新帧静默接入旧任务。
    active_segment = next(
      (segment for segment in writer.session_payload["task_segments"] if segment.get("status") == "active"),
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
    # 续录首帧从“上一时间戳 + 正常周期”开始，保证 timestamp 严格递增且不编码进程停机时长。
    session_offset_ms = 0 if writer.last_timestamp_ms is None else writer.last_timestamp_ms + int(args.interval_ms)

    # pending_snapshot 与即将捕获的当前帧配对；下一次采样结果留给下一帧。
    pending_snapshot = _initial_snapshot(poller, realtime=realtime)

    # pending_observation 描述该输入状态是如何取得的，供后续对齐审计。
    pending_observation = {
      "strategy": "initial_snapshot",
      "timestamp_ms": session_offset_ms,
      "changed": False,
    }

    # start_perf 是本次进程局部时间轴起点，绝不使用会跳变的 wall clock。
    start_perf = time.perf_counter()

    # next_frame_perf 是下一帧最早捕获时刻；事件驱动路径会在输入到达后立即推进。
    next_frame_perf = start_perf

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
      while args.max_steps is None or run_step_index < args.max_steps:
        # realtime=False 的确定性测试不执行真实 sleep。
        if realtime:
          _sleep_until(next_frame_perf)

        # frame_start_perf 同时作为截图耗时起点和当前输入轮询 deadline 基准。
        frame_start_perf = time.perf_counter()

        # run_timestamp_ms 是扣除暂停后的本进程局部时间。
        run_timestamp_ms = _run_timestamp_ms(
          run_step_index=run_step_index,
          frame_start_perf=frame_start_perf,
          start_perf=start_perf,
          paused_effective_ms=paused_effective_ms,
          interval_ms=args.interval_ms,
          realtime=realtime,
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

        # 在 interval deadline 内等待首个键鼠边缘，同时检查 pause/finish 控制命令。
        next_snapshot, next_observation, control_action = _sample_or_poll_next_input_state(
          poller,
          baseline=pending_snapshot,
          args=args,
          frame_step=run_step_index,
          frame_timestamp_ms=timestamp_ms,
          frame_start_perf=frame_start_perf,
          realtime=realtime,
        )

        # pause 边界必须在任何可能阻塞的队列入队之前冻结；否则磁盘背压会被错误计入恢复后的 transition。
        pause_started_wall_time = (
          datetime.now().astimezone()
          if control_action == "pause"
          else None
        )
        pause_started_perf = (
          time.perf_counter()
          if control_action == "pause"
          else None
        )

        # writer_queue_started_perf 只覆盖异步 writer 入队过程；前面的输入等待属于正常采样周期，不能算作磁盘背压。
        writer_queue_started_perf = time.perf_counter()

        # 当前帧配对进入循环前已有的 pending_snapshot；next_snapshot 留给下一帧。
        async_writer.write_step(
          frame=frame,
          input_snapshot=pending_snapshot,
          timestamp_ms=timestamp_ms,
          input_observation=pending_observation,
        )

        # 入队成功后发布当前逻辑尾部；后续帧即使毫秒取整碰撞也必须在它之后至少前进 1ms。
        last_enqueued_timestamp_ms = timestamp_ms

        # 全局逻辑 step 数前进，实际 PNG/JSONL 提交由有界后台队列串行完成。
        enqueued_step_count += 1

        # queued_perf 是当前帧完成有界队列入队的时刻；队列未满时该耗时应接近 0。
        queued_perf = time.perf_counter()
        metrics.observe(
          frame_capture_ms=int(round((frame_captured_perf - frame_start_perf) * 1000.0)),
          writer_queue_delay_ms=int(round((queued_perf - writer_queue_started_perf) * 1000.0)),
        )

        # finish 在当前帧已安全入队后结束，避免丢失用户点击结束前的最后 observation。
        if control_action == "finish":
          metrics.observe_control_event("finish", step_index=enqueued_step_count - 1, timestamp_ms=timestamp_ms)
          break

        # pause 前先 flush，确保 writer.step_count 与 pause.resume_step 使用同一提交边界。
        if control_action == "pause":
          # 上方只在 pause 路径冻结两个起点；显式断言保护后续重构不能漏传半套时间边界。
          assert pause_started_wall_time is not None
          assert pause_started_perf is not None

          # flush 是逻辑提交屏障；执行期间主循环不再采样新帧，因此可安全使用上面冻结的暂停起点。
          async_writer.flush()
          metrics.observe_control_event("pause", step_index=enqueued_step_count - 1, timestamp_ms=timestamp_ms)
          resume_snapshot, finish_requested, pause_duration_ms = _pause_until_resume_or_finish(
            writer,
            poller,
            args=args,
            pause_started_wall_time=pause_started_wall_time,
            pause_started_perf=pause_started_perf,
          )
          paused_effective_ms += pause_duration_ms

          # 暂停窗内收到 finish 时不再捕获恢复帧。
          if finish_requested:
            metrics.observe_control_event(
              "finish_after_pause",
              step_index=enqueued_step_count - 1,
              timestamp_ms=session_offset_ms
              + max(0, int(round((time.perf_counter() - start_perf) * 1000.0)) - paused_effective_ms),
            )
            break

          # 恢复后的最新保持态与下一张截图配对，暂停期间输入边缘不写入训练时间轴。
          pending_snapshot = resume_snapshot
          pending_observation = {
            "strategy": "resume_snapshot",
            "timestamp_ms": session_offset_ms
            + max(0, int(round((time.perf_counter() - start_perf) * 1000.0)) - paused_effective_ms),
            "changed": False,
          }

          # 恢复后立即捕获下一帧，不额外再等待一个 interval。
          next_frame_perf = time.perf_counter()
          run_step_index += 1
          continue

        # 正常路径把本轮轮询结果推进成下一帧输入状态和来源说明。
        pending_snapshot = next_snapshot
        pending_observation = next_observation

        # ------------------------------- 推进事件驱动截图流水线 -------------------------------
        # _sample_or_poll_next_input_state 已经等待到首个输入边缘或 interval deadline。
        # 因此下一帧应立即捕获：输入提前发生时可得到真实短 dt；无输入时此刻本就已到周期边界。
        if realtime:
          next_frame_perf = time.perf_counter()

        run_step_index += 1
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
          loop_error.add_note(f"async recording writer close also failed: {close_error!r}")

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
  thumbnail_enabled = bool(session["session"]["recorder"].get("thumbnail_enabled", False))
  thumbnail_count = summary.step_count if thumbnail_enabled else 0

  return {
    "ok": True,
    "output_dir": str(args.output_dir),
    "session_json": str(args.output_dir / "session.json"),
    "steps_jsonl": str(args.output_dir / session["steps_path"]),
    "source": "screen",
    "input": "windows",
    "step_count": summary.step_count,
    "frame_count": frame_count,
    "thumbnail_count": thumbnail_count,
    "task_segments": session["task_segments"],
    "first_step": summary.first_step,
    "last_step": summary.last_step,
    "recording_metrics": _recording_metrics_payload(summary, metrics),
  }


class RecordingLoopMetrics:
  def __init__(self) -> None:
    # observation_count 区分“最大值为 0”与“尚未采样”。
    self.observation_count = 0

    # 结束摘要只使用最大耗时；无需为长时间录制保存每一帧的耗时列表。
    self.frame_capture_max_ms = 0
    self.writer_queue_delay_max_ms = 0

    # 控制事件数量通常很小，保留完整列表便于复盘 pause/finish 边界。
    self.control_events: list[dict[str, int | str]] = []

  def observe(self, *, frame_capture_ms: int, writer_queue_delay_ms: int) -> None:
    # 每帧只更新三个标量，内存占用不随录制时长增长。
    self.observation_count += 1
    self.frame_capture_max_ms = max(self.frame_capture_max_ms, int(frame_capture_ms))
    self.writer_queue_delay_max_ms = max(
      self.writer_queue_delay_max_ms,
      int(writer_queue_delay_ms),
    )

  def observe_control_event(self, event_type: str, *, step_index: int, timestamp_ms: int) -> None:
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
  _STOP = object()

  def __init__(
    self,
    writer: RecordingSessionWriter,
    *,
    max_queue_size: int = 4,
    fail_on_full: bool = False,
  ) -> None:
    # 有界队列容量必须是真实正整数；bool/float 不能被 queue.Queue 隐式解释。
    if isinstance(max_queue_size, bool) or not isinstance(max_queue_size, Integral):
      raise ValueError("max_queue_size must be an integer")

    # 有界队列必须至少容纳一个待写 step。
    if max_queue_size <= 0:
      raise ValueError("max_queue_size must be positive")

    # fail_on_full 必须是明确布尔值；生产实时录制用 True 保护截图/输入对齐。
    if not isinstance(fail_on_full, bool):
      raise ValueError("fail_on_full must be a boolean")

    # writer 只在后台线程调用，避免主录制循环被 PNG 编码和磁盘 flush 阻塞。
    self.writer = writer

    # queue 对录制速度施加背压，磁盘持续落后时不会无限堆积 RGB 帧。
    self.queue: queue.Queue[dict[str, object] | object] = queue.Queue(maxsize=max_queue_size)

    # True 时缓冲耗尽立即失败；False 只供无真实时间语义的确定性测试或独立 writer 使用。
    self.fail_on_full = fail_on_full

    # thread 是唯一消费线程，保证 RecordingSessionWriter 不发生并发写。
    self.thread = threading.Thread(target=self._run, name="recording-step-writer", daemon=True)

    # error 保存第一条后台异常，生产线程会尽快重新抛出。
    self.error: BaseException | None = None

    # error_lock 保证主线程读取和后台线程写入 error 时状态完整。
    self.error_lock = threading.Lock()

    # started/closed 明确约束 write、flush 和 close 的调用顺序。
    self.started = False
    self.closed = False

  def start(self) -> None:
    # close 后启动会产生永远等不到 STOP 的消费者线程，必须明确拒绝。
    if self.closed:
      raise RuntimeError("async recording writer is closed")

    # 重复 start 不创建第二个消费者线程。
    if self.started:
      return

    # 只有 Thread.start 成功后才发布 started；启动失败时 close 不能向无消费者队列投递 STOP。
    self.thread.start()
    self.started = True

  def write_step(
    self,
    *,
    frame: np.ndarray,
    input_snapshot: GuiInputSnapshot,
    timestamp_ms: int,
    input_observation: dict[str, object],
  ) -> None:
    # 未启动时没有消费者，直接 put 可能在队列填满后永久阻塞。
    if not self.started:
      raise RuntimeError("async recording writer is not started")

    # close 后禁止再接收帧。
    if self.closed:
      raise RuntimeError("async recording writer is closed")

    self._raise_if_failed()

    # 生产实时路径不允许在完成输入采样后等待空槽，否则下一张截图会与旧 input snapshot 错位。
    self._put_with_failure_checks(
      {
        "frame": frame,
        "input_snapshot": input_snapshot,
        "timestamp_ms": int(timestamp_ms),
        "input_observation": dict(input_observation),
      },
      wait_when_full=not self.fail_on_full,
    )
    self._raise_if_failed()

  def flush(self) -> None:
    # flush 只允许在已启动且尚未关闭时使用。
    if not self.started:
      raise RuntimeError("async recording writer is not started")

    # Queue.join 等待当前已入队 payload 全部执行 task_done。
    self.queue.join()

    # 队列排空不代表写入成功，必须检查消费者保存的第一条错误。
    self._raise_if_failed()

  def close(self) -> None:
    # 重复 close 只重抛既有后台错误，不再次投递 STOP。
    if self.closed:
      self._raise_if_failed()
      return

    # 先封闭生产入口，后续 write_step 会立即失败。
    self.closed = True

    if self.started:
      # 即使后台已经记录错误，也必须投递 STOP 让线程结束；失败项会在 worker 中被丢弃并 task_done。
      self._put_with_failure_checks(self._STOP, check_failure=False)

      # STOP 位于 FIFO 尾部，join 返回时所有先前 payload 都已经提交或记录失败。
      self.queue.join()

      # 消费线程收到 STOP 后应立即退出；无超时 join 保证 writer 不与资源关闭并发。
      self.thread.join()

    # 最后把后台根因带到调用线程。
    self._raise_if_failed()

  def _run(self) -> None:
    # ------------------------------- 串行消费录制 step -------------------------------
    while True:
      item = self.queue.get()
      try:
        if item is self._STOP:
          return

        # 第一条写错误后不再尝试写后续帧，只负责排空队列并让主线程结束。
        if self._get_error() is not None:
          continue

        payload = item
        if not isinstance(payload, dict):
          raise TypeError("invalid async recording payload")
        self.writer.write_step(
          payload["frame"],
          input_snapshot=payload["input_snapshot"],
          timestamp_ms=int(payload["timestamp_ms"]),
          input_observation=payload["input_observation"],
        )
      except BaseException as exc:
        # 只保留第一条异常，它最接近根因；后续 close/flush 统一从主线程抛出。
        with self.error_lock:
          if self.error is None:
            self.error = exc
      finally:
        self.queue.task_done()

  def _raise_if_failed(self) -> None:
    # 在锁内取得稳定异常引用，离开锁后再 raise。
    error = self._get_error()
    if error is not None:
      raise RuntimeError("background recording writer failed") from error

  def _get_error(self) -> BaseException | None:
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
    # 有界队列满时以 100ms 为周期重试，期间检查后台写线程是否已经失败。
    while True:
      if check_failure:
        self._raise_if_failed()

      # started worker 若已退出，队列不再有消费者；必须失败而不是永久等待空槽。
      if self.started and not self.thread.is_alive():
        self._raise_if_failed()
        raise RuntimeError("async recording writer thread exited unexpectedly")

      try:
        # 等待模式使用短超时以便检查消费者错误；实时模式使用非阻塞 put 保持采集边界完整。
        if wait_when_full:
          self.queue.put(item, timeout=0.1)
        else:
          self.queue.put_nowait(item)
        return
      except queue.Full:
        if not wait_when_full:
          # 已经捕获的当前帧不提交，finally 会排空此前队列；session 保持连续并可用相同任务续录。
          raise RuntimeError(
            "recording writer queue is full; stopped to prevent input/frame misalignment"
          )

        # 非实时等待路径下一轮会重新检查 error；消费者正常时继续等待空槽。
        continue


@contextlib.contextmanager
def owned_input_poller_lifetime(poller: InputPoller, *, owned: bool) -> Iterator[None]:
  """只关闭 run_recording_session 自行创建的输入 poller。"""

  try:
    # 录制主体直接使用外层 poller 引用，这个 context 只管理退出动作。
    yield
  except BaseException as body_error:
    # 主体已经失败时仍要释放本函数拥有的 poller，但 close 错误不能覆盖真实录制根因。
    if owned:
      close = getattr(poller, "close", None)
      if callable(close):
        try:
          close()
        except BaseException as close_error:
          if hasattr(body_error, "add_note"):
            body_error.add_note(f"input poller close also failed: {close_error!r}")
    raise
  else:
    if owned:
      # 正常路径中 close 失败就是资源回收主错误，应直接报告给调用方。
      close = getattr(poller, "close", None)
      if callable(close):
        close()


def _source_frame(source: FrameSource, step_index: int) -> np.ndarray:
  # 所有生产/测试 FrameSource 都遵循同一签名，不能用 TypeError fallback 掩盖 frame 内部真实异常。
  return source.frame(step_index)


def _region_from_args(args: argparse.Namespace) -> ScreenCaptureRegion | None:
  # left=None 只出现在全屏 CLI 或测试路径；四个字段成组约束由 _validate_args 保证。
  if args.left is None:
    return None

  # ScreenCaptureRegion 再次校验高宽并提供 Pillow 所需 bbox。
  return ScreenCaptureRegion(args.left, args.top, args.capture_width, args.capture_height)


def _validate_args(args: argparse.Namespace) -> None:
  # ------------------------------- 录制步数与时序 -------------------------------
  # None 表示持续录制；显式步数必须至少写入一帧。
  if args.max_steps is not None:
    if isinstance(args.max_steps, bool) or not isinstance(args.max_steps, Integral):
      raise ValueError("max steps must be an integer")
    if args.max_steps <= 0:
      raise ValueError("max steps must be positive")

  # 非正截图周期会使 deadline 无意义或形成忙循环。
  if isinstance(args.interval_ms, bool) or not isinstance(args.interval_ms, Integral):
    raise ValueError("interval-ms must be an integer")
  if args.interval_ms <= 0:
    raise ValueError("interval-ms must be positive")

  # 非正输入轮询周期会在等待窗口内持续空转。
  if isinstance(args.input_poll_ms, bool) or not isinstance(args.input_poll_ms, Integral):
    raise ValueError("input-poll-ms must be an integer")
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
  if isinstance(png_compression_level, bool) or not isinstance(png_compression_level, Integral):
    raise ValueError("png-compression-level must be an integer")

  # Pillow PNG compress_level 的合法闭区间是 [0, 9]。
  if png_compression_level < 0 or png_compression_level > 9:
    raise ValueError("png-compression-level must be in [0, 9]")

  # ------------------------------- 捕获区域完整性 -------------------------------
  # viewport 四字段必须全空或全有，不能用部分旧值拼出不确定矩形。
  region_values = [args.left, args.top, args.capture_width, args.capture_height]
  if any(value is not None for value in region_values) and any(value is None for value in region_values):
    raise ValueError("viewport-left, viewport-top, viewport-width, and viewport-height must be provided together")

  # 完整 viewport 的四个字段必须是真实整数，不能截断浮点坐标或接受 bool。
  if all(value is not None for value in region_values) and any(
    isinstance(value, bool) or not isinstance(value, Integral)
    for value in region_values
  ):
    raise ValueError("viewport coordinates and dimensions must be integers")

  # 多显示器 left/top 允许为负，只有高宽必须为正。
  if args.capture_width is not None and (args.capture_width <= 0 or args.capture_height <= 0):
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
    if not generation or any(not (character.isascii() and (character.isalnum() or character in "-_")) for character in generation):
      raise ValueError("control-generation may contain only ASCII letters, digits, '-' and '_'")

    # 首尾空白虽然会被校验时忽略，但不能继续进入文件名形成肉眼难辨的不同 generation。
    if generation != control_generation:
      raise ValueError("control-generation cannot contain surrounding whitespace")

  # ------------------------------- Session 文本与状态 -------------------------------
  # 这些字段直接写入 session.json，必须保持稳定 JSON 类型。
  if not isinstance(args.title, str) or not isinstance(args.description, str) or not isinstance(args.task, str):
    raise ValueError("title, description, and task must be strings")

  # task_status 只允许 parser 声明的终态，直接调用 run_recording_session 时同样执行约束。
  if args.task_status not in {"achieved", "failed", "aborted", "invalid"}:
    raise ValueError("task-status is invalid")

  # overwrite 必须是明确布尔配置，数字 0/1 不能被当成 API 布尔值。
  if not isinstance(args.overwrite, bool):
    raise ValueError("overwrite must be a boolean")


def _initial_snapshot(poller: InputPoller, *, realtime: bool) -> GuiInputSnapshot:
  # Raw Input 线程可能在 writer 扫描旧 JSONL 时积累边缘；录制起点只保留此刻真实保持态。
  discard_pending_events = getattr(poller, "discard_pending_events", None)
  if callable(discard_pending_events):
    return discard_pending_events() if realtime else discard_pending_events(timestamp_s=0.0)

  # 测试或其它最小 InputPoller 没有边界清理接口时使用普通 snapshot。
  return poller.snapshot() if realtime else poller.snapshot(timestamp_s=0.0)


def _sample_or_poll_next_input_state(
  poller: InputPoller,
  *,
  baseline: GuiInputSnapshot,
  args: argparse.Namespace,
  frame_step: int,
  frame_timestamp_ms: int,
  frame_start_perf: float,
  realtime: bool,
) -> tuple[GuiInputSnapshot, dict[str, object], str | None]:
  # ------------------------------- 确定性测试采样 -------------------------------
  if not realtime:
    # 测试路径每次直接取得下一快照，不依赖 wall time 或 sleep。
    snapshot = poller.snapshot(timestamp_s=(frame_step + 1) * args.interval_ms / 1000.0)

    # changed 仍使用生产路径同一比较规则，保证测试元数据语义一致。
    changed = _snapshots_differ(baseline, snapshot)
    return snapshot, {
      "strategy": "first_change_after_frame" if changed else "timeout_after_frame",
      "source_step": frame_step,
      "timestamp_ms": frame_timestamp_ms + int(args.interval_ms),
      "latency_ms": int(args.interval_ms),
      "changed": changed,
      "poll_interval_ms": int(args.input_poll_ms),
    }, None

  # ------------------------------- 生产事件驱动采样 -------------------------------
  # realtime 路径等待首个非游标输入边缘或当前截图周期 deadline。
  return _sample_next_input_state(
    poller,
    baseline=baseline,
    args=args,
    frame_step=frame_step,
    frame_timestamp_ms=frame_timestamp_ms,
    frame_start_perf=frame_start_perf,
  )


def _sample_next_input_state(
  poller: InputPoller,
  *,
  baseline: GuiInputSnapshot,
  args: argparse.Namespace,
  frame_step: int,
  frame_timestamp_ms: int,
  frame_start_perf: float,
) -> tuple[GuiInputSnapshot, dict[str, object], str | None]:
  # deadline 从当前帧开始时刻计算，截图耗时属于本帧周期而不是额外叠加。
  deadline = frame_start_perf + int(args.interval_ms) / 1000.0

  # last_snapshot 保存窗口内最近的纯 cursor 状态；超时时仍要保留最终鼠标位置。
  last_snapshot = baseline

  # ------------------------------- 等待输入边缘或控制命令 -------------------------------
  while True:
    # 每轮先检查是否已经到达截图周期上限。
    now = time.perf_counter()
    if now >= deadline:
      break

    # sleep 不越过 deadline，避免固定 poll 间隔把 dt 系统性拉长。
    time.sleep(min(args.input_poll_ms / 1000.0, max(0.0, deadline - now)))

    # 控制命令优先于新输入状态，pause/finish 边界仍与已经捕获的当前帧对齐。
    file_control = _consume_control_file_command(
      getattr(args, "control_file", None),
      allowed={"finish", "pause"},
      control_generation=getattr(args, "control_generation", None),
    )
    if file_control is not None:
      # latency_ms 描述命令相对当前帧捕获起点的到达延迟。
      latency_ms = max(0, int(round((time.perf_counter() - frame_start_perf) * 1000.0)))
      return baseline, {
        "strategy": f"control_{file_control}_after_frame",
        "source_step": frame_step,
        "timestamp_ms": frame_timestamp_ms + latency_ms,
        "latency_ms": latency_ms,
        "changed": False,
        "poll_interval_ms": int(args.input_poll_ms),
      }, file_control

    # snapshot 一次最多消费一个 Raw Input FIFO 边缘，短促 down/up 不会合并消失。
    snapshot = poller.snapshot()
    last_snapshot = snapshot

    # 记录本次采样相对帧起点的真实延迟。
    latency_ms = max(0, int(round((time.perf_counter() - frame_start_perf) * 1000.0)))

    # 纯鼠标移动不提前触发帧；键盘、按钮或滚轮边缘会立即结束等待。
    if _snapshot_has_non_cursor_input_change(baseline, snapshot):
      return snapshot, {
        "strategy": "first_change_after_frame",
        "source_step": frame_step,
        "timestamp_ms": frame_timestamp_ms + latency_ms,
        "latency_ms": latency_ms,
        "changed": True,
        "poll_interval_ms": int(args.input_poll_ms),
      }, None

  # ------------------------------- 周期超时结果 -------------------------------
  # 没有非游标边缘时，用窗口内最后一次快照推进下一帧。
  latency_ms = max(0, int(round((time.perf_counter() - frame_start_perf) * 1000.0)))
  return last_snapshot, {
    "strategy": "timeout_after_frame",
    "source_step": frame_step,
    "timestamp_ms": frame_timestamp_ms + latency_ms,
    "latency_ms": latency_ms,
    "changed": _snapshots_differ(baseline, last_snapshot),
    "poll_interval_ms": int(args.input_poll_ms),
  }, None


def _pause_until_resume_or_finish(
  writer: RecordingSessionWriter,
  poller: InputPoller,
  *,
  args: argparse.Namespace,
  pause_started_wall_time: datetime | None = None,
  pause_started_perf: float | None = None,
) -> tuple[GuiInputSnapshot, bool, int]:
  # writer.pause 接受命令到达时冻结的 wall/perf 起点；直接测试调用则使用 writer 当前时钟。
  writer.pause(
    started_wall_time=pause_started_wall_time,
    started_perf=pause_started_perf,
  )
  try:
    # last_snapshot 初始化为进入暂停后的当前保持态。
    last_snapshot = poller.snapshot()

    # ------------------------------- 暂停状态循环 -------------------------------
    while True:
      # 使用与普通录制相同的短轮询周期，控制窗响应不会被截图 interval 限制。
      time.sleep(args.input_poll_ms / 1000.0)

      # 持续消费暂停期间输入，避免 Raw Input 有界队列因长暂停堆满。
      last_snapshot = poller.snapshot()

      # 暂停态只接受 resume/finish，其它旧状态命令会被消费并丢弃。
      file_control = _consume_control_file_command(
        getattr(args, "control_file", None),
        allowed={"resume", "finish"},
        control_generation=getattr(args, "control_generation", None),
      )
      if file_control == "finish":
        # 丢弃暂停期间尚未消费的尾部边缘，同时保留用户此刻真实按住态供返回值审计。
        last_snapshot = _snapshot_after_discarding_pending_events(poller, fallback=last_snapshot)
        pause = writer.resume()
        return last_snapshot, True, int(0 if pause is None else pause["duration_ms"])
      if file_control == "resume":
        # 恢复后的第一帧必须从新边界开始，暂停期间动作不能泄漏进后续 transition。
        last_snapshot = _snapshot_after_discarding_pending_events(poller, fallback=last_snapshot)
        pause = writer.resume()
        return last_snapshot, False, int(0 if pause is None else pause["duration_ms"])
  except BaseException:
    # 恢复失败不能覆盖 poll/sleep/control 的原始异常，否则现场只剩次生持久化错误。
    try:
      writer.resume()
    except BaseException:
      pass
    raise


def _snapshot_after_discarding_pending_events(
  poller: InputPoller,
  *,
  fallback: GuiInputSnapshot,
) -> GuiInputSnapshot:
  """在支持的生产 poller 上建立新边界；测试 poller 使用已取得快照。"""

  # WindowsRawInputStatePoller 提供该方法；Protocol 保持最小接口以兼容确定性测试替身。
  discard_pending_events = getattr(poller, "discard_pending_events", None)
  if callable(discard_pending_events):
    return discard_pending_events()

  # 没有队列语义的 poller 无需额外清理。
  return fallback


def _snapshots_differ(first: GuiInputSnapshot, second: GuiInputSnapshot) -> bool:
  # 任一持久状态变化，或 second 携带新的区间滚轮事件，都表示两次快照不同。
  return (
    first.cursor_x != second.cursor_x
    or first.cursor_y != second.cursor_y
    or set(first.keys_down) != set(second.keys_down)
    or set(first.mouse_buttons_down) != set(second.mouse_buttons_down)
    # wheel_delta 是区间事件而非保持态；只检查新 snapshot 是否携带滚轮量，不能把 1->0 当成新事件。
    or int(getattr(second, "wheel_delta_x", 0)) != 0
    or int(getattr(second, "wheel_delta_y", 0)) != 0
  )


def _snapshot_has_non_cursor_input_change(first: GuiInputSnapshot, second: GuiInputSnapshot) -> bool:
  # 该谓词故意忽略 cursor；普通移动只在周期帧保存，减少无点击移动产生的高频截图。
  return (
    set(first.keys_down) != set(second.keys_down)
    or set(first.mouse_buttons_down) != set(second.mouse_buttons_down)
    # baseline 中已经消费过的 wheel_delta 不参与比较；只有新 snapshot 的非零增量是新输入。
    or int(getattr(second, "wheel_delta_x", 0)) != 0
    or int(getattr(second, "wheel_delta_y", 0)) != 0
  )


def _default_input_poller() -> InputPoller:
  # ------------------------------- 唯一生产输入后端 -------------------------------
  if sys.platform == "win32":
    # 生产录制固定使用 Raw Input；静默退回轮询会丢失滚轮和短促按键边缘。
    return WindowsRawInputStatePoller()

  # 屏幕录制生产入口只支持 Windows，非 Windows 必须显式注入测试 poller。
  raise OSError("production GUI input recording requires Windows Raw Input")


def _run_timestamp_ms(
  *,
  run_step_index: int,
  frame_start_perf: float,
  start_perf: float,
  paused_effective_ms: int,
  interval_ms: int,
  realtime: bool,
) -> int:
  # 确定性测试严格使用 step_index*interval，不依赖机器执行速度。
  if not realtime:
    return run_step_index * int(interval_ms)

  # 生产时间戳使用单调时钟，并扣除所有已完成暂停段。
  return max(0, int(round((frame_start_perf - start_perf) * 1000.0)) - int(paused_effective_ms))


def next_recording_timestamp_ms(candidate_timestamp_ms: int, *, previous_timestamp_ms: int | None) -> int:
  """把单调时钟候选值转换为 steps.jsonl 使用的严格递增毫秒时间戳。"""

  # 候选值来自非负 session offset 和 perf_counter 差值，防御性拒绝调用方传入负数。
  candidate = int(candidate_timestamp_ms)
  if candidate < 0:
    raise ValueError("candidate_timestamp_ms cannot be negative")

  # 首帧没有前驱，直接保留候选值。
  if previous_timestamp_ms is None:
    return candidate

  # perf_counter 转毫秒时可能发生相同 round 结果；最小推进 1ms，避免产生零时长 transition。
  return max(candidate, int(previous_timestamp_ms) + 1)


def _sleep_until(target_perf: float) -> None:
  # 分段 sleep 让关闭/调试时不会一次长睡，同时最终不越过目标 deadline 太多。
  while True:
    # remaining 每轮重新基于 perf_counter 计算，系统调度延迟不会累积到下一轮。
    remaining = target_perf - time.perf_counter()
    if remaining <= 0:
      return

    # 最长 20ms 的 sleep 在低 CPU 占用和录制响应间折中。
    time.sleep(min(remaining, 0.02))


def _recording_metrics_payload(
  summary: RecordingTimelineSummary,
  metrics: RecordingLoopMetrics,
) -> dict[str, object]:
  # dt 和逐帧性能都来自常量内存聚合值。
  return {
    "dt_min_ms": summary.dt_min_ms,
    "dt_max_ms": summary.dt_max_ms,
    "dt_avg_ms": None if summary.dt_count == 0 else round(summary.dt_sum_ms / summary.dt_count, 3),
    "frame_capture_max_ms": None if metrics.observation_count == 0 else metrics.frame_capture_max_ms,
    "writer_queue_delay_max_ms": (
      None if metrics.observation_count == 0 else metrics.writer_queue_delay_max_ms
    ),
    "control_events": metrics.control_events,
  }


def _clear_control_file(
  path: Path | None,
  *,
  preserve_generation: str | None = None,
) -> None:
  # 没有控制文件时无需清理。
  if path is None:
    return

  # 当前 generation 可能在子进程初始化前已经收到用户命令，不能被当成旧文件删除。
  generation_marker = None if preserve_generation is None else f".{str(preserve_generation)}."

  # 同时清理旧单文件命令、队列命令、临时文件和消费中间文件，避免新进程执行上次遗留动作。
  for candidate in _control_command_artifact_paths(path):
    if generation_marker is not None and generation_marker in candidate.name:
      continue
    try:
      # 控制文件只是进程间通知；杀毒软件等瞬时占用不能阻止录制器初始化，残留文件下次启动还会继续清理。
      candidate.unlink(missing_ok=True)
    except OSError:
      continue


def _consume_control_file_command(
  path: Path | None,
  *,
  allowed: set[str],
  control_generation: str | None = None,
) -> str | None:
  # path=None 表示本次录制没有启用客户端控制协议。
  if path is None:
    return None

  # ------------------------------- 选择并原子认领队首命令 -------------------------------
  # 旧版固定 path 仍可供人工紧急控制；生产 GUI 使用按文件名时间戳排序的独立命令队列。
  candidates = []
  if path.is_file():
    candidates.append(path)
  candidates.extend(sorted(path.parent.glob(f"{path.name}.*.command"), key=lambda candidate: candidate.name))

  # 多个轮询方理论上只存在一个；仍通过 replace 竞争保证同一命令只被消费一次。
  claim_path: Path | None = None
  for candidate in candidates:
    candidate_claim_path = _control_claim_path(candidate)
    try:
      candidate.replace(candidate_claim_path)
    except FileNotFoundError:
      continue
    claim_path = candidate_claim_path
    break

  if claim_path is None:
    # 当前没有待消费命令。
    return None

  try:
    raw = claim_path.read_text(encoding="utf-8").strip()
  except OSError:
    # 无法读取已经认领的命令时丢弃该损坏消息，下一条新命令仍保留在公开 path。
    return None
  finally:
    try:
      # replace 后命令已从公开队列移除；Windows 瞬时删除失败只会留下不可重复消费的 .consuming 文件。
      claim_path.unlink(missing_ok=True)
    except OSError:
      pass

  # 空文件不表示任何动作。
  if not raw:
    return None

  # GUI 写入 JSON object；纯文本兼容仅用于人工紧急控制。
  try:
    payload = json.loads(raw)
    # JSON 控制协议必须是 object；数组/标量按损坏命令丢弃，不能让录制循环崩溃。
    command = payload.get("command", "") if isinstance(payload, dict) else ""
  except json.JSONDecodeError:
    payload = None
    command = raw

  # 启用 generation 后只接收本轮桌面客户端写入的 JSON 命令，旧进程和纯文本命令一律丢弃。
  if control_generation is not None:
    payload_generation = payload.get("generation") if isinstance(payload, dict) else None
    if str(payload_generation) != str(control_generation):
      return None

  # 命令名统一转小写并限制在当前状态允许的集合内。
  command = str(command).strip().lower()
  if command not in allowed:
    return None
  return command


def _control_claim_path(path: Path) -> Path:
  # claim 与公开控制文件位于同一目录，Path.replace 才能提供同文件系统原子认领。
  # pid/thread 后缀让两个意外并发消费者竞争同一 source，而不是互相覆盖同一个 claim 文件。
  return path.with_name(
    f"{path.name}.{os.getpid()}.{threading.get_ident()}.consuming"
  )


def _control_command_artifact_paths(path: Path) -> tuple[Path, ...]:
  # artifacts 覆盖旧固定文件以及当前队列协议可能产生的全部同名前缀文件。
  artifacts = {path, path.with_suffix(path.suffix + ".consuming")}
  artifacts.update(path.parent.glob(f"{path.name}.*.command"))
  artifacts.update(path.parent.glob(f"{path.name}.*.command.tmp"))
  artifacts.update(path.parent.glob(f"{path.name}*.consuming"))
  return tuple(artifacts)


if __name__ == "__main__":
  raise SystemExit(main())
