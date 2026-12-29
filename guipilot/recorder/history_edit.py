"""Permanent removal of a complete, explicitly reset history from a recording.

The active session is not edited while preparing a replacement. PNGs are
immutable and hard-linked on the same volume. JSON logs are private copies.
"""
from __future__ import annotations

from copy import deepcopy
import json
import logging
import os
from pathlib import Path
import re
from uuid import uuid4

from guipilot.capture import (
    PENDING_STEP_EDITS_RECOVERY_NAME, iter_recording_input_events, iter_recording_steps,
    load_recording_session, next_session_metadata_updated_at, recording_output_lock, validate_session_payload,
)
from guipilot.capture.session_recording import validate_task_coverage
from guipilot.capture.history_transaction import ASSETS, JOURNAL, WORK_PREFIX, check_asset_names, check_layout, publish
from guipilot.recording_segments import recording_input_event_timestamp_us, recording_spans
from guipilot.task_hierarchy import session_task_roles
from guipilot.window_samples import build_window_samples
from .history_pages import HistoryPage, history_pages, removal_blocker
from .window_review import _versions


_WINDOW = re.compile(r"(edge-w\d+-l\d+-s)(\d+)-e(\d+)-t(\d+)")
_LOG = logging.getLogger(__name__)


def _counted(rows, total, report, start, end, title, unit):
    """Report after the item was consumed, e.g. after writing its log entry."""
    report(start, title, f"共 {total:,} {unit}")
    stride = max(1, min(128, total // 100))
    for n, row in enumerate(rows, 1):
        yield row
        if n % stride == 0 or n == total:
            report(start + (end-start)*min(1, n/max(1, total)), title, f"{n:,} / {total:,} {unit}")


def _collapse(index, lo, hi):
    return min(index, lo) if index < hi else index - (hi - lo)


def _remaining_segments(items, page):
    for item in items:
        start = _collapse(item["start_step"], page.start_step, page.end_step)
        end = _collapse(item["end_step"], page.start_step, page.end_step)
        if start < end:
            yield {**item, "start_step": start, "end_step": end}


def _capture_profiles(metadata, page, step_count, event_count):
    recorder = metadata["recorder"]
    profiles = recorder.get("capture_segments")
    if not profiles:
        return
    kept = []
    for i, item in enumerate(profiles):
        tail = profiles[i+1] if i+1 < len(profiles) else dict(start_step=step_count, start_event=event_count)
        start = _collapse(item["start_step"], page.start_step, page.end_step)
        event = _collapse(item["start_event"], page.start_event, page.end_event)
        if (start == _collapse(tail["start_step"], page.start_step, page.end_step)
                and event == _collapse(tail["start_event"], page.start_event, page.end_event)):
            continue
        kept.append({**item, "start_step": start, "start_event": event})
    if not kept:
        raise ValueError("无法确定保留素材的采集参数")
    recorder["continuous_capture"] = kept[-1]["continuous_capture"]
    metadata["capture"].update({k: kept[-1][k] for k in ("width", "height", "region")})
    if len(kept) == 1:
        recorder.pop("capture_segments")
    else:
        recorder["capture_segments"] = kept


def _session_after(session, page, step_count, event_count, shift):
    new = deepcopy(session)
    meta = new["session"]
    recorder = meta["recorder"]
    meta["updated_at"] = next_session_metadata_updated_at(meta["updated_at"])
    new["task_segments"] = list(_remaining_segments(new["task_segments"], page))
    new["training_segments"] = list(_remaining_segments(new["training_segments"], page))
    for key in ("frame_training_overrides", "frame_intent_overrides"):
        if key in new:
            new[key] = {str(_collapse(int(k), page.start_step, page.end_step)): v
                        for k, v in new[key].items() if not page.start_step <= int(k) < page.end_step}
    new["pause_segments"] = [
        {**r, "resume_step": _collapse(r["resume_step"], page.start_step, page.end_step)}
        for r in new["pause_segments"] if not page.start_step < r["resume_step"] <= page.end_step
    ]
    spans = recorder["recording_segments"]
    for item in spans[page.end_span:]:
        for field in ("start_step", "end_step"):
            item[field] -= page.frames
        for field in ("start_event", "end_event"):
            item[field] -= page.events
        item["end_us"] -= shift
    del spans[page.first_span:page.end_span]
    previous_roles = session_task_roles(session)
    if any(role != previous_roles[key] for key, role in session_task_roles(new).items()):
        raise ValueError("删除会改变其他历史段的任务角色，请先调整任务编排")
    _capture_profiles(meta, page, step_count, event_count)
    if "supervision_ranges_us" in new:
        ranges = []
        for item in new["supervision_ranges_us"]:
            a, b = item["start_us"], item["end_us"]
            # Slice at the physical clock boundaries; the retained tail is
            # shifted by whole milliseconds, preserving sub-ms input phases.
            if a < page.start_us:
                ranges.append({**item, "end_us": min(b, page.start_us)})
            if b > page.end_us and page.end_step < step_count:
                ranges.append({**item, "start_us": max(a, page.end_us)-shift, "end_us": b-shift})
        new["supervision_ranges_us"] = ranges
    if "window_annotations" in new:
        edits = {}
        for key, item in new["window_annotations"].items():
            match = _WINDOW.fullmatch(key)
            if not match:
                raise ValueError("有无法安全重新编号的旧操作组标注，请先核对素材")
            segment, event, stamp = map(int, match.groups()[1:])
            if page.first_span <= segment < page.end_span:
                continue
            if segment >= page.end_span:
                key = f"{match[1]}{segment-page.parts}-e{event-page.events}-t{stamp-shift}"
            edits[key] = item
        new["window_annotations"] = edits
    validate_session_payload(new)
    validate_task_coverage(new["task_segments"], step_count-page.frames)
    return new


def _retime(observation, page, shift):
    result = dict(observation)
    for name in ("event_index", "next_event_index", "raw_event_start_index", "raw_event_end_index"):
        if result.get(name) is not None:
            result[name] = _collapse(result[name], page.start_event, page.end_event)
    if result.get("source_step") is not None:
        result["source_step"] = _collapse(result["source_step"], page.start_step, page.end_step)
    for name in ("timestamp_ms", "event_timestamp_ms", "event_timestamp_us", "capture_started_ms",
                 "capture_ended_ms", "input_sample_timestamp_ms", "observation_timestamp_us",
                 "capture_started_us", "capture_ended_us", "input_sample_timestamp_us"):
        if result.get(name) is not None:
            result[name] -= shift if name.endswith("_us") else shift // 1000
    return result


def _write_log(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _link(source, destination):
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"图片不存在或不是普通文件：{source.name}")
    try:
        os.link(source, destination)
    except OSError as exc:
        raise RuntimeError(f"无法建立图片硬链接，原录制未修改。请检查磁盘格式和权限：{exc}") from exc


def _kept_steps(steps, page, shift, root, stage):
    previous = None
    for i, step in enumerate(steps):
        if page.start_step <= i < page.end_step:
            continue
        j = i if i < page.start_step else i-page.frames
        src, dst = f"frame_{i:06d}.png", f"frame_{j:06d}.png"
        if step["frame"]["path"] != "frames/" + src:
            raise ValueError("原图索引与文件名不一致")
        _link(root / "frames" / src, stage / "frames" / dst)
        if (root / "thumbnails" / src).exists():
            _link(root / "thumbnails" / src, stage / "thumbnails" / dst)
        item = dict(step, step_index=j, frame=dict(step["frame"], path="frames/" + dst))
        if i >= page.end_step:
            item["timestamp_ms"] -= shift // 1000
            if item.get("input_observation"):
                item["input_observation"] = _retime(item["input_observation"], page, shift)
        item["dt_from_previous_observation_ms"] = 0 if previous is None else item["timestamp_ms"] - previous
        previous = item["timestamp_ms"]
        yield item


def _kept_events(events, page, shift, root, stage):
    # Deduplicated observations can point at an earlier event or a raw
    # frame. Preserve that identity instead of assuming event_index == PNG id.
    predictions = {}
    for i, event in enumerate(events):
        if page.start_event <= i < page.end_event:
            continue
        j = i if i < page.start_event else i-page.events
        delta = 0 if i < page.start_event else shift
        stamp = recording_input_event_timestamp_us(event) - delta
        item = dict(event, event_index=j, timestamp_us=stamp, timestamp_ms=stamp // 1000)
        if (obs := event.get("prediction_observation")) is not None:
            name = obs["frame"]["path"]
            raw = re.fullmatch(r"frames/frame_(\d{6,})\.png", name)
            if raw and not page.start_step <= int(raw[1]) < page.end_step:
                idx = _collapse(int(raw[1]), page.start_step, page.end_step)
                dest = f"frames/frame_{idx:06d}.png"
                if not (root / name).samefile(stage / dest):
                    raise ValueError("预测图引用了错误的原图")
            else:
                if not raw and not re.fullmatch(r"predictions/event_\d{8,}\.png", name):
                    raise ValueError("未知的预测图路径")
                if name not in predictions:
                    predictions[name] = f"predictions/event_{j:08d}.png"
                    _link(root / name, stage / predictions[name])
                dest = predictions[name]
            prediction = dict(obs, frame=dict(obs["frame"], path=dest))
            for field in ("sample_us", "capture_ended_us", "observation_timestamp_us"):
                prediction[field] -= delta
            item["prediction_observation"] = prediction
        yield item


def _clock_shift(page, steps, events):
    """Close the hole in whole milliseconds, preserving exact relative timing.

    A legacy stop image can physically finish *after* its stop. Leave
    sufficient separation for it and for strictly increasing step clocks.
    """
    if page.end_step == len(steps) and page.end_event == len(events):
        return 0
    limit = page.end_us - page.start_us
    if page.end_step < len(steps):
        next_step = steps[page.end_step]
        previous_ms = steps[page.start_step-1]["timestamp_ms"] if page.start_step else -1
        limit = min(limit, (next_step["timestamp_ms"] - previous_ms - 1) * 1000)
        obs = next_step.get("input_observation") or {}
        first = obs.get("capture_started_us", obs.get("capture_ended_us", next_step["timestamp_ms"]*1000))
        limit = min(limit, first-page.start_us)
    if page.end_event < len(events):
        limit = min(limit, recording_input_event_timestamp_us(events[page.end_event])-page.start_us)
    return max(0, limit // 1000 * 1000)


def _check_source(doc):
    root = doc.root
    if (_versions(root, doc.session) != doc.versions or load_recording_session(root) != doc.session):
        raise RuntimeError("素材或标注已变化，请重新载入后再删除")
    for name in (PENDING_STEP_EDITS_RECOVERY_NAME, PENDING_STEP_EDITS_RECOVERY_NAME + ".tmp",
                 ".steps.jsonl.patch.tmp", "session.json.tmp", JOURNAL):
        if (root / name).exists():
            raise RuntimeError(f"有未提交的素材修改，不能删除：{name}")


def _verify(stage, page, original, shift, count, events, report):
    """Re-read with production readers and compare the remaining training examples."""
    session = load_recording_session(stage)
    st = tuple(_counted(iter_recording_steps(stage, recording_session=session),
                        count-page.frames, report, 51, 55, "复核保留画面", "张原图"))
    ev = tuple(_counted(iter_recording_input_events(stage, recording_session=session),
                        events-page.events, report, 55, 63, "复核保留操作", "条输入"))
    if len(st) != count - page.frames or len(ev) != events - page.events:
        raise ValueError("重建后的素材数量不一致")
    recording_spans(session, st, tuple(map(recording_input_event_timestamp_us, ev)))
    def groups(done, total, number):
        report(63 + 12*done/max(1, total), "重建训练样本", f"已整理 {number:,} 个操作组")

    report(63, "重建训练样本", f"合并窗口 {original.window_ms} ms")
    rows = build_window_samples(session, stage, steps=st, events=ev, window_ms=original.window_ms,
                                progress=groups, epoch=0)
    expected = (r for r in original.effective
                if not page.first_span <= r.recording_segment_index < page.end_span)
    for prior, current in _counted(zip(expected, rows, strict=True), len(rows), report, 75, 78,
                                   "核对训练目标与意图", "个操作组"):
        delta = shift if prior.recording_segment_index >= page.end_span else 0
        if (prior.target_start_us-delta != current.target_start_us
                or prior.target_end_us-delta != current.target_end_us
                or prior.observation_us-delta != current.observation_us
                or prior.image_age_us != current.image_age_us
                or prior.target_ids != current.target_ids or prior.prefix_ids != current.prefix_ids
                or prior.executed_history_ids != current.executed_history_ids
                or prior.task_id != current.task_id or prior.task_text != current.task_text
                or prior.subtask_intent != current.subtask_intent
                or prior.supervise_think_open != current.supervise_think_open
                or prior.loss_enabled != current.loss_enabled or prior.context_only != current.context_only
                or prior.history_break != current.history_break or prior.skip_reason != current.skip_reason):
            raise ValueError("重建后其他历史段的训练目标或意图发生变化，已取消删除")
        if prior.image_path and not (original.root / prior.image_path).samefile(stage / current.image_path):
            raise ValueError("重建后训练图片发生变化，已取消删除")


def remove_history_page(doc, page: HistoryPage, *, progress=None):
    """Only called after explicit confirmation of permanent deletion."""
    def report(percent, title, detail):
        nonlocal progress
        if progress is not None:
            try:
                progress(percent, title, detail)
            except Exception:
                # UI disposal must not interrupt committed on-disk cleanup.
                _LOG.warning("停止推送删除进度，继续当前文件事务", exc_info=True)
                progress = None

    if doc.read_only:
        raise RuntimeError("当前会话只读，不能删除")
    root = doc.root
    if root != root.resolve(strict=True) or root == root.parent:
        raise ValueError("录制目录不是有效的本地路径")
    check_layout(root)
    with recording_output_lock(root, kind="guipilot-history-edit"):
        _check_source(doc)
        spans = doc.session["session"]["recorder"].get("recording_segments")
        if not spans:
            raise ValueError("没有已封口的历史段，不能删除")
        steps = tuple(_counted(iter_recording_steps(root, recording_session=doc.session),
                               spans[-1]["end_step"], report, 1, 5, "检查原图索引", "张原图"))
        events = tuple(_counted(iter_recording_input_events(root, recording_session=doc.session),
                                spans[-1]["end_event"], report, 5, 13, "检查键鼠记录", "条输入"))
        pages = history_pages(doc.session, steps, events)
        reason = removal_blocker(doc.session, pages, page)
        if reason:
            raise ValueError(reason)
        shift = _clock_shift(page, steps, events)
        updated = _session_after(doc.session, page, len(steps), len(events), shift)
        report(13, "核对素材文件", "检查图片路径和文件类型")
        file_count = check_asset_names(root, steps, events, progress=lambda n, total:
            report(13 + 11*n/total, "核对素材文件", f"{n:,} / {total:,} 个文件"))
        folder = root / (WORK_PREFIX + uuid4().hex)
        folder.mkdir()
        stage = folder / "new"
        stage.mkdir()
        try:
            for name in ASSETS:
                (stage / name).mkdir()
            _write_log(stage / "steps.jsonl", _counted(_kept_steps(steps, page, shift, root, stage),
                       len(steps)-page.frames, report, 24, 41, "整理保留画面", "张原图"))
            _write_log(stage / "events.jsonl", _counted(_kept_events(events, page, shift, root, stage),
                       len(events)-page.events, report, 41, 51, "整理保留操作", "条输入"))
            _write_log(stage / "session.json", (updated,))
            _verify(stage, page, doc, shift, len(steps), len(events), report)
            _check_source(doc)
            report(78, "提交删除", "正在切换已核验的索引")
            publish(root, folder, progress=lambda n:
                    report(79 + 20*min(n/max(1, file_count), 1), "清理旧文件", f"{n:,} / {file_count:,} 个文件"))
        except BaseException:
            # Only dispose of our own unpublished staging area. An original
            # or a pending journal always wins over cleanup.
            if not (root / JOURNAL).exists() and folder.exists() and not (folder / "original").exists():
                import shutil
                if folder.resolve().parent == root and not folder.is_symlink() and not folder.is_junction():
                    shutil.rmtree(folder, ignore_errors=True)
            raise
    report(100, "删除完成", f"已移除第 {page.number} 段")
