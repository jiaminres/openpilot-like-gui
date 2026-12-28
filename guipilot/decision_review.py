"""Pure review schema; canonical production sampling runs only in a CPU child.

Importing this module never imports torch, data, models, or executor packages.
Raw recording files are read-only. The CLI may write only an AppData cache.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
from typing import Any

DECISION_REVIEW_RECIPE = "canonical_decision_review_v4"


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _relative(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("review image path must be a nonempty relative path")
    path = PurePosixPath(value.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or ":" in value:
        raise ValueError("review image path must stay inside the recording")
    return value


@dataclass(frozen=True, slots=True)
class DecisionReviewActionSegment:
    dt_ms: int
    mode: str | None
    target_keys: tuple[str, ...]
    mouse_buttons: tuple[str, ...]
    abs_x_bin: int | None
    abs_y_bin: int | None
    dx_units: int | None
    dy_units: int | None
    wheel_x: int
    wheel_y: int
    human_summary: str


@dataclass(frozen=True, slots=True)
class DecisionReviewDecision:
    source_step: int
    # A recorded stop can bound the last action without an end picture.
    result_step: int | None
    annotation_step: int
    source_image: str
    result_image: str | None
    task_id: str
    task_text: str
    intention_text: str | None
    included: bool
    decision_start_us: int
    decision_end_us: int
    hold_ms: int
    training_hold_ms: int
    action_token_ids: tuple[int, ...]
    action_segments: tuple[DecisionReviewActionSegment, ...]
    human_action_text: str
    context_only: bool = False


@dataclass(frozen=True, slots=True)
class DecisionReviewScreenshot:
    source_step: int
    role: str
    decision_index: int | None
    task_text: str
    intention_text: str | None


@dataclass(frozen=True, slots=True)
class DecisionReviewProjection:
    session_dir: str
    sources_sha: dict[str, str]
    recipe: str
    cache_key: str
    decisions: tuple[DecisionReviewDecision, ...]
    screenshots: tuple[DecisionReviewScreenshot, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def decision_review_source_versions(session_dir: str | Path) -> dict[str, list[int]]:
    root = Path(session_dir)
    return {name: [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
            for name in ("session.json", "steps.jsonl", "events.jsonl")
            for stat in [(root/name).stat()]}


def decision_review_cache_key(session_dir: str | Path) -> str:
    root = Path(session_dir).resolve()
    package = Path(__file__).parent
    producers = (Path(__file__), package/"capture/session_recording.py",
                 package/"data/session_training.py", package/"data/recording_session.py",
                 package/"recording_segments.py", package/"models/gui_tokens.py", package/"executor/keymap.py")
    payload = dict(recipe=DECISION_REVIEW_RECIPE, root=str(root), sources=decision_review_source_versions(root),
        producers={str(path.relative_to(package)): [path.stat().st_size, path.stat().st_mtime_ns]
                   for path in producers})
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(",", ":")).encode()).hexdigest()


def load_decision_review(path: str | Path) -> DecisionReviewProjection:
    """Read a cached JSON only. Never synchronously invoke the producer."""
    try:
        return _load_decision_review(path)
    except (TypeError,KeyError) as error:
        raise ValueError("invalid cached decision review schema") from error


def _write_projection(handle, projection, progress=None):
    """Stream a standard JSON object, one row per line, without copying the tree."""
    def unpack(obj):
        return {f.name: getattr(obj, f.name) for f in fields(obj)}
    data = unpack(projection)
    rows = (data.pop("decisions"), data.pop("screenshots"))
    count = 0
    total = sum(map(len, rows))
    encode = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"), allow_nan=False, default=unpack).encode
    handle.write(encode(data)[:-1] + ',"decisions":[\n')
    for n, items in enumerate(rows):
        if n:
            handle.write('],"screenshots":[\n')
        for i, item in enumerate(items):
            handle.write(encode(item) + (",\n" if i+1 < len(items) else "\n"))
            count += 1
            if progress and count % 2048 == 0:
                progress(68 + 19*count//total)
    handle.write("]}\n")


def _read_projection(path):
    with Path(path).open(encoding="utf-8") as handle:
        header = handle.readline()
        # Other clients can still produce ordinary compact or pretty JSON.
        if not header.endswith(',"decisions":[\n'):
            return json.loads(header + handle.read())
        data = json.loads(header[:-2] + "[]}")
        data["screenshots"] = []
        for key, end in (("decisions", '],"screenshots":[\n'), ("screenshots", "]}\n")):
            more = False
            for line in handle:
                if line == end:
                    if more:
                        raise ValueError("trailing comma in decision cache")
                    break
                if data[key] and not more:
                    raise ValueError("missing comma in decision cache")
                more = line.endswith(",\n")
                data[key].append(json.loads(line[:-2] if more else line))
            else:
                raise ValueError("incomplete decision cache")
        if handle.read(1):
            raise ValueError("unexpected data after decision cache")
        return data


def _load_decision_review(path: str | Path) -> DecisionReviewProjection:
    value = _read_projection(path)
    if not isinstance(value,dict) or value.get("recipe") != DECISION_REVIEW_RECIPE:
        raise ValueError("unsupported decision review recipe")
    if set(value)!={"session_dir","sources_sha","recipe","cache_key","decisions","screenshots"}:
        raise ValueError("unexpected cached decision review fields")
    decisions = []
    for item in value["decisions"]:
        segments = []
        for raw in item["action_segments"]:
            segment = DecisionReviewActionSegment(**{**raw, "target_keys": tuple(raw["target_keys"]),
                "mouse_buttons": tuple(raw["mouse_buttons"])})
            _integer(segment.dt_ms,"dt_ms",minimum=1)
            if segment.mode not in (None,"absolute_pointer","relative_mouse","wheel"):
                raise ValueError("unsupported review action mode")
            segments.append(segment)
        decision = DecisionReviewDecision(**{**item,"action_segments": tuple(segments),
            "action_token_ids": tuple(item["action_token_ids"])})
        for name in ("source_step","annotation_step","decision_start_us","decision_end_us"):
            _integer(getattr(decision,name),name)
        if decision.decision_end_us <= decision.decision_start_us:
            raise ValueError("review decision must have a later end time")
        if (decision.result_step is None) != (decision.result_image is None):
            raise ValueError("review result index and image must be present together")
        if decision.result_step is not None:
            _integer(decision.result_step, "result_step", minimum=decision.source_step + 1)
            _relative(decision.result_image)
        if (type(decision.included) is not bool or type(decision.context_only) is not bool
                or decision.included and decision.context_only or not segments):
            raise ValueError("review decision needs inclusion state and full action segments")
        if (not isinstance(decision.task_text,str) or not isinstance(decision.task_id,str)
                or decision.intention_text is not None and not isinstance(decision.intention_text,str)):
            raise ValueError("review task and intention must be text")
        _relative(decision.source_image)
        _integer(decision.hold_ms,"hold_ms",minimum=1)
        if decision.training_hold_ms != sum(segment.dt_ms for segment in segments):
            raise ValueError("review action duration differs from its DT segments")
        if any(type(token) is not int or token<0 for token in decision.action_token_ids):
            raise ValueError("review action tokens must be nonnegative integers")
        decisions.append(decision)
    screenshots = tuple(DecisionReviewScreenshot(**item) for item in value["screenshots"])
    if any(row.role not in ("decision_source","final_result","semantic_boundary","observation") for row in screenshots):
        raise ValueError("unsupported review screenshot role")
    for row in screenshots:
        _integer(row.source_step,"screenshot source_step")
        if row.decision_index is not None and not 0<=_integer(row.decision_index,"decision_index")<len(decisions):
            raise ValueError("review screenshot references an absent decision")
        if row.role != "decision_source" and row.decision_index is not None:
            raise ValueError("a non-decision picture must not advertise a pending action")
        if row.role=="decision_source" and (row.decision_index is None
                or decisions[row.decision_index].source_step!=row.source_step):
            raise ValueError("review source image and action do not refer to the same decision")
        if not isinstance(row.task_text,str) or row.intention_text is not None and not isinstance(row.intention_text,str):
            raise ValueError("review boundary annotations must be text")
    if [row.source_step for row in screenshots]!=sorted({row.source_step for row in screenshots}):
        raise ValueError("review screenshots must be unique and chronologically ordered")
    by_source = {row.source_step: row for row in screenshots}
    for index, decision in enumerate(decisions):
        screen = by_source.get(decision.source_step)
        if screen is None or screen.role != "decision_source" or screen.decision_index != index:
            raise ValueError("review decision must refer to its own editable source image")
        if decision.result_step is not None and decision.result_step not in by_source:
            raise ValueError("review decision refers to an absent result image")
    hashes = value["sources_sha"]
    if (not isinstance(hashes,dict) or set(hashes)!={"session.json","steps.jsonl","events.jsonl"}
            or any(not isinstance(v,str) or len(v)!=64 or any(c not in "0123456789abcdef" for c in v)
                   for v in hashes.values())):
        raise ValueError("review cache needs exact source digests")
    if not isinstance(value["cache_key"],str) or len(value["cache_key"])!=64:
        raise ValueError("invalid review cache key")
    return DecisionReviewProjection(str(value["session_dir"]),dict(hashes),value["recipe"],value["cache_key"],
        tuple(decisions),screenshots)


def _key_name(vk: int) -> str:
    if 0x41<=vk<=0x5A or 0x30<=vk<=0x39:
        return chr(vk)
    if 0x70<=vk<=0x7B:
        return f"F{vk-0x70+1}"
    if 0x60<=vk<=0x69:
        return f"小键盘{vk-0x60}"
    return {0x11:"Ctrl",0x12:"Alt",0x10:"Shift",0x0D:"Enter",0x1B:"Esc",0x09:"Tab",0x20:"Space",
        0x08:"Backspace",0x26:"上方向键",0x28:"下方向键",0x25:"左方向键",0x27:"右方向键",
        0x2E:"Delete",0x2D:"Insert",0x24:"Home",0x23:"End",0x21:"PageUp",0x22:"PageDown",0x14:"CapsLock"}[vk]


def _action_segment(step, keyboard) -> DecisionReviewActionSegment:
    keys = tuple(_key_name(keyboard[f"gui_key_{index:03d}"]) for index in step.key_down_ids)
    buttons = tuple(step.mouse_buttons_down)
    parts = ["按键："+("、".join(keys) if keys else "无按下")]
    names = {"left":"左键","right":"右键","middle":"中键","x1":"侧键1","x2":"侧键2"}
    parts.append("鼠标："+("、".join(names[name] for name in buttons) if buttons else "无按下"))
    if step.mode=="absolute_pointer":
        parts.append(f"指针位置({step.abs_x_bin/1023:.1%}, {step.abs_y_bin/1023:.1%})")
    elif step.mode=="relative_mouse":
        parts.append(f"鼠标相对移动({step.dx_units}, {step.dy_units})")
    elif step.mode=="wheel":
        parts.append(f"滚轮(横向{step.wheel_x}, 纵向{step.wheel_y})")
    parts.append(f"保持{step.dt_ms}毫秒")
    return DecisionReviewActionSegment(step.dt_ms,step.mode,keys,buttons,step.abs_x_bin,step.abs_y_bin,
        step.dx_units,step.dy_units,step.wheel_x,step.wheel_y,"；".join(parts))


def build_decision_review(session_dir: str | Path, *, turns=None, steps=None, session=None,
                          progress=None) -> DecisionReviewProjection:
    """CPU-child only. Reuse exact load_turns, never derive decisions twice.

    Optional already-loaded canonical objects let conversion audits reuse the
    same producer result. Nothing here writes recording files or lock files.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    from guipilot.data.session_training import (load_turns,frame_intent_override_for_step,segment_for_step,
        resolve_task_text,resolve_training_mode,resolve_assistant_intent_text,step_is_segment_boundary)
    from guipilot.data.recording_segments import is_terminal
    from guipilot.capture import iter_recording_steps,load_recording_session
    from guipilot.actions.parser import parse_gui_action_tokens
    from guipilot.executor.keymap import GUI_KEY_WINDOWS_VK

    root = Path(session_dir).resolve()
    before = decision_review_source_versions(root)
    producer_key = decision_review_cache_key(root)
    sha = {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in before}
    if session is None:
        session = load_recording_session(root)
    if progress:
        progress(10)
    read_here = steps is None
    if read_here:
        steps = tuple(iter_recording_steps(root))
    else:
        steps = tuple(steps)
    if turns is None:
        if progress:
            progress(19)
        turns,_ = load_turns((root,), raw_task_labels=True, _review_steps=steps if read_here else None)
    positions = {int(step["step_index"]): index for index,step in enumerate(steps)}
    if len(positions)!=len(steps):
        raise ValueError("recording steps must have unique indices")
    decisions = []
    for turn in turns:
        if progress and len(decisions) % 1024 == 0:
            progress(44 + 12*len(decisions)//len(turns))
        if turn.session_dir != root and Path(turn.session_dir).resolve() != root:
            raise ValueError("review decisions must belong to the selected recording")
        source = positions[turn.source_step]
        result = positions[turn.target_step] if turn.target_step is not None else None
        annotation = positions[turn.annotation_step] if turn.annotation_step is not None else source
        if (str(steps[source]["frame"]["path"])!=turn.current_frame_path
                or (result is None) != (turn.result_frame_path is None)
                or result is not None and (
                    result <= source or str(steps[result]["frame"]["path"]) != turn.result_frame_path)):
            raise ValueError("canonical decision pictures do not match recording steps")
        segments = tuple(_action_segment(part,GUI_KEY_WINDOWS_VK)
            for part in parse_gui_action_tokens(turn.action_token_ids,strict=True).steps)
        decisions.append(DecisionReviewDecision(source,result,annotation,_relative(turn.current_frame_path),
            _relative(turn.result_frame_path) if result is not None else None,
            turn.task_id,turn.task_text,turn.assistant_intent_text,turn.loss_enabled,
            turn.decision_start_us,turn.decision_end_us,turn.dt_ms,sum(part.dt_ms for part in segments),
            tuple(turn.action_token_ids),segments,"\n".join(part.human_summary for part in segments),
            context_only=turn.training_mode.source == "context_only"))
    screenshots = {item.source_step: DecisionReviewScreenshot(item.source_step,"decision_source",index,
        item.task_text,item.intention_text) for index,item in enumerate(decisions)}
    for item in decisions:
        if item.result_step is None:
            continue
        screenshots.setdefault(item.result_step,DecisionReviewScreenshot(item.result_step,"final_result",None,
            resolve_task_text(session,int(steps[item.result_step]["step_index"])),None))
    previous = None
    for index,step in enumerate(steps):
        if progress and index % 1024 == 0:
            progress(56 + 11*index//len(steps))
        key = int(step["step_index"])
        task = segment_for_step(session.get("task_segments",()),key)
        policy = ("" if task is None else task.get("task_id",""),resolve_task_text(session,key),
                  resolve_training_mode(session,key).mode,step["input_state"].get("focus"))
        intent = frame_intent_override_for_step(session,key)
        # An appended run owns a fresh initial task. Its warm-up screenshot
        # alone is not an extra decision between the old stop and the first action.
        observation = step.get("input_observation") or {}
        initial = observation.get("frame_role") == "initial" or observation.get("strategy") == "initial_snapshot"
        changed = previous is not None and (policy[1:] != previous[1:] or (
            policy[0] != previous[0] and not initial))
        # Include every real terminal, even for an idle segment. Task/intent
        # changes at a stop must not turn that picture into an editable action.
        if is_terminal(step):
            if index in screenshots and screenshots[index].role == "decision_source":
                raise ValueError("a terminal snapshot cannot be the start of a new action")
            screenshots[index] = DecisionReviewScreenshot(index,"final_result",None,policy[1],
                resolve_assistant_intent_text(session,key))
        elif (intent is not None or changed
                or step_is_segment_boundary(session.get("pause_segments",()),key)):
            if index not in screenshots or screenshots[index].role!="decision_source":
                screenshots[index] = DecisionReviewScreenshot(index,"semantic_boundary",None,policy[1],
                    resolve_assistant_intent_text(session,key))
        if initial or observation.get("strategy") in ("event_primary", "late_interval_observation"):
            # Starting a recording is an observation even if a closer
            # edge picture wins. A resampled recording may also retain an
            # earlier picture for lookback without keeping its motion event.
            screenshots.setdefault(index, DecisionReviewScreenshot(index, "observation", None, policy[1], None))
        previous = policy
    if steps:
        last = len(steps)-1
        # A stopped, idle recording may have only its initial screenshot.
        # Retain a way to view it, but don't call it a result of an action.
        screenshots.setdefault(last,DecisionReviewScreenshot(last,"observation",None,
            resolve_task_text(session,int(steps[last]["step_index"])),None))
    if decision_review_source_versions(root)!=before or sha!={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in sha}:
        raise RuntimeError("recording changed while creating its decision review")
    if decision_review_cache_key(root)!=producer_key:
        raise RuntimeError("decision review producer changed while creating its cache")
    return DecisionReviewProjection(str(root),sha,DECISION_REVIEW_RECIPE,producer_key,
        tuple(decisions),tuple(screenshots[index] for index in sorted(screenshots)))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build a read-only canonical decision review cache in AppData")
    parser.add_argument("--session-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    output = args.output.resolve()
    appdata = Path(os.environ["LOCALAPPDATA"]).resolve()
    if not output.is_relative_to(appdata) or output.is_relative_to(args.session_dir.resolve()):
        parser.error("review cache output must be inside local AppData, outside the recording")
    progress = (lambda n: print(f"progress:{n}", flush=True)) if args.progress else None
    projection = build_decision_review(args.session_dir, progress=progress)
    output.parent.mkdir(parents=True,exist_ok=True)
    descriptor,path = tempfile.mkstemp(prefix=".decision-review-",suffix=".json",dir=output.parent)
    temporary = Path(path)
    try:
        with os.fdopen(descriptor,"w",encoding="utf-8") as handle:
            _write_projection(handle, projection, progress)
            handle.flush()
            os.fsync(handle.fileno())
        if progress:
            progress(87)
        load_decision_review(temporary)
        os.replace(temporary,output)
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps(dict(output=str(output),recipe=projection.recipe,cache_key=projection.cache_key),ensure_ascii=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
