"""Atomic session replacement. Old files exist only until a confirmed edit commits."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re

from .session_lock import recording_output_lock


WORK_PREFIX = ".guipilot-history-edit-"
JOURNAL = ".guipilot-history-transaction"
ASSETS = ("frames", "predictions", "thumbnails")
LOGS = ("steps.jsonl", "events.jsonl", "session.json")
MEMBERS = (*ASSETS, *LOGS)


def _plain(path, directory):
    if (path.is_symlink() or path.is_junction() or
            (path.exists() and not (path.is_dir() if directory else path.is_file()))):
        raise ValueError(f"素材路径异常，无法安全切换：{path.name}")


def check_layout(root):
    for name in (*MEMBERS, JOURNAL, "recording.lock"):
        _plain(root / name, name in ASSETS)


def check_asset_names(root, steps, events, *, progress=None):
    """Never sweep user files, subdirectories or unknown images into a deletion."""
    frames = {f"frame_{i:06d}.png" for i in range(len(steps))}
    predicted = {p["frame"]["path"].split("/")[-1] for event in events
                 if (p := event.get("prediction_observation")) and p["frame"]["path"].startswith("predictions/")}
    # One listing per directory gives an exact cleanup count, including optional
    # thumbnails and deduplicated prediction pictures, without opening any PNGs.
    files = {name: os.listdir(root / name) for name in ASSETS if (root / name).exists()}
    total = sum(map(len, files.values()))
    checked = 0
    for directory, names in files.items():
        allowed = predicted if directory == "predictions" else frames
        folder = root / directory
        for name in names:
            path = folder / name
            if name not in allowed:
                raise ValueError(f"发现未登记的文件，请先移出后再删除：{path}")
            _plain(path, False)
            checked += 1
            if progress and (checked % 128 == 0 or checked == total):
                progress(checked, total)
    return total


def _work_path(root, token):
    if not isinstance(token, str) or not re.fullmatch(r"[0-9a-f]{32}", token):
        raise ValueError("历史段临时目录标识无效")
    folder = root / (WORK_PREFIX + token)
    _plain(folder, True)
    if folder.resolve().parent != root.resolve() or root.resolve() == root.resolve().parent:
        raise ValueError("历史段临时目录位置无效")
    return folder


def _backout(root, folder, present):
    stage, old = folder / "new", folder / "original"
    for name in reversed(MEMBERS):
        active = root / name
        previous, pending = old / name, stage / name
        if name in present and not previous.exists():
            if not active.exists() or not pending.exists():
                raise RuntimeError(f"恢复文件不完整，请保留临时目录：{folder}")
            continue
        if not pending.exists() and active.exists():
            active.rename(pending)
        if previous.exists():
            if active.exists():
                raise RuntimeError(f"恢复时发现意外文件：{active}")
            previous.rename(active)
    _record_phase(root, folder, present, "rolled_back")
    _finish_cleanup(root, folder, "rolled_back")


def _record_phase(root, folder, present, phase):
    pending = folder / "pending"
    with pending.open("x", encoding="utf-8") as handle:
        json.dump(dict(folder=folder.name.removeprefix(WORK_PREFIX), present=present, phase=phase),
                  handle, default=list)
        handle.flush()
        os.fsync(handle.fileno())
    pending.replace(root / JOURNAL)


def _finish_cleanup(root, folder, phase, *, progress=None):
    """Idempotent after commit. Never follow links or recursively remove an unknown path."""
    for name in LOGS:
        if not (root / name).is_file():
            raise RuntimeError("缺少已提交的录制索引，无法清理临时文件")
    cleaned = 0
    if folder.exists():
        for sub in ("new", "original"):
            path = folder / sub
            _plain(path, True)
            if not path.exists():
                continue
            if sub == ("original" if phase == "committed" else "new"):
                for name in MEMBERS:
                    member = path / name
                    _plain(member, name in ASSETS)
                    if not member.exists():
                        continue
                    if name in LOGS:
                        member.unlink()
                        continue
                    pattern = r"event_[0-9]{8,}\.png" if name == "predictions" else r"frame_[0-9]{6,}\.png"
                    for image in member.iterdir():
                        if not re.fullmatch(pattern, image.name):
                            raise RuntimeError(f"临时目录存在非录制文件：{image}")
                        _plain(image, False)
                        image.unlink()
                        cleaned += 1
                        if progress and cleaned % 64 == 0:
                            progress(cleaned)
                    member.rmdir()
            path.rmdir()
        folder.rmdir()
    if progress and cleaned % 64:
        progress(cleaned)
    (root / JOURNAL).unlink()


def recover_interrupted_edit(root: Path):
    """Only the annotation loader repairs a previously confirmed operation."""
    marker = root / JOURNAL
    if not marker.exists():
        return False
    check_layout(root)
    with recording_output_lock(root, kind="guipilot-history-recovery"):
        if not marker.exists():
            return False
        payload = json.loads(marker.read_text(encoding="utf-8"))
        token = payload["folder"]
        present = payload["present"]
        phase = payload.get("phase")
        if (phase not in ("publishing", "committed", "rolled_back") or not isinstance(present, list)
                or not set(LOGS) <= set(present) <= set(MEMBERS)):
            raise ValueError("历史段恢复记录不完整")
        folder = _work_path(root, token)
        if phase != "publishing":
            _finish_cleanup(root, folder, phase)
            return True
        for path in (folder, folder / "new", folder / "original"):
            _plain(path, True)
            if not path.is_dir():
                raise RuntimeError(f"找不到恢复目录：{path}")
            for name in MEMBERS:
                _plain(path / name, name in ASSETS)
        pending = folder / "pending"
        _plain(pending, False)
        pending.unlink(missing_ok=True)
        _backout(root, folder, present)
        return True


def publish(root, folder, *, progress=None):
    """Before commit, roll back. After commit, only finish removing old files."""
    if folder != _work_path(root, folder.name.removeprefix(WORK_PREFIX)):
        raise ValueError("临时目录与当前录制不匹配")
    old, stage = folder / "original", folder / "new"
    old.mkdir()
    present = [name for name in MEMBERS if (root / name).exists()]
    check_layout(root)
    marker = root / JOURNAL
    if marker.exists():
        raise RuntimeError("尚有未完成的历史段操作，请先重新载入")
    _record_phase(root, folder, present, "publishing")
    try:
        for name in ("session.json", *[n for n in present if n != "session.json"]):
            (root / name).rename(old / name)
        for name in MEMBERS:
            (stage / name).rename(root / name)
        _record_phase(root, folder, present, "committed")
    except BaseException:
        (folder / "pending").unlink(missing_ok=True)
        _backout(root, folder, present)
        raise
    try:
        _finish_cleanup(root, folder, "committed", progress=progress)
    except (OSError, RuntimeError, ValueError) as exc:
        raise RuntimeError(f"已提交删除，磁盘清理尚未完成。请重新载入原目录以继续清理：{exc}") from exc
