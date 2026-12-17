"""Download an explicitly pinned model into its own directory, without Torch.

This is a network/disk preparation step, not a model load or GPU test.
Existing unmanaged directories are refused so a base model cannot overwrite
an artifact. Completed Hub files are reusable across bounded retries; reuse
of partial files is NOT guaranteed by the installed Hub transport. The helper
does not delete pre-existing partial files or count them as reusable space.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import errno
import json
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any, Callable


RECEIPT_NAME = "guipilot_download_receipt.json"
RECEIPT_VERSION = 2
DEFAULT_MAX_ATTEMPTS = 8
DEFAULT_RETRY_BACKOFF_SECONDS = 5.0
DEFAULT_RETRY_BACKOFF_MAX_SECONDS = 60.0
SAFETY_HEADROOM_BYTES = 10 * 1024**3


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_receipt(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(
            json.dumps(state, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def incomplete_file_inventory(destination: Path) -> list[dict[str, Any]]:
    cache_root = destination / ".cache" / "huggingface" / "download"
    if not cache_root.is_dir():
        return []
    output: list[dict[str, Any]] = []
    for path in sorted(cache_root.rglob("*.incomplete")):
        try:
            size = int(path.stat().st_size)
        except OSError:
            continue
        output.append(
            {
                "path": path.relative_to(destination).as_posix(),
                "bytes": size,
            }
        )
    return output


def refresh_progress_state(
    state: dict[str, Any],
    destination: Path,
    *,
    weight_files: dict[str, int] | None = None,
) -> None:
    incomplete = incomplete_file_inventory(destination)
    state["incomplete_files"] = incomplete
    state["incomplete_bytes"] = sum(int(item["bytes"]) for item in incomplete)
    expected = weight_files or {
        str(name): int(size)
        for name, size in state.get("weight_files", {}).items()
    }
    completed = {
        name: size
        for name, size in expected.items()
        if (destination / name).is_file()
        and int((destination / name).stat().st_size) == int(size)
    }
    state["completed_weight_files"] = len(completed)
    state["completed_weight_bytes"] = sum(completed.values())
    state["updated_at"] = utc_now()


def error_payload(exc: BaseException, *, stage: str, attempt: int) -> dict[str, Any]:
    return {
        "stage": stage,
        "attempt": int(attempt),
        "type": f"{type(exc).__module__}.{type(exc).__name__}",
        "message": str(exc),
        "at": utc_now(),
    }


def is_retryable_download_error(exc: BaseException) -> bool:
    """Classify transport failures broadly while stopping permanent mistakes."""

    class_name = type(exc).__name__
    if class_name in {
        "GatedRepoError",
        "RepositoryNotFoundError",
        "RevisionNotFoundError",
        "EntryNotFoundError",
        "BadRequestError",
    }:
        return False
    status_code = getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(status_code, int):
        return status_code in {408, 409, 425, 429} or status_code >= 500
    if isinstance(exc, OSError) and exc.errno in {
        errno.EACCES,
        errno.EPERM,
        errno.ENOSPC,
        errno.EROFS,
    }:
        return False
    # RemoteProtocolError, transport timeouts, connection resets, and Hub
    # wrappers vary across httpx/huggingface_hub versions. Unknown exceptions
    # are still bounded by max_attempts and recorded before retry.
    return True


def retry_delay_seconds(attempt: int, *, initial: float, maximum: float) -> float:
    return min(float(maximum), float(initial) * (2 ** max(0, int(attempt) - 1)))


def run_with_receipt_retries(
    operation: Callable[[], Any],
    *,
    stage: str,
    max_attempts: int,
    backoff_seconds: float,
    backoff_max_seconds: float,
    destination: Path,
    receipt: Path,
    state: dict[str, Any],
    counter_name: str,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    for invocation_attempt in range(1, max_attempts + 1):
        state[counter_name] = int(state.get(counter_name, 0)) + 1
        state["status"] = "resolving" if stage == "resolve" else "downloading"
        state["active_stage"] = stage
        state["invocation_attempt"] = invocation_attempt
        refresh_progress_state(state, destination)
        atomic_write_receipt(receipt, state)
        try:
            return operation()
        except Exception as exc:
            final = (
                invocation_attempt >= max_attempts
                or not is_retryable_download_error(exc)
            )
            state["last_error"] = error_payload(
                exc,
                stage=stage,
                attempt=invocation_attempt,
            )
            state["status"] = "failed" if final else "retrying"
            state["retryable"] = bool(not final)
            refresh_progress_state(state, destination)
            if final:
                state["failed_at"] = utc_now()
            atomic_write_receipt(receipt, state)
            print(
                json.dumps(
                    {
                        "stage": state["status"],
                        "operation": stage,
                        "attempt": invocation_attempt,
                        "max_attempts": max_attempts,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "incomplete_bytes": state.get("incomplete_bytes", 0),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            if final:
                raise
            delay = retry_delay_seconds(
                invocation_attempt,
                initial=backoff_seconds,
                maximum=backoff_max_seconds,
            )
            state["next_retry_delay_seconds"] = delay
            atomic_write_receipt(receipt, state)
            sleep_fn(delay)
    raise AssertionError("bounded retry loop exited without a result")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-id", required=True, help="Official Qwen/<model> Hub repository"
    )
    parser.add_argument("--local-dir", type=Path, required=True)
    parser.add_argument(
        "--revision", help="Immutable Hub commit; omitted means resolve main ONCE"
    )
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS)
    parser.add_argument(
        "--retry-backoff-seconds",
        type=float,
        default=DEFAULT_RETRY_BACKOFF_SECONDS,
    )
    parser.add_argument(
        "--retry-backoff-max-seconds",
        type=float,
        default=DEFAULT_RETRY_BACKOFF_MAX_SECONDS,
    )
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.model_id.startswith("Qwen/") or args.model_id.count("/") != 1:
        parser.error("Use an explicit official Qwen/<model> repository")
    if args.max_workers < 1 or args.max_workers > 4:
        parser.error("max-workers must be between 1 and 4")
    if args.max_attempts < 1 or args.max_attempts > 20:
        parser.error("max-attempts must be between 1 and 20")
    if any(not math.isfinite(value) or value < 0 for value in (
        args.retry_backoff_seconds, args.retry_backoff_max_seconds,
    )):
        parser.error("retry backoff must be finite and non-negative")
    if args.retry_backoff_max_seconds > 60:
        parser.error("maximum retry backoff cannot exceed 60 seconds")
    if args.retry_backoff_seconds > args.retry_backoff_max_seconds:
        parser.error("initial retry backoff cannot exceed maximum backoff")

    destination = args.local_dir.resolve()
    if destination == Path(destination.anchor) or destination == Path.home().resolve():
        parser.error("Use a dedicated model subdirectory")
    receipt = destination / RECEIPT_NAME
    previous = (
        json.loads(receipt.read_text(encoding="utf-8"))
        if receipt.is_file()
        else None
    )
    if destination.exists() and any(destination.iterdir()) and previous is None:
        parser.error(
            "Refusing to overwrite an existing directory not managed by this downloader"
        )
    if previous and previous.get("model_id") != args.model_id:
        raise RuntimeError("Directory belongs to another model; choose a new directory")
    if (
        previous
        and args.revision
        and previous.get("revision")
        and previous.get("revision") != args.revision
    ):
        raise RuntimeError(
            "Directory belongs to another model/revision; choose a new directory"
        )
    resolved_request_revision = (
        args.revision
        or (str(previous.get("revision")) if previous and previous.get("revision") else None)
        or "main"
    )

    destination.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = dict(previous or {})
    state.update(
        {
            "version": RECEIPT_VERSION,
            "model_id": args.model_id,
            "requested_revision": resolved_request_revision,
            "max_attempts_per_invocation": args.max_attempts,
            "max_workers": args.max_workers,
            "ordinary_http": True,
            "resume_granularity": "completed-files-only",
            "partial_file_reuse_guaranteed": False,
            "started_at": state.get("started_at", utc_now()),
            "resumed_at": utc_now(),
        }
    )
    state.pop("resumable", None)
    refresh_progress_state(state, destination)
    atomic_write_receipt(receipt, state)

    # Use ordinary HTTP without promising that the installed Hub version reuses
    # partial files. Some releases intentionally use unique per-attempt temps.
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    from huggingface_hub import HfApi, snapshot_download

    info = run_with_receipt_retries(
        lambda: HfApi().model_info(
            args.model_id,
            revision=resolved_request_revision,
            files_metadata=True,
        ),
        stage="resolve",
        max_attempts=args.max_attempts,
        backoff_seconds=args.retry_backoff_seconds,
        backoff_max_seconds=args.retry_backoff_max_seconds,
        destination=destination,
        receipt=receipt,
        state=state,
        counter_name="resolve_attempts",
    )
    if not info.sha:
        raise RuntimeError("Hub did not provide an immutable model revision")
    if previous and (
        previous.get("model_id") != args.model_id
        or previous.get("revision") != info.sha
    ):
        raise RuntimeError(
            "Directory belongs to another model/revision; choose a new directory"
        )

    weight_files = {
        entry.rfilename: int(entry.size or 0)
        for entry in info.siblings
        if entry.rfilename.endswith(".safetensors")
    }
    weight_bytes = sum(weight_files.values())
    if not args.metadata_only and not weight_files:
        raise RuntimeError("Hub repository has no safetensors weight files")
    state.update(
        {
            "revision": info.sha,
            "weight_bytes": weight_bytes,
            "weight_files": weight_files,
        }
    )
    refresh_progress_state(state, destination, weight_files=weight_files)

    ancestor = destination
    while not ancestor.exists():
        ancestor = ancestor.parent
    remaining = sum(
        size
        for name, size in weight_files.items()
        if not (destination / name).is_file()
        or (destination / name).stat().st_size != size
    )
    required = (0 if args.metadata_only else remaining) + SAFETY_HEADROOM_BYTES
    state["required_free_bytes"] = required
    state["disk_free_bytes_before_download"] = int(shutil.disk_usage(ancestor).free)
    if state["disk_free_bytes_before_download"] < required:
        state["status"] = "failed"
        state["last_error"] = {
            "stage": "preflight",
            "type": "InsufficientDiskSpace",
            "message": (
                f"Insufficient disk space: need {required} free bytes including "
                "safety headroom"
            ),
            "at": utc_now(),
        }
        state["failed_at"] = utc_now()
        atomic_write_receipt(receipt, state)
        raise RuntimeError(state["last_error"]["message"])
    atomic_write_receipt(receipt, state)

    patterns = ["*.json", "merges.txt", "*.model", "LICENSE*", "README.md"]
    if not args.metadata_only:
        patterns.append("*.safetensors")
    print(
        json.dumps(
            {
                "stage": "download",
                "model_id": args.model_id,
                "revision": info.sha,
                "destination": str(destination),
                "expected_weight_bytes": weight_bytes,
                "observed_incomplete_bytes": state.get("incomplete_bytes", 0),
                "resume_granularity": state["resume_granularity"],
                "max_attempts": args.max_attempts,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    run_with_receipt_retries(
        lambda: snapshot_download(
            repo_id=args.model_id,
            revision=info.sha,
            local_dir=destination,
            allow_patterns=patterns,
            max_workers=args.max_workers,
        ),
        stage="download",
        max_attempts=args.max_attempts,
        backoff_seconds=args.retry_backoff_seconds,
        backoff_max_seconds=args.retry_backoff_max_seconds,
        destination=destination,
        receipt=receipt,
        state=state,
        counter_name="download_attempts",
    )
    if not args.metadata_only:
        mismatches = [
            name
            for name, size in weight_files.items()
            if not (destination / name).is_file()
            or (destination / name).stat().st_size != size
        ]
        if mismatches:
            error = RuntimeError(f"Missing/truncated model shards: {mismatches}")
            state["status"] = "failed"
            state["last_error"] = error_payload(
                error,
                stage="verify",
                attempt=int(state.get("download_attempts", 0)),
            )
            state["failed_at"] = utc_now()
            refresh_progress_state(state, destination, weight_files=weight_files)
            atomic_write_receipt(receipt, state)
            raise error

    state["status"] = "metadata-ready" if args.metadata_only else "complete"
    state["verification"] = (
        "metadata-only" if args.metadata_only else "all-shard-sizes"
    )
    state["finished_at"] = utc_now()
    state.pop("next_retry_delay_seconds", None)
    state["retryable"] = False
    refresh_progress_state(state, destination, weight_files=weight_files)
    atomic_write_receipt(receipt, state)
    print(
        json.dumps(
            {
                "stage": state["status"],
                "destination": str(destination),
                "verification": state["verification"],
                "download_attempts": state.get("download_attempts", 0),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
