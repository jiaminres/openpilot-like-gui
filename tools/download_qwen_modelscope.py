"""Pinned official ModelScope download, explicitly bypassing local HTTP proxies.

Metadata uses HTTPX trust_env=False. File transfers use curl --noproxy '*',
with resumable partials; SHA-256 and size are checked before publication.
No model imports, GPU allocation, system-proxy changes, or remote-code execution.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import threading
from urllib.parse import urlencode

from filelock import FileLock
import httpx


RECEIPT_NAME = "guipilot_download_receipt.json"
CHUNK_BYTES = 32 * 1024 * 1024


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_target(root: Path, name: str) -> Path:
    relative = PurePosixPath(name)
    if (not name or not relative.parts or relative.is_absolute() or ".." in relative.parts
            or "\\" in name or ":" in name):
        raise ValueError(f"Unsafe repository path: {name!r}")
    target = root.joinpath(*relative.parts)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Repository path escapes destination: {name!r}")
    return target


def curl_command(curl: str, url: str, piece: Path, headers: Path, start: int, end: int) -> list[str]:
    return [curl, "--disable", "--noproxy", "*", "--location", "--fail", "--silent", "--show-error",
            "--proto", "=https", "--proto-redir", "=https", "--range", f"{start}-{end}",
            "--dump-header", str(headers), "--max-filesize", str(end - start + 1),
            "--max-time", "120",
            "--connect-timeout", "10", "--speed-time", "30", "--speed-limit", "1024",
            "--retry", "4", "--retry-delay", "2", "--retry-all-errors",
            "--retry-max-time", "600", "--output", str(piece), url]


def download_file(curl: str, base: str, revision: str, root: Path, row: dict) -> None:
    target = safe_target(root, row["Path"])
    size, digest = int(row["Size"]), row["Sha256"]
    if target.is_file() and target.stat().st_size == size and sha256(target) == digest:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = safe_target(root, row["Path"] + ".modelscope.incomplete")
    if partial.is_symlink():
        raise ValueError("Partial download cannot be a symbolic link")
    if partial.exists() and partial.stat().st_size > size:
        raise RuntimeError(f"Oversized partial, preserved for inspection: {partial.name}")
    if size == 0 and not partial.exists():
        partial.touch(exist_ok=False)
    while (partial.stat().st_size if partial.exists() else 0) < size:
        start = partial.stat().st_size if partial.exists() else 0
        end = min(size, start + CHUNK_BYTES) - 1
        piece = safe_target(root, row["Path"] + ".modelscope.piece")
        headers = safe_target(root, row["Path"] + ".modelscope.headers")
        if piece.is_symlink() or headers.is_symlink():
            raise ValueError("Download piece/header cannot be a symbolic link")
        url = base + "/repo?" + urlencode({"Revision": revision, "FilePath": row["Path"]})
        subprocess.run(curl_command(curl, url, piece, headers, start, end), check=True)
        ranges = re.findall(r"(?im)^content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)\s*$",
                            headers.read_text(encoding="iso-8859-1"))
        if (not ranges or tuple(map(int, ranges[-1])) != (start, end, size)
                or piece.stat().st_size != end - start + 1):
            raise RuntimeError("Range response did not match the pinned file interval")
        with partial.open("ab") as destination, piece.open("rb") as source:
            shutil.copyfileobj(source, destination, length=1024 * 1024)
            destination.flush()
            os.fsync(destination.fileno())
        piece.unlink()
        headers.unlink()
    if partial.stat().st_size != size or sha256(partial) != digest:
        raise RuntimeError(f"Size/SHA256 verification failed; partial preserved: {row['Path']}")
    partial.replace(target)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True, help="Immutable ModelScope commit, NOT a HF commit")
    parser.add_argument("--local-dir", type=Path, required=True)
    parser.add_argument("--max-workers", type=int, default=2, choices=(1, 2))
    args = parser.parse_args(argv)
    if not re.fullmatch(r"Qwen/[A-Za-z0-9_.-]+", args.model_id):
        parser.error("Use an explicit official Qwen/<model> repository")
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("revision must be an immutable 40-character ModelScope commit")
    root = args.local_dir.resolve()
    if root in (Path(root.anchor), Path.home().resolve()):
        parser.error("Use a dedicated model subdirectory")
    receipt = root / RECEIPT_NAME
    previous = json.loads(receipt.read_text(encoding="utf-8")) if receipt.exists() else None
    if root.exists() and any(root.iterdir()) and previous is None:
        parser.error("Refusing an existing unmanaged directory")
    if previous and any(previous.get(key) != value for key, value in {
        "source": "modelscope", "model_id": args.model_id, "revision": args.revision,
    }.items()):
        parser.error("Directory belongs to a different source, model or revision")
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        parser.error("curl is required for direct resumable transfers")
    base = f"https://www.modelscope.cn/api/v1/models/{args.model_id}"
    with httpx.Client(trust_env=False, follow_redirects=True, timeout=20.) as client:
        response = client.get(base + "/repo/files", params={"Revision": args.revision, "Recursive": "true"})
        response.raise_for_status()
        payload = response.json()
    if payload.get("Code") != 200 or not payload.get("Success", True):
        raise RuntimeError("ModelScope did not return a successful file manifest")
    rows = [row for row in payload["Data"]["Files"]
            if row.get("Type") == "blob" and (row["Path"].endswith((".json", ".safetensors", ".txt", ".model", ".jinja"))
                                             or row["Path"] in ("README.md", "LICENSE"))]
    for row in rows:
        safe_target(root, row["Path"])
        if (isinstance(row.get("Size"), bool) or not isinstance(row.get("Size"), int)
                or row["Size"] < 0 or not re.fullmatch(r"[0-9a-f]{64}", row.get("Sha256", ""))):
            raise ValueError("Invalid file size/hash in ModelScope manifest")
    files = {row["Path"]: {"size": row["Size"], "sha256": row["Sha256"]} for row in rows}
    if len(files) != len(rows) or not any(name.endswith(".safetensors") for name in files):
        raise ValueError("Missing weights or duplicate files in manifest")
    if previous and previous.get("files") != files:
        raise RuntimeError("Pinned ModelScope manifest changed; refusing to mix files")
    ancestor = root
    while not ancestor.exists():
        ancestor = ancestor.parent
    remaining = sum(row["Size"] for row in rows
                    if not (safe_target(root, row["Path"]).is_file()
                            and safe_target(root, row["Path"]).stat().st_size == row["Size"]))
    if shutil.disk_usage(ancestor).free < remaining + 10 * 1024**3:
        raise RuntimeError("Insufficient free disk space including 10GiB headroom")
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".guipilot-download.lock"), timeout=0):
        # Recheck under the process lock; another invocation may have created a
        # receipt after our earlier read-only preflight.
        locked_previous = json.loads(receipt.read_text(encoding="utf-8")) if receipt.exists() else None
        if locked_previous and any(locked_previous.get(key) != value for key, value in {
            "source": "modelscope", "model_id": args.model_id, "revision": args.revision, "files": files,
        }.items()):
            raise RuntimeError("Destination identity changed before lock acquisition")
        state = {"version": 2, "source": "modelscope", "model_id": args.model_id,
                 "revision": args.revision, "direct_no_proxy": True,
                 "resume_granularity": "verified-manifest-partial-files",
                 "chunk_bytes": CHUNK_BYTES,
                 "files": files, "weight_files": {n: r["size"] for n, r in files.items() if n.endswith(".safetensors")},
                 "weight_bytes": sum(r["size"] for n, r in files.items() if n.endswith(".safetensors")),
                 "status": "downloading", "completed_files": [], "completed_weight_bytes": 0}
        state_lock = threading.Lock()

        def save_state():
            state["updated_at"] = datetime.now(timezone.utc).isoformat()
            temporary = receipt.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            temporary.replace(receipt)

        save_state()
        print(json.dumps({"status": "downloading", "source": "modelscope", "direct_no_proxy": True,
                          "destination": str(root), "files": len(rows), "weight_bytes": state["weight_bytes"]}), flush=True)

        def transfer(row):
            download_file(curl, base, args.revision, root, row)
            with state_lock:
                state["completed_files"].append(row["Path"])
                if row["Path"].endswith(".safetensors"):
                    state["completed_weight_bytes"] += row["Size"]
                save_state()
                print(json.dumps({"verified_file": row["Path"], "completed_files": len(state["completed_files"]),
                                  "completed_weight_bytes": state["completed_weight_bytes"]}), flush=True)

        try:
            with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
                futures = [pool.submit(transfer, row) for row in rows]
                for future in as_completed(futures):
                    try:
                        future.result()
                    except BaseException:
                        for queued in futures:
                            queued.cancel()
                        raise
        except BaseException as exc:
            state["status"] = "failed"
            state["error_type"] = type(exc).__name__
            save_state()
            raise
        state["status"] = "complete"
        state["verification"] = "all-file-size-and-sha256"
        save_state()
        print(json.dumps({"status": "complete", "destination": str(root)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
