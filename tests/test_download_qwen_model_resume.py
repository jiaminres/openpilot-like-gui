import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


def load_downloader_module():
    path = ROOT / "tools" / "download_qwen_model.py"
    spec = importlib.util.spec_from_file_location("guipilot_test_downloader", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RemoteProtocolError(Exception):
    pass


def fake_hub_module(snapshot_download):
    module = ModuleType("huggingface_hub")

    class HfApi:
        @staticmethod
        def model_info(_model_id, *, revision, files_metadata):
            assert revision == "abc123"
            assert files_metadata is True
            return SimpleNamespace(
                sha="abc123",
                siblings=[
                    SimpleNamespace(
                        rfilename="model-00001-of-00001.safetensors",
                        size=12,
                    )
                ],
            )

    module.HfApi = HfApi
    module.snapshot_download = snapshot_download
    return module


def test_downloader_retries_and_preserves_hub_incomplete_file(tmp_path, monkeypatch):
    downloader = load_downloader_module()
    destination = tmp_path / "model"
    attempts = []

    def snapshot_download(**kwargs):
        attempts.append(dict(kwargs))
        incomplete = (
            destination
            / ".cache"
            / "huggingface"
            / "download"
            / "shard.incomplete"
        )
        incomplete.parent.mkdir(parents=True, exist_ok=True)
        if len(attempts) == 1:
            incomplete.write_bytes(b"partial")
            raise RemoteProtocolError("peer closed body early")
        assert incomplete.read_bytes() == b"partial"
        (destination / "model-00001-of-00001.safetensors").write_bytes(
            b"complete-012"
        )
        return str(destination)

    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub_module(snapshot_download))
    result = downloader.main(
        [
            "--model-id",
            "Qwen/Test",
            "--local-dir",
            str(destination),
            "--revision",
            "abc123",
            "--max-attempts",
            "3",
            "--retry-backoff-seconds",
            "0",
            "--retry-backoff-max-seconds",
            "0",
        ]
    )
    assert result == 0
    assert len(attempts) == 2
    assert all(attempt["max_workers"] == 2 for attempt in attempts)
    assert all(attempt["revision"] == "abc123" for attempt in attempts)
    receipt = json.loads(
        (destination / downloader.RECEIPT_NAME).read_text(encoding="utf-8")
    )
    assert receipt["version"] == 2
    assert receipt["status"] == "complete"
    assert receipt["download_attempts"] == 2
    assert receipt["ordinary_http"] is True
    assert receipt["resume_granularity"] == "completed-files-only"
    assert receipt["partial_file_reuse_guaranteed"] is False
    assert "resumable" not in receipt
    assert receipt["completed_weight_files"] == 1
    # The helper preserves leftovers; this does NOT assert that the real Hub
    # transport reuses them. The Hub owns its own temporary-file lifecycle.
    assert receipt["incomplete_bytes"] == len(b"partial")


def test_downloader_records_terminal_failure_after_bounded_attempts(
    tmp_path, monkeypatch
):
    downloader = load_downloader_module()
    destination = tmp_path / "failed-model"
    attempts = 0

    def snapshot_download(**_kwargs):
        nonlocal attempts
        attempts += 1
        incomplete = (
            destination
            / ".cache"
            / "huggingface"
            / "download"
            / "resume.incomplete"
        )
        incomplete.parent.mkdir(parents=True, exist_ok=True)
        incomplete.write_bytes(b"keep-this")
        raise RemoteProtocolError(f"disconnect-{attempts}")

    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub_module(snapshot_download))
    with pytest.raises(RemoteProtocolError, match="disconnect-2"):
        downloader.main(
            [
                "--model-id",
                "Qwen/Test",
                "--local-dir",
                str(destination),
                "--revision",
                "abc123",
                "--max-attempts",
                "2",
                "--retry-backoff-seconds",
                "0",
                "--retry-backoff-max-seconds",
                "0",
            ]
        )
    receipt = json.loads(
        (destination / downloader.RECEIPT_NAME).read_text(encoding="utf-8")
    )
    assert attempts == 2
    assert receipt["status"] == "failed"
    assert receipt["retryable"] is False
    assert receipt["download_attempts"] == 2
    assert receipt["last_error"]["type"].endswith("RemoteProtocolError")
    assert receipt["last_error"]["message"] == "disconnect-2"
    assert receipt["incomplete_bytes"] == len(b"keep-this")
    assert (
        destination
        / ".cache"
        / "huggingface"
        / "download"
        / "resume.incomplete"
    ).is_file()


def test_downloader_does_not_retry_permanent_revision_error(tmp_path, monkeypatch):
    downloader = load_downloader_module()

    class RevisionNotFoundError(Exception):
        pass

    module = ModuleType("huggingface_hub")

    class HfApi:
        calls = 0

        @classmethod
        def model_info(cls, *_args, **_kwargs):
            cls.calls += 1
            raise RevisionNotFoundError("missing revision")

    module.HfApi = HfApi
    module.snapshot_download = lambda **_kwargs: None
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    destination = tmp_path / "bad-revision"
    with pytest.raises(RevisionNotFoundError):
        downloader.main(
            [
                "--model-id",
                "Qwen/Test",
                "--local-dir",
                str(destination),
                "--revision",
                "abc123",
                "--max-attempts",
                "5",
                "--retry-backoff-seconds",
                "0",
                "--retry-backoff-max-seconds",
                "0",
            ]
        )
    assert HfApi.calls == 1
    receipt = json.loads(
        (destination / downloader.RECEIPT_NAME).read_text(encoding="utf-8")
    )
    assert receipt["status"] == "failed"
    assert receipt["last_error"]["stage"] == "resolve"


def test_downloader_reuses_receipt_revision_when_cli_omits_revision(
    tmp_path, monkeypatch
):
    downloader = load_downloader_module()
    destination = tmp_path / "resume-main-once"
    destination.mkdir()
    (destination / downloader.RECEIPT_NAME).write_text(
        json.dumps(
            {
                "version": 1,
                "model_id": "Qwen/Test",
                "revision": "abc123",
                "status": "downloading",
            }
        ),
        encoding="utf-8",
    )
    seen_revisions = []
    module = ModuleType("huggingface_hub")

    class HfApi:
        @staticmethod
        def model_info(_model_id, *, revision, files_metadata):
            seen_revisions.append(revision)
            assert files_metadata is True
            return SimpleNamespace(sha="abc123", siblings=[])

    module.HfApi = HfApi
    module.snapshot_download = lambda **_kwargs: str(destination)
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    assert downloader.main(
        [
            "--model-id",
            "Qwen/Test",
            "--local-dir",
            str(destination),
            "--metadata-only",
            "--retry-backoff-seconds",
            "0",
            "--retry-backoff-max-seconds",
            "0",
        ]
    ) == 0
    assert seen_revisions == ["abc123"]


def test_partial_files_do_not_reduce_required_free_disk_space(tmp_path, monkeypatch):
    downloader = load_downloader_module()
    destination = tmp_path / "partial-model"
    incomplete = destination / ".cache" / "huggingface" / "download" / "old.incomplete"
    incomplete.parent.mkdir(parents=True)
    incomplete.write_bytes(b"x" * 100)
    (destination / downloader.RECEIPT_NAME).write_text(json.dumps({
        "version": 1, "model_id": "Qwen/Test", "revision": "abc123",
        "status": "failed", "resumable": True,
    }), encoding="utf-8")
    def unexpected_download(**_kwargs):
        raise AssertionError("disk preflight must stop before download")
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub_module(unexpected_download))
    monkeypatch.setattr(downloader.shutil, "disk_usage", lambda _path: SimpleNamespace(
        free=downloader.SAFETY_HEADROOM_BYTES + 5))
    with pytest.raises(RuntimeError, match="Insufficient disk space"):
        downloader.main(["--model-id", "Qwen/Test", "--local-dir", str(destination)])
    receipt = json.loads((destination / downloader.RECEIPT_NAME).read_text(encoding="utf-8"))
    assert receipt["required_free_bytes"] == downloader.SAFETY_HEADROOM_BYTES + 12
    assert receipt["partial_file_reuse_guaranteed"] is False
    assert incomplete.stat().st_size == 100
