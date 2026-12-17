import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import httpx
import pytest


def load_tool():
    path = Path(__file__).resolve().parents[1] / "tools/download_qwen_modelscope.py"
    spec = importlib.util.spec_from_file_location("modelscope_download_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row(name, content):
    return {"Path": name, "Size": len(content), "Sha256": hashlib.sha256(content).hexdigest(), "Type": "blob"}


@pytest.mark.parametrize("name", ("../escape", "/absolute", "C:/drive", "a\\b", "a:stream", "."))
def test_repository_paths_cannot_escape_destination(tmp_path, name):
    with pytest.raises(ValueError):
        load_tool().safe_target(tmp_path, name)


def test_curl_direct_resume_and_https_options_are_literal_arguments(tmp_path):
    command = load_tool().curl_command("curl.exe", "https://www.modelscope.cn/file", tmp_path / "piece", tmp_path / "headers", 8, 15)
    assert command[1] == "--disable"
    for flag, value in (("--noproxy", "*"), ("--range", "8-15"), ("--max-filesize", "8"), ("--proto", "=https"), ("--proto-redir", "=https")):
        assert command[command.index(flag) + 1] == value


def test_file_is_published_only_after_full_size_and_hash_validation(tmp_path, monkeypatch):
    tool = load_tool()
    content = b"verified weight"
    entry = row("weight.safetensors", content)

    def run(command, *, check):
        assert check is True
        Path(command[command.index("--output") + 1]).write_bytes(content)
        Path(command[command.index("--dump-header") + 1]).write_text(f"Content-Range: bytes 0-{len(content)-1}/{len(content)}\r\n")

    monkeypatch.setattr(tool.subprocess, "run", run)
    tool.download_file("curl", "https://www.modelscope.cn/api", "a" * 40, tmp_path, entry)
    assert (tmp_path / entry["Path"]).read_bytes() == content
    assert not (tmp_path / (entry["Path"] + ".modelscope.incomplete")).exists()


def test_bad_hash_preserves_partial_and_existing_final_file(tmp_path, monkeypatch):
    tool = load_tool()
    entry = row("weight.safetensors", b"new")
    target = tmp_path / entry["Path"]
    target.write_bytes(b"old")
    def run(command, *, check):
        Path(command[command.index("--output") + 1]).write_bytes(b"bad")
        Path(command[command.index("--dump-header") + 1]).write_text("Content-Range: bytes 0-2/3\r\n")
    monkeypatch.setattr(tool.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="verification failed"):
        tool.download_file("curl", "https://www.modelscope.cn/api", "a" * 40, tmp_path, entry)
    assert target.read_bytes() == b"old"
    assert target.with_name(target.name + ".modelscope.incomplete").read_bytes() == b"bad"


def test_complete_verified_partial_can_publish_without_redownloading(tmp_path, monkeypatch):
    tool = load_tool()
    entry = row("weight.safetensors", b"new")
    (tmp_path / "weight.safetensors.modelscope.incomplete").write_bytes(b"new")
    def unexpected(*_args, **_kwargs):
        raise AssertionError("must reuse verified complete partial")
    monkeypatch.setattr(tool.subprocess, "run", unexpected)
    tool.download_file("curl", "https://www.modelscope.cn/api", "a" * 40, tmp_path, entry)
    assert (tmp_path / "weight.safetensors").read_bytes() == b"new"


def test_chunks_resume_at_exact_existing_offset(tmp_path, monkeypatch):
    tool = load_tool()
    tool.CHUNK_BYTES = 2
    content = b"abcdef"
    entry = row("weight.safetensors", content)
    (tmp_path / "weight.safetensors.modelscope.incomplete").write_bytes(b"ab")
    ranges = []
    def transfer(command, *, check):
        start, end = map(int, command[command.index("--range") + 1].split("-"))
        ranges.append((start, end))
        Path(command[command.index("--output") + 1]).write_bytes(content[start:end+1])
        Path(command[command.index("--dump-header") + 1]).write_text(f"Content-Range: bytes {start}-{end}/{len(content)}\r\n")
    monkeypatch.setattr(tool.subprocess, "run", transfer)
    tool.download_file("curl", "https://www.modelscope.cn/api", "a" * 40, tmp_path, entry)
    assert ranges == [(2, 3), (4, 5)]
    assert (tmp_path / "weight.safetensors").read_bytes() == content


def test_wrong_server_range_never_appends_to_partial(tmp_path, monkeypatch):
    tool = load_tool()
    entry = row("weight.safetensors", b"abc")
    def transfer(command, *, check):
        Path(command[command.index("--output") + 1]).write_bytes(b"abc")
        Path(command[command.index("--dump-header") + 1]).write_text("Content-Range: bytes 1-3/4\r\n")
    monkeypatch.setattr(tool.subprocess, "run", transfer)
    with pytest.raises(RuntimeError, match="Range response"):
        tool.download_file("curl", "https://www.modelscope.cn/api", "a" * 40, tmp_path, entry)
    assert not (tmp_path / "weight.safetensors").exists()
    assert not (tmp_path / "weight.safetensors.modelscope.incomplete").exists()


@pytest.mark.parametrize("corrupt", (False, True))
def test_main_manifest_direct_transport_and_receipt_completion(tmp_path, monkeypatch, corrupt):
    tool = load_tool()
    contents = {"config.json": b"{}", "model.safetensors": b"weight"}
    rows = [row(name, data) for name, data in contents.items()]
    real_client = httpx.Client

    def respond(request):
        assert request.url.params["Revision"] == "a" * 40
        return httpx.Response(200, json={"Code": 200, "Data": {"Files": rows}})

    def direct_client(**kwargs):
        assert kwargs["trust_env"] is False
        return real_client(**kwargs, transport=httpx.MockTransport(respond))

    def transfer(command, *, check):
        name = parse_qs(urlparse(command[-1]).query)["FilePath"][0]
        data = b"broken" if corrupt and name.endswith("safetensors") else contents[name]
        Path(command[command.index("--output") + 1]).write_bytes(data)
        Path(command[command.index("--dump-header") + 1]).write_text(f"Content-Range: bytes 0-{len(data)-1}/{len(data)}\r\n")

    monkeypatch.setattr(tool.httpx, "Client", direct_client)
    monkeypatch.setattr(tool.shutil, "which", lambda _name: "curl.exe")
    monkeypatch.setattr(tool.shutil, "disk_usage", lambda _path: SimpleNamespace(free=100 * 1024**3))
    monkeypatch.setattr(tool.subprocess, "run", transfer)
    destination = tmp_path / "model"
    args = ["--model-id", "Qwen/Test", "--revision", "a" * 40, "--local-dir", str(destination)]
    if corrupt:
        with pytest.raises(RuntimeError, match="verification failed"):
            tool.main(args)
    else:
        assert tool.main(args) == 0
    receipt = json.loads((destination / tool.RECEIPT_NAME).read_text(encoding="utf-8"))
    assert receipt["direct_no_proxy"] is True
    assert receipt["status"] == ("failed" if corrupt else "complete")
    if not corrupt:
        assert receipt["verification"] == "all-file-size-and-sha256"
        assert receipt["completed_weight_bytes"] == len(contents["model.safetensors"])
