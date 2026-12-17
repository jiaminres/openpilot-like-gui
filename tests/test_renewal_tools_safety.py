from pathlib import Path
import json
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_gpu_smoke_requires_explicit_opt_in_before_model_or_gpu_import(tmp_path):
    result = subprocess.run([sys.executable, str(ROOT/"tools/smoke_renewal_gpu.py"),
        "--model-path", str(tmp_path), "--session-dir", str(tmp_path)],
        capture_output=True, text=True, encoding="utf-8", timeout=15)
    assert result.returncode == 2
    assert "GPU execution is disabled" in result.stderr
    assert "Traceback" not in result.stderr
    assert not (tmp_path/"report.json").exists()


def test_downloader_refuses_an_unmanaged_existing_model_directory(tmp_path):
    # Validation precedes any Hub connection, even though the model ID is valid.
    marker = tmp_path/"user-model.txt"
    marker.write_text("preserve me", encoding="utf-8")
    result = subprocess.run([sys.executable, str(ROOT/"tools/download_qwen_model.py"),
        "--model-id", "Qwen/Qwen3.8-27B", "--local-dir", str(tmp_path)],
        capture_output=True, text=True, encoding="utf-8", timeout=15)
    assert result.returncode == 2
    assert "Refusing to overwrite" in result.stderr
    assert marker.read_text(encoding="utf-8") == "preserve me"


def test_gpu_smoke_rejects_incomplete_download_before_cuda_checks(tmp_path):
    receipt = tmp_path/"guipilot_download_receipt.json"
    receipt.write_text(json.dumps({"status": "failed"}), encoding="utf-8")
    result = subprocess.run([sys.executable, str(ROOT/"tools/smoke_renewal_gpu.py"),
        "--allow-gpu", "--model-path", str(tmp_path), "--session-dir", str(tmp_path)],
        capture_output=True, text=True, encoding="utf-8", timeout=15)
    assert result.returncode == 2
    assert "Model download is not complete" in result.stderr
    assert "Traceback" not in result.stderr
