"""Isolate optional Windows dependencies from the recorder and BF16 runs."""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import site
import sys
import types

from guipilot.mission.pearl import COMMIT


def windows_paths():
    local = Path(os.environ["LOCALAPPDATA"]) / "GuiPilot"
    root = Path(os.environ.get("GUIPILOT_PEARL_HOME", local / "references" / "pearl-v4-test"))
    return root, Path(os.environ.get("GUIPILOT_PEARL_DSL", root / "dsl"))


def require_pearl():
    if sys.platform == "win32":
        root, dsls = windows_paths()
        src = root / ("pearl-" + COMMIT) / "miner"
        for path in (root / "py", dsls):
            if path.is_dir():
                site.addsitedir(str(path))
        for project in ("miner-utils", "miner-base", "pearl-gateway", "pearl-gemm"):
            path = str(src / project / "src")
            if path not in sys.path:
                sys.path.append(path)
        # No POSIX file locks on Windows; never enter Quack's disk cache.
        os.environ["QUACK_CACHE_ENABLED"] = "0"
    shim = sys.platform == "win32" and "fcntl" not in sys.modules
    try:
        if shim:
            sys.modules["fcntl"] = types.ModuleType("fcntl")
        for module in ("pearl_gemm", "miner_base.protocol", "miner_base.block_submission",
                       "pearl_gateway.comm.dataclasses", "pearl_blake3", "pearl_mining"):
            importlib.import_module(module)
        import pearl_mining
        if getattr(pearl_mining, "CERT_VERSION_PLAIN_FP8", None) != 4:
            raise RuntimeError("Pearl 原生验证器不支持 V4，请检查本地依赖版本")
    except (ImportError, OSError) as exc:
        raise RuntimeError(f"Pearl V4 依赖未就绪：{exc}。请安装匹配 {COMMIT[:9]} 的算子和验证器") from exc
    finally:
        if shim:
            sys.modules.pop("fcntl", None)
