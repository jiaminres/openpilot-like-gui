"""Shared CLI/desktop defaults, without model imports or GPU inspection."""
from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Mapping
import os
import sys
from pathlib import Path


DEFAULT_CONTINUOUS_CAPTURE_FPS = 120.0


def gui_work_dir() -> Path:
    """Stable user-owned location, independent of shortcut/launcher cwd."""
    return Path.home() / "GuiPilot"


def resolve_gui_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = gui_work_dir() / path
    return path.resolve(strict=False)


def default_recording_output_dir() -> Path:
    data_drive = Path("D:/")
    base = data_drive / "GuiPilot" if data_drive.is_dir() else gui_work_dir()
    return base / "recordings" / "session"


def runtime_cache_environment(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Share preflight kernel caches with GUI/CLI jobs; honor explicit paths."""
    result = dict(os.environ if environ is None else environ)
    local = Path(result.get("LOCALAPPDATA") or Path.home()/".cache")
    base = local / "GuiPilot" / "preflight"
    for key, folder in (("TRITON_CACHE_DIR", "triton-cache"),
                        ("TORCH_EXTENSIONS_DIR", "torch-extensions")):
        if not result.get(key):
            result[key] = str(base/folder)
    return result


def training_runtime_environment(
    environ: Mapping[str, str] | None = None, *, platform: str | None = None,
) -> dict[str, str]:
    """Training-process-only defaults; no mutation, Torch import or OS tuning.

    Windows' bundled CPU allocator can retain released checkpoint inputs in
    committed arenas. Its documented immediate-purge option returns unused
    pages promptly. Explicit user options, including empty values, win.
    """
    result = runtime_cache_environment(environ)
    if (sys.platform if platform is None else platform) == "win32":
        result.setdefault("MIMALLOC_PURGE_DELAY", "0")
        result.setdefault("MIMALLOC_PURGE_DECOMMITS", "1")
        # Separate from the image loader and Adam worker count: avoid spawning
        # a full OpenMP team in each gradient/optimizer worker. Preserve either
        # user override, including a single OMP setting that MKL would inherit.
        if "OMP_NUM_THREADS" not in result and "MKL_NUM_THREADS" not in result:
            threads = str(min(4, os.cpu_count() or 1))
            result.update(OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads)
        result.setdefault("TRITON_CACHE_AUTOTUNING", "1")
    return result


def default_training_output_dir() -> Path:
    data_drive = Path("D:/")
    if data_drive.is_dir():
        return data_drive / "openpilot-like-gui-train" / "production-session"
    return gui_work_dir() / "training" / "production-session"


def default_model_path() -> Path:
    return Path.home() / ".cache" / "huggingface" / "manual_models" / "Qwen3.6-35B-A3B"


def default_training_model_path() -> Path:
    """MXFP8 training requires a dense model; keep the inference default independent."""
    return default_model_path().with_name("QDA-Qwen3.8-27B-W4A8")


@dataclass(frozen=True, slots=True)
class TrainingDefaults:
    model_path: Path = field(default_factory=default_training_model_path)
    output_dir: Path = field(default_factory=default_training_output_dir)
    target_epochs: int = 1
    max_steps: int = 0
    # Each sample's complete logical history prefix, excluding its current
    # native-image/context suffix and the current prediction target.
    max_history_prefix_tokens: int = 32768
    max_target_loss_tokens: int = 1024
    micro_batch_size: int = 8
    gradient_accumulation_steps: int = 10
    learning_rate: float = 1e-5
    train_start_tokens: bool = True
    supervision_scope: str = "include_start_tokens"
    loss_weighting: str = "uniform"
    training_mode: str = "action_only"
    inherit_optimizer: bool = True
    max_resident_layers: int = 1
    pinned_frozen_parameter_gb: float = 60.0
    full_save_interval_steps: int = 0  # Explicit legacy CLI option only.
    full_save_interval_windows: int = 24
    lora_rank: int = 128
    shared_mlp_lora_rank: int = 16
    expert_lora_rank: int = 8
    dense_mlp_lora_rank: int = 128
    head_lora_rank: int = 32
    native_vision_checkpointing: bool = True
    profile_steps: int = 3
    debug_profile: bool = False
    device: str = "cuda"
    start_new_data_phase: bool = False

    @property
    def max_context_tokens(self) -> int:
        """Numeric default alias only; never use this to decode old artifacts."""
        return self.max_history_prefix_tokens


TRAINING_DEFAULTS = TrainingDefaults()


def training_form_defaults(args: object | None = None) -> dict:
    values = {name: getattr(TRAINING_DEFAULTS, name) for name in TrainingDefaults.__dataclass_fields__}
    if args is not None:
        for name in values:
            override = getattr(args, f"training_{name}", None)
            if override is not None:
                values[name] = override
        legacy = getattr(args, "training_max_context_tokens", None)
        current = getattr(args, "training_max_history_prefix_tokens", None)
        if legacy is not None:
            if current is not None and int(legacy) != int(current):
                raise ValueError("conflicting history-prefix limit and legacy context-limit defaults")
            values["max_history_prefix_tokens"] = legacy if current is None else current
    # Existing Tk variables keep their internal name; both keys describe the
    # new UI default, not a legacy manifest's total-sequence interpretation.
    values["max_context_tokens"] = values["max_history_prefix_tokens"]
    return values


def resolved_form_value(value: str | None, name: str) -> str:
    """Blank optional form fields resolve exactly like omitted CLI arguments."""
    if value is not None and str(value).strip():
        return str(value).strip()
    if name == "max_context_tokens":
        name = "max_history_prefix_tokens"
    if name not in TrainingDefaults.__dataclass_fields__:
        raise ValueError(f"No shared default exists for {name!r}")
    return str(getattr(TRAINING_DEFAULTS, name))
