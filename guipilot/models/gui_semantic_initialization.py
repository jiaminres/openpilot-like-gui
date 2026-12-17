"""Fresh-only semantic seeds for the 77 executable keys and five buttons.

Descriptions use native tokenizer IDs and frozen native input rows only. The
rest of the GUI suffix is untouched. Saved learned rows are authoritative and
must never be passed through this initializer during resume.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import importlib
import json
import math
from typing import Any

import torch

SEMANTIC_INITIALIZATION_KIND = "semantic_mean_norm_noise_v1"
NORMAL_INITIALIZATION_KIND = "qwen_normal"
CALIBRATION_KIND = "median_l2_of_unique_old_description_rows"
_MIN_NORM = 1e-12


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def semantic_token_descriptions() -> dict[str, str]:
    """Return only the explicitly approved 82 real tags, never numeric IDs."""
    # executor.__init__ eagerly imports control safety, which imports the
    # action package in turn. Finish that public dependency first even in a
    # completely cold CPU loader, rather than relying on another caller.
    importlib.import_module("guipilot.actions")
    from guipilot.executor.keymap import GUI_KEY_WINDOWS_VK
    from guipilot.models.gui_tokens import KEY_TOKENS, MOUSE_BUTTON_TOKEN_ITEMS

    named = {0x11: "Ctrl 控制键", 0x12: "Alt 修饰键", 0x10: "Shift 上档键",
        0x0D: "Enter 回车键", 0x1B: "Esc 键", 0x09: "Tab 制表键", 0x20: "Space 空格键",
        0x08: "Backspace 退格键", 0x26: "向上方向键", 0x28: "向下方向键",
        0x25: "向左方向键", 0x27: "向右方向键", 0x2E: "Delete 删除键",
        0x2D: "Insert 插入键", 0x24: "Home 键", 0x23: "End 键",
        0x21: "PageUp 上翻页键", 0x22: "PageDown 下翻页键", 0x14: "CapsLock 大小写锁定键"}
    if len(GUI_KEY_WINDOWS_VK) != 77 or len(set(GUI_KEY_WINDOWS_VK.values())) != 77:
        raise ValueError("Semantic initialization approval covers exactly 77 distinct executable keys")
    descriptions = {}
    for name, vk in sorted(GUI_KEY_WINDOWS_VK.items()):
        index = int(name.removeprefix("gui_key_"))
        if 0x41 <= vk <= 0x5A:
            meaning = f"键盘 {chr(vk)} 键"
        elif 0x30 <= vk <= 0x39:
            meaning = f"主键盘数字 {chr(vk)} 键"
        elif 0x70 <= vk <= 0x7B:
            meaning = f"键盘 F{vk-0x70+1} 功能键"
        elif 0x60 <= vk <= 0x69:
            meaning = f"小键盘数字 {vk-0x60} 键"
        elif vk in named:
            meaning = ("键盘" if named[vk].startswith("向") else "键盘 ") + named[vk]
        else:
            raise ValueError("Executable keyboard VK has no approved semantic description")
        descriptions[KEY_TOKENS[index]] = "按住" + meaning
    mouse = {"left": "左键", "right": "右键", "middle": "中键",
             "x1": "侧键 1", "x2": "侧键 2"}
    if len(MOUSE_BUTTON_TOKEN_ITEMS) != 5 or set(name for name, _ in MOUSE_BUTTON_TOKEN_ITEMS) != set(mouse):
        raise ValueError("Semantic initialization approval covers exactly five mouse buttons")
    descriptions.update((tag, "按住鼠标" + mouse[name]) for name, tag in MOUSE_BUTTON_TOKEN_ITEMS)
    if len(descriptions) != 82:
        raise ValueError("Semantic initialization must not expand beyond the approved 82 labels")
    return descriptions


@dataclass(frozen=True, slots=True)
class SemanticInitializationPlan:
    base_vocab_size: int
    descriptions: tuple[tuple[str, str], ...]
    destination_row_indices: tuple[int, ...]
    description_token_ids: tuple[tuple[int, ...], ...]
    unique_old_token_ids: tuple[int, ...]
    description_sha256: str
    tokenization_sha256: str


def prepare_semantic_rows(tokenizer, *, base_vocab_size: int) -> SemanticInitializationPlan:
    """Tokenize once, exposing the exact small native-row gather to the loader."""
    from guipilot.models.gui_tokens import GUI_TOKEN_OFFSET_BY_TEXT

    if type(base_vocab_size) is not int or base_vocab_size <= 0:
        raise ValueError("base_vocab_size must be a positive integer")
    descriptions = tuple(semantic_token_descriptions().items())
    encoded = []
    for _, text in descriptions:
        ids = tuple(tokenizer.encode(text, add_special_tokens=False))
        if not ids or any(type(value) is not int or not 0 <= value < base_vocab_size for value in ids):
            raise ValueError("Semantic descriptions must encode only nonempty native vocabulary IDs")
        encoded.append(ids)
    tokens = tuple(encoded)
    return SemanticInitializationPlan(base_vocab_size, descriptions,
        tuple(GUI_TOKEN_OFFSET_BY_TEXT[tag] for tag, _ in descriptions), tokens,
        tuple(sorted({value for ids in tokens for value in ids})), _digest(descriptions),
        _digest(dict(base_vocab_size=base_vocab_size, descriptions=descriptions, token_ids=tokens)))


def _validate_plan(plan: SemanticInitializationPlan) -> None:
    from guipilot.models.gui_tokens import GUI_TOKEN_OFFSET_BY_TEXT

    if not isinstance(plan, SemanticInitializationPlan) or type(plan.base_vocab_size) is not int or plan.base_vocab_size <= 0:
        raise ValueError("Invalid prepared semantic initialization plan")
    expected = tuple(semantic_token_descriptions().items())
    if (plan.descriptions != expected or len(plan.description_token_ids) != len(expected)
            or plan.destination_row_indices != tuple(GUI_TOKEN_OFFSET_BY_TEXT[tag] for tag, _ in expected)):
        raise ValueError("Prepared semantic plan differs from the approved 82-token scope")
    if any(not ids or any(type(value) is not int or not 0 <= value < plan.base_vocab_size for value in ids)
           for ids in plan.description_token_ids):
        raise ValueError("Prepared semantic plan contains non-native or empty token IDs")
    unique = tuple(sorted({value for ids in plan.description_token_ids for value in ids}))
    if (plan.unique_old_token_ids != unique or plan.description_sha256 != _digest(expected)
            or plan.tokenization_sha256 != _digest(dict(base_vocab_size=plan.base_vocab_size,
                descriptions=expected, token_ids=plan.description_token_ids))):
        raise ValueError("Prepared semantic plan checksum differs")


@torch.no_grad()
def apply_prepared_semantic_rows_(destination_GUI_rows: torch.Tensor, selected_old_rows: torch.Tensor,
        plan: SemanticInitializationPlan, *, noise_ratio: float = .01, seed: int = 0) -> dict[str, Any]:
    """Use gathered rows in ``plan.unique_old_token_ids`` order; mutate only 82 rows."""
    from guipilot.models.gui_tokens import GUI_TOKEN_COUNT

    _validate_plan(plan)
    if (destination_GUI_rows.device.type != "cpu" or selected_old_rows.device.type != "cpu"
            or destination_GUI_rows.is_meta or selected_old_rows.is_meta):
        raise ValueError("Semantic initialization accepts materialized CPU tensors only")
    if (destination_GUI_rows.ndim != 2 or destination_GUI_rows.shape[0] != GUI_TOKEN_COUNT
            or destination_GUI_rows.shape[1] <= 0 or not destination_GUI_rows.is_floating_point()
            or tuple(selected_old_rows.shape) != (len(plan.unique_old_token_ids), destination_GUI_rows.shape[1])
            or not selected_old_rows.is_floating_point()):
        raise ValueError("Semantic initialization GUI/native row geometry differs")
    if (isinstance(noise_ratio, bool) or not isinstance(noise_ratio, (int, float))
            or not math.isfinite(noise_ratio) or noise_ratio < 0
            or type(seed) is not int or not 0 <= seed < 2**63):
        raise ValueError("Semantic noise ratio and local generator seed are invalid")
    old = selected_old_rows.detach().to(dtype=torch.float32)
    norms = torch.linalg.vector_norm(old, dim=1)
    if not bool(torch.isfinite(old).all()) or not bool(torch.isfinite(norms).all()) or bool((norms <= _MIN_NORM).any()):
        raise ValueError("Native description rows are non-finite or near-zero")
    ordered = norms.sort().values
    middle = len(ordered)//2
    target_norm = ordered[middle] if len(ordered)%2 else (ordered[middle-1]+ordered[middle])*.5
    if not bool(torch.isfinite(target_norm)) or float(target_norm) <= _MIN_NORM:
        raise ValueError("Semantic calibration norm is non-finite or near-zero")
    positions = {token: index for index, token in enumerate(plan.unique_old_token_ids)}
    generator = torch.Generator(device="cpu").manual_seed(seed)
    replacements = []
    for ids in plan.description_token_ids:
        indices = torch.tensor([positions[value] for value in ids], dtype=torch.long)
        mean = old.index_select(0, indices).mean(dim=0)
        mean_norm = torch.linalg.vector_norm(mean)
        if not bool(torch.isfinite(mean_norm)) or float(mean_norm) <= max(_MIN_NORM, float(target_norm)*1e-6):
            raise ValueError("Semantic description mean is non-finite or near-zero")
        calibrated = mean*(target_norm/mean_norm)
        if noise_ratio:
            noise = torch.randn(mean.shape, generator=generator, device="cpu", dtype=torch.float32)
            noise_norm = torch.linalg.vector_norm(noise)
            if not bool(torch.isfinite(noise_norm)) or float(noise_norm) <= _MIN_NORM:
                raise ValueError("Semantic local noise is non-finite or near-zero")
            calibrated = calibrated+noise*(target_norm*noise_ratio/noise_norm)
        replacements.append(calibrated)
    replacement = torch.stack(replacements).to(dtype=destination_GUI_rows.dtype)
    if (not bool(torch.isfinite(replacement).all())
            or bool((torch.linalg.vector_norm(replacement.float(), dim=1) <= _MIN_NORM).any())):
        raise ValueError("Semantic replacement is non-finite or near-zero after destination conversion")
    # Validate every row before the sole mutation, so a rejected mean/noise
    # cannot leave a partially initialized vocabulary.
    destination_GUI_rows.index_copy_(0, torch.tensor(plan.destination_row_indices, dtype=torch.long), replacement)
    return dict(kind=SEMANTIC_INITIALIZATION_KIND, description_sha256=plan.description_sha256,
        tokenization_sha256=plan.tokenization_sha256, noise_ratio=float(noise_ratio), seed=seed,
        calibration_kind=CALIBRATION_KIND, calibration_l2_norm=float(target_norm),
        base_vocab_size=plan.base_vocab_size, covered_rows=len(plan.descriptions),
        fallback_rows=GUI_TOKEN_COUNT-len(plan.descriptions), compute_dtype="float32")


def apply_semantic_rows_(destination_GUI_rows: torch.Tensor,
        old_input_weight: torch.Tensor | Callable[[tuple[int, ...]], torch.Tensor], tokenizer,
        *, base_vocab_size: int, noise_ratio: float = .01, seed: int = 0) -> dict[str, Any]:
    """Convenience entry: read just the unique native rows, not a full W copy."""
    plan = prepare_semantic_rows(tokenizer, base_vocab_size=base_vocab_size)
    if callable(old_input_weight):
        selected = old_input_weight(plan.unique_old_token_ids)
    else:
        if (old_input_weight.device.type != "cpu" or old_input_weight.is_meta or old_input_weight.ndim != 2
                or old_input_weight.shape[0] < base_vocab_size):
            raise ValueError("Native input weight must be a materialized CPU vocabulary table")
        selected = old_input_weight.detach().index_select(0, torch.tensor(plan.unique_old_token_ids, dtype=torch.long))
    return apply_prepared_semantic_rows_(destination_GUI_rows, selected, plan, noise_ratio=noise_ratio, seed=seed)
