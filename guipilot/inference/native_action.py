"""Unconstrained native-BPE generation with a strict, non-executing text boundary.

Model token IDs and semantic action IDs are deliberately separate.  The latter
are produced only after parsing complete text and never used to mask logits.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Any, Callable

import torch

from guipilot.action_representation import NATIVE_HISTORY_PAD_ID, NATIVE_TEXT_V1
from guipilot.actions import GuiActionDecodeConfig, GuiActionLogitsRequest, GuiActionTokenController
from guipilot.models.gui_tokens import GUI_ACTION_STEP_BEGIN, GuiTokenSchema
from guipilot.native_gui_codec import encode_assistant_target, encode_semantic_gui_ids, parse_native_action_text


def _decode(tokenizer, ids) -> str:
    return tokenizer.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)


def _text_views(tokenizer, ids):
    """Unknown padded/native rows must remain visible, never silently disappear."""
    pieces, text, failure = [], "", None
    try:
        pieces = list(tokenizer.convert_ids_to_tokens(list(ids)))
        if len(pieces) != len(ids) or any(not isinstance(piece, str) for piece in pieces):
            raise ValueError("native output contains unmapped tokenizer IDs")
        text = _decode(tokenizer, ids)
        if not isinstance(text, str):
            raise ValueError("native tokenizer did not decode to text")
    except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        failure = {"type": type(exc).__name__, "message": str(exc)}
    return pieces, text, failure


def native_program_prefix(tokenizer, output_mode: str, *, schema=None) -> tuple[int, ...]:
    resolved = schema or GuiTokenSchema()
    if output_mode == "free":
        return ()
    if output_mode == "action":
        return encode_semantic_gui_ids(tokenizer, (GUI_ACTION_STEP_BEGIN,), schema=resolved).token_ids
    if output_mode == "empty-intention":
        return encode_assistant_target(tokenizer, action_token_ids=(GUI_ACTION_STEP_BEGIN,),
            intention_text="", include_message_end=False, schema=resolved).token_ids
    if output_mode == "intention":
        ids = tuple(int(value) for value in tokenizer.encode("<intention>", add_special_tokens=False))
        if not ids or any(value < 0 or value >= resolved.base_token_id for value in ids):
            raise ValueError("native intention prefix must use only the unchanged tokenizer vocabulary")
        return ids
    raise ValueError("Unknown native output mode")


def analyze_native_generated_tokens(token_ids, tokenizer, *, schema=None) -> dict[str, Any]:
    schema = schema or GuiTokenSchema()
    original = tuple(int(value) for value in token_ids)
    pieces, text, error = _text_views(tokenizer, original)
    decode_error = error
    parsed = None
    try:
        if error is not None:
            raise ValueError(error["message"])
        if any(value < 0 or value >= schema.base_token_id for value in original):
            raise ValueError("native output contains IDs outside the unchanged Qwen vocabulary")
        special_ids = set(getattr(tokenizer, "all_special_ids", ()))
        special_ids.update((schema.im_start_id, schema.im_end_id, schema.vision_start_id,
                            schema.vision_end_id, schema.image_pad_id, NATIVE_HISTORY_PAD_ID))
        if any(token in special_ids and not (index == len(original)-1 and token == schema.im_end_id)
               for index, token in enumerate(original)):
            raise ValueError("native output contains an unexpected special control ID")
        if "\ufffd" in text:
            raise ValueError("native output contains Unicode replacement characters")
        parsed = parse_native_action_text(text, schema=schema)
        if not parsed.steps or any(step.dt_ms is None for step in parsed.steps):
            raise ValueError("every native action step requires an explicit DT value")
    except (ValueError, TypeError) as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
    return dict(action_representation=NATIVE_TEXT_V1, raw_token_ids=list(original),
        raw_token_strings=pieces, decoded_text=text,
        skip_special_tokens=False, intention_text=None if parsed is None else parsed.intention_text,
        semantic_action_token_ids=[] if parsed is None else list(parsed.semantic_action_token_ids),
        action_token_ids=[] if parsed is None else list(parsed.semantic_action_token_ids),
        action_token_ids_namespace="semantic_only_not_model_vocabulary",
        strict_parse_ok=error is None, strict_parse_error=error, format_errors=[],
        parsed_action_steps=[] if parsed is None else [asdict(step) for step in parsed.steps],
        had_message_end=False if parsed is None else parsed.had_message_end,
        text_integrity_ok="\ufffd" not in text and bool(text or not original), unicode_replacement_character_count=text.count("\ufffd"),
        text_decode_error=decode_error,
        text_integrity_warning=(decode_error["message"] if decode_error else
            None if "\ufffd" not in text else "Decoded text contains U+FFFD; originals retained"),
        language_quality_not_automatically_judged=True)


def generate_native_unconstrained(provider, tokenizer, *, max_new_tokens=2048, schema=None,
        output_mode="free", cancelled: Callable[[], bool] | None = None,
        deadline: float | None = None, on_token=None) -> dict[str, Any]:
    """Keep raw BPE output, including invalid text; only IM_END ends a message."""
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 16384:
        raise ValueError("native max_new_tokens must be in [1,16384]")
    schema = schema or GuiTokenSchema()
    prefix = native_program_prefix(tokenizer, output_mode, schema=schema)
    emitted, generated = list(prefix), []
    forced = [] if not prefix else [dict(position=0, token_ids=list(prefix), reason="selected_output_mode")]
    waiting = output_mode == "intention"
    reason, error = "max_new_tokens", None
    started = time.monotonic()
    try:
        for _ in range(max_new_tokens):
            if cancelled is not None and cancelled():
                reason = "cancelled"
                break
            if deadline is not None and time.monotonic() >= deadline:
                reason = "wall_time_limit"
                break
            logits = provider(GuiActionLogitsRequest("native_full_vocabulary", tuple(emitted), ()))
            if not isinstance(logits, torch.Tensor) or logits.ndim != 1 or not logits.numel():
                raise ValueError("Expected nonempty full native vocabulary logits")
            if not bool(torch.isfinite(logits).all().item()):
                raise ValueError("Full-vocabulary logits contain non-finite values")
            token = int(logits.argmax().item())
            emitted.append(token)
            generated.append(token)
            if on_token is not None:
                on_token(token)
            if token >= schema.base_token_id:
                raise ValueError("native model returned an extended GUI vocabulary row")
            if token == schema.im_end_id:
                reason = "eos"
                break
            if waiting:
                text = _decode(tokenizer, emitted)
                close = text.find("</intention>")
                if close >= 0:
                    tail = text[close + len("</intention>"):]
                    # Only the exact program-supplied separator/start is
                    # inserted. Existing generated suffixes are never repaired.
                    if not tail:
                        supplied = tuple(int(value) for value in tokenizer.encode("\n", add_special_tokens=False))
                        supplied += native_program_prefix(tokenizer, "action", schema=schema)
                        forced.append(dict(position=len(emitted), token_ids=list(supplied),
                                           reason="fixed_action_start_after_intention"))
                        emitted.extend(supplied)
                    waiting = False
    except Exception as exc:
        reason, error = "generation_error", {"type": type(exc).__name__, "message": str(exc)}
    result = analyze_native_generated_tokens(emitted, tokenizer, schema=schema)
    pieces, raw_text, decode_error = _text_views(tokenizer, generated)
    result.update(assembled_token_ids=list(emitted), assembled_text=result["decoded_text"],
        raw_token_ids=list(generated), raw_token_strings=pieces, decoded_text=raw_text,
        raw_decode_error=decode_error, program_prefix_token_ids=list(prefix),
        forced_insertions=forced, forced_token_count=sum(len(row["token_ids"]) for row in forced),
        stop_reason=reason, natural_message_end=reason == "eos", truncated=reason != "eos",
        generation_error=error, generated_token_count=len(generated), generation_seconds=time.monotonic()-started,
        decoding="greedy_full_vocabulary_native_bpe", vocabulary_whitelist_used=False,
        selected_output_mode=output_mode)
    return result


@dataclass(frozen=True, slots=True)
class NativeActionDecodeResult:
    token_ids: tuple[int, ...]  # actual native BPE, for historical assistant text
    raw_generated_token_ids: tuple[int, ...]
    semantic_action_token_ids: tuple[int, ...]
    controls: tuple[Any, ...]
    intention_text: str | None
    decoded_text: str
    forced_insertions: tuple[dict, ...]
    action_representation: str = NATIVE_TEXT_V1


class NativeActionGenerationError(ValueError):
    def __init__(self, message: str, inspection: dict):
        self.inspection = inspection
        super().__init__(message)


def generate_native_action_from_prompt(model, prompt, *, tokenizer, history_clips=None,
        model_kwargs=None, mm_token_type_ids=None, decode_config=None, controller=None,
        device="cpu", use_incremental_cache=True, intention_mode="optional", max_intention_tokens=64,
        max_new_tokens=2048, schema=None, on_token=None) -> NativeActionDecodeResult:
    from guipilot.inference.qwen_action import QwenActionLogitsProvider
    if prompt.action_representation != NATIVE_TEXT_V1:
        raise ValueError("native action generation requires a native-text prompt")
    if type(max_intention_tokens) is not int or max_intention_tokens < 0:
        raise ValueError("max_intention_tokens must be a nonnegative integer")
    config = decode_config or GuiActionDecodeConfig(max_steps=64, stop_at_message_end=True)
    config.validate()
    modes = {"optional": "free", "disabled": "action", "required": "intention"}
    if intention_mode not in modes:
        raise ValueError("Unknown intention mode")
    provider = QwenActionLogitsProvider.from_prompt(model, prompt, history_clips=history_clips,
        model_kwargs=model_kwargs, mm_token_type_ids=mm_token_type_ids, device=device,
        use_incremental_cache=use_incremental_cache)
    result = generate_native_unconstrained(provider, tokenizer, output_mode=modes[intention_mode],
        max_new_tokens=max_new_tokens, schema=schema, **({"on_token":on_token} if on_token is not None else {}))
    if result["generation_error"] and result["generation_error"]["type"] == "ActionPlanCancelled":
        from guipilot.executor.plan import ActionPlanCancelled
        raise ActionPlanCancelled(result["generation_error"]["message"])
    if not result["natural_message_end"] or not result["strict_parse_ok"] or result["generation_error"]:
        raise NativeActionGenerationError("Native output is incomplete or invalid; no actions executed", result)
    parsed = parse_native_action_text(result["assembled_text"], schema=schema)
    if len(parsed.steps) > config.max_steps:
        raise NativeActionGenerationError("Native output exceeds maximum action segments; no trajectory truncated", result)
    if any(len(step.key_down_ids) > config.max_keys_per_step or
           len(step.mouse_buttons_down) > config.max_mouse_buttons_per_step for step in parsed.steps):
        raise NativeActionGenerationError("Native output exceeds configured held-key/button limits", result)
    if parsed.intention_text is not None and len(tokenizer.encode(parsed.intention_text, add_special_tokens=False)) > max_intention_tokens:
        raise NativeActionGenerationError("Native intention exceeds its token limit", result)
    plan = (controller or GuiActionTokenController()).plan_tokens(parsed.semantic_action_token_ids, strict=True)
    return NativeActionDecodeResult(tuple(result["assembled_token_ids"]), tuple(result["raw_token_ids"]),
        parsed.semantic_action_token_ids, plan.controls, parsed.intention_text, result["assembled_text"],
        tuple(result["forced_insertions"]))
