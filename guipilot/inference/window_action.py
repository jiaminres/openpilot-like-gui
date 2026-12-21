"""Offline, free generation and agreement for two-token window plans.

There is no action executor here. In particular a generated prefix, even if
it contains complete groups, cannot count as a successful truncated window.
"""
from __future__ import annotations

from dataclasses import asdict
import time

import torch

from guipilot.actions.decoder import GuiActionLogitsRequest
from guipilot.action_representation import NATIVE_TEXT_V1
from guipilot.inference.native_action import _text_views
from guipilot.window_actions import WINDOW_END_ID, WindowReplyDecoder, decode_window_actions
from guipilot.window_policy import validate_prediction_window


def _control_timeline(groups):
    """Compare the actual scheduled changes, not alternate spellings of a hold.

    Both plans start with the same pressed keys, mouse buttons and cursor.
    Equivalent consecutive holds need not use identical token splits, but
    the total explicit duration matters and is compared separately.
    """
    return tuple(f"{event.offset_ms}ms {event.kind} {event.value}"
                 for group in groups for event in group.events)


def generate_window_unconstrained(provider, tokenizer, *, window_ms, initial_state, assistant_prefix_ids=(),
                                  max_new_tokens=2048, cancelled=None, deadline=None):
    """No forced tokens, logit whitelist, annotations or current targets."""
    validate_prediction_window(window_ms)
    prefix = list(assistant_prefix_ids)
    if WINDOW_END_ID in prefix or len(prefix) % 2:
        raise ValueError("Known assistant actions must be complete pairs without an end marker")
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 16384:
        raise ValueError("window max_new_tokens must be in [1,16384]")
    start = time.monotonic()
    raw = []
    reason, failure = "max_new_tokens", None
    try:
        for _ in range(max_new_tokens):
            if cancelled is not None and cancelled():
                reason = "cancelled"
                break
            if deadline is not None and time.monotonic() >= deadline:
                reason = "wall_time_limit"
                break
            logits = provider(GuiActionLogitsRequest("window_full_vocabulary", tuple(raw), ()))
            if (not isinstance(logits, torch.Tensor) or logits.ndim != 1 or not logits.numel()
                    or not torch.isfinite(logits).all().item()):
                raise ValueError("Expected finite full-vocabulary window logits")
            raw.append(int(logits.argmax().item()))
            if raw[-1] == WINDOW_END_ID:
                reason = "eos"
                break
    except Exception as exc:
        failure = {"type": type(exc).__name__, "message": str(exc)}
        reason = "generation_error"
    elapsed = time.monotonic() - start
    pieces, text, text_error = _text_views(tokenizer, raw)
    valid_text = text_error is None and "\ufffd" not in text and bool(text)
    parse_error, groups = None, ()
    decoder = WindowReplyDecoder(tokenizer, initial_state=initial_state)
    try:
        if not valid_text:
            raise ValueError("Invalid native text in generated window")
        # The configured merge threshold is neither a stop time nor a hint
        # about how long this recorded hold lasts. The model must say it.
        for token in raw:
            decoder.feed(token)
        groups = decoder.finish()
    except ValueError as exc:
        parse_error = {"type": type(exc).__name__, "message": str(exc)}
    return dict(
        raw_token_ids=raw, raw_token_strings=pieces, decoded_text=text, text_decode_error=text_error,
        assembled_token_ids=prefix + raw,
        assembled_text=(tokenizer.decode(prefix, skip_special_tokens=False) + text if prefix else text),
        program_prefix_token_ids=prefix, forced_insertions=[],
        forced_token_count=0, vocabulary_whitelist_used=False, text_integrity_ok=valid_text,
        unicode_replacement_character_count=text.count("\ufffd"), strict_parse_error=parse_error,
        strict_parse_ok=parse_error is None, parsed_action_steps=[asdict(group) for group in groups],
        intention_text=decoder.intention_text,
        action_token_ids=raw[len(decoder.intention_ids):-1] if parse_error is None else [],
        action_token_ids_namespace="qwen_pair_edges_native_bpe",
        predicted_controls=list(_control_timeline(groups)), prediction_window_ms=window_ms,
        predicted_duration_ms=sum(group.duration_ms for group in groups) if groups else None,
        natural_message_end=reason == "eos", stop_reason=reason, truncated=reason != "eos",
        generation_error=failure, generation_seconds=elapsed, generated_token_count=len(raw),
        action_representation=NATIVE_TEXT_V1, decoding="greedy_full_vocabulary_window_bpe", skip_special_tokens=False,
    )


def compare_window_prediction(sample, generated):
    """Only access the recorded target after generation is complete."""
    turn = sample.turn
    target = tuple(sample.target_ids)
    actions = (*turn.action_token_ids, WINDOW_END_ID)
    intent = getattr(turn, "assistant_intent_text", None)
    if target[-len(actions):] != actions or (len(target) > len(actions)) != bool(intent):
        raise ValueError("window target must contain its optional intention, recorded plan and message end")
    recorded = decode_window_actions(actions, initial_state=turn.current_input_state)
    target_controls = _control_timeline(recorded)
    duration_ms = sum(group.duration_ms for group in recorded)
    valid = generated["strict_parse_ok"] and generated["natural_message_end"]
    return dict(window_id=turn.window_id, assistant_prefix_ids=list(turn.assistant_prefix_ids),
                target_token_ids=list(target), target_controls=list(target_controls), target_intention_text=intent,
                intention_exact_match=valid and generated.get("intention_text") == intent,
                recorded_duration_ms=turn.dt_ms, target_duration_ms=duration_ms,
                token_exact_match=valid and target == tuple(generated["raw_token_ids"]),
                control_exact_match=(valid and duration_ms == generated["predicted_duration_ms"]
                                     and target_controls == tuple(generated["predicted_controls"])))
