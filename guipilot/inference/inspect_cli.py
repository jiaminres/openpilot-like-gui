"""Offline, unconstrained checkpoint output inspection. Never captures or executes.

Recorded history is teacher-forced, but the current assistant payload is freely
generated over the entire vocabulary. Invalid outputs are saved, not repaired.
Run only after training relinquishes the GPU; CPU is useful for fake-model tests,
not a promise that the production Flash/FLA backbone supports CPU inference.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
from typing import Callable

import torch

from guipilot.actions.decoder import GuiActionLogitsRequest
from guipilot.actions.parser import parse_gui_action_tokens
from guipilot.data.session_training import (
    HISTORY_PREFIX_BUDGET, SessionTrainingBuildConfig, build_session_training_batch,
    build_session_training_samples, load_qwen_tokenizer_for_gui,
)
from guipilot.inference.prompt import GuiPrompt
from guipilot.inference.qwen_action import QWEN_BASE_TEXT_TOKEN_COUNT, QwenActionLogitsProvider
from guipilot.inference.runtime_models import build_runtime_model
from guipilot.models.gui_tokens import (
    GUI_ACTION_STEP_BEGIN, GUI_ACTION_STEP_END, GUI_FRAME_MEMORY_PAD_ID,
    INTENTION_BEGIN_TOKEN_ID, INTENTION_END_TOKEN_ID, QWEN_IM_END_TOKEN_ID,
    GuiTokenSchema,
)
from guipilot.models.qwen_gui_vla import GuiVLAModelConfig
from guipilot.action_representation import GUI_TOKENS_V1, NATIVE_TEXT_V1, normalize_action_representation
from guipilot.inference.native_action import generate_native_unconstrained


def _error(error: BaseException) -> dict[str, str]:
    return {"type": type(error).__name__, "message": str(error)}


def analyze_generated_tokens(token_ids, tokenizer, *, eos_token_ids=()) -> dict:
    """Strictly inspect originals; never add/drop action tokens to make a plan."""
    original = tuple(int(value) for value in token_ids)
    payload = original[:-1] if original and original[-1] in eos_token_ids else original
    errors, intention, intention_content_error = [], None, None
    start = 0
    if payload and payload[0] == INTENTION_BEGIN_TOKEN_ID:
        try:
            end = payload.index(INTENTION_END_TOKEN_ID, 1)
        except ValueError:
            errors.append("Unterminated intention block")
        else:
            content = payload[1:end]
            special_ids = set(getattr(tokenizer, "all_special_ids", ()))
            eos = getattr(tokenizer, "eos_token_id", None)
            special_ids.update(eos if isinstance(eos, (tuple, list)) else () if eos is None else (eos,))
            invalid = [dict(position=index+1, token_id=token) for index, token in enumerate(content)
                       if not 0 <= token < QWEN_BASE_TEXT_TOKEN_COUNT or token in special_ids]
            if invalid:
                intention_content_error = dict(
                    message="Intention content must contain ordinary text tokens, not GUI/Qwen/special control tokens",
                    invalid_tokens=invalid,
                )
                errors.append(intention_content_error["message"])
            intention = tokenizer.decode(list(content), skip_special_tokens=False,
                                         clean_up_tokenization_spaces=False)
            start = end+1
            newline = tuple(tokenizer.encode("\n", add_special_tokens=False))
            if newline and payload[start:start+len(newline)] == newline:
                start += len(newline)
    action_ids = payload[start:]
    parsed, parse_error = None, None
    try:
        if not action_ids or action_ids[0] != GUI_ACTION_STEP_BEGIN:
            raise ValueError("Generated payload does not begin with an action step after its optional intention")
        parsed = parse_gui_action_tokens(action_ids, strict=True)
        if not parsed.steps:
            raise ValueError("No action step was generated")
        for index, step in enumerate(parsed.steps):
            if step.dt_ms is None:
                errors.append(f"Action step {index} is missing its required DT token")
    except ValueError as error:
        parse_error = _error(error)
    text = tokenizer.decode(list(original), skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return dict(
        raw_token_ids=list(original), raw_token_strings=tokenizer.convert_ids_to_tokens(list(original)),
        decoded_text=text, skip_special_tokens=False, intention_text=intention,
        action_token_ids=list(action_ids), strict_parse_ok=parsed is not None and parse_error is None and not errors,
        strict_parse_error=parse_error, format_errors=errors, intention_content_error=intention_content_error,
        parsed_action_steps=[] if parsed is None else [asdict(step) for step in parsed.steps],
        unicode_replacement_character_count=text.count("\ufffd"), language_quality_not_automatically_judged=True,
        text_integrity_ok="\ufffd" not in text,
        text_integrity_warning=(None if "\ufffd" not in text else
                                "Decoded text contains Unicode replacement character U+FFFD; original output is preserved"),
    )


def generate_unconstrained(
    provider, tokenizer, *, max_new_tokens=128, eos_token_ids=(), stop_on_step_end=False,
    cancelled: Callable[[], bool] | None = None, deadline: float | None = None,
    program_prefix_token_ids=(), force_action_after_intention=False, intention_separator_token_ids=(),
) -> dict:
    """Greedy full-vocabulary generation; cancellation is between model calls.

    A running model/kernel/load cannot be preempted by this cooperative limit.
    Generation failures retain the partial originals and are explicit errors.
    """
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or not 1 <= max_new_tokens <= 2048:
        raise ValueError("max_new_tokens must be in [1,2048]")
    generated, failure, reason = [], None, "max_new_tokens"
    emitted = list(program_prefix_token_ids)
    forced_insertions = ([] if not emitted else [dict(position=0, token_ids=list(emitted), reason="selected_output_mode")])
    awaiting_intention_end = bool(force_action_after_intention)
    started = time.monotonic()
    try:
        for _ in range(max_new_tokens):
            if cancelled is not None and cancelled():
                reason = "cancelled"
                break
            if deadline is not None and time.monotonic() >= deadline:
                reason = "wall_time_limit"
                break
            # allowed_token_ids is intentionally empty and is NOT used by the
            # provider to mask logits. No constrained decoder is invoked.
            logits = provider(GuiActionLogitsRequest("unconstrained", tuple(emitted), ()))
            if not isinstance(logits, torch.Tensor) or logits.ndim != 1 or not logits.numel():
                raise ValueError("Expected a nonempty full-vocabulary logits vector")
            if not bool(torch.isfinite(logits).all().item()):
                raise ValueError("Full-vocabulary logits contain non-finite values")
            token = int(logits.argmax().item())
            generated.append(token)
            emitted.append(token)
            if token in eos_token_ids:
                reason = "eos"
                break
            if stop_on_step_end and token == GUI_ACTION_STEP_END:
                reason = "step_end"
                break
            if awaiting_intention_end and token == INTENTION_END_TOKEN_ID:
                supplied = [*intention_separator_token_ids, GUI_ACTION_STEP_BEGIN]
                forced_insertions.append(dict(position=len(emitted), token_ids=supplied,
                                              reason="fixed_action_start_after_intention"))
                emitted.extend(supplied)
                awaiting_intention_end = False
    except Exception as error:
        reason, failure = "generation_error", _error(error)
    result = analyze_generated_tokens(emitted, tokenizer, eos_token_ids=eos_token_ids)
    result.update(assembled_token_ids=list(emitted), assembled_text=result["decoded_text"],
                  raw_token_ids=list(generated), raw_token_strings=tokenizer.convert_ids_to_tokens(list(generated)),
                  decoded_text=tokenizer.decode(list(generated), skip_special_tokens=False,
                                                clean_up_tokenization_spaces=False),
                  forced_insertions=forced_insertions,
                  program_prefix_token_ids=list(program_prefix_token_ids))
    result.update(stop_reason=reason, truncated=reason not in {"eos", "step_end"}, generation_error=failure,
                  generated_token_count=len(generated), generation_seconds=time.monotonic()-started,
                  decoding="greedy_full_vocabulary", forced_token_count=sum(len(x["token_ids"]) for x in forced_insertions),
                  vocabulary_whitelist_used=False)
    return result


class _TraceCachedModel:
    """Record cache use and refuse silent whole-prefix replay on every token."""

    def __init__(self, model):
        self.model, self.calls = model, []

    @property
    def supports_cpu_history_clips(self):
        return getattr(self.model, "supports_cpu_history_clips", False) is True

    def __call__(self, **kwargs):
        count = int(kwargs["input_ids"].shape[1])
        if self.calls and count != 1 and kwargs.get("past_key_values") is None:
            raise RuntimeError("Incremental cache unavailable; refusing repeated full-prefix inference")
        output = self.model(**kwargs)
        self.calls.append(dict(input_tokens=count, attention_mask_tokens=int(kwargs["attention_mask"].shape[1]),
                               native_image_supplied=kwargs.get("pixel_values") is not None,
                               history_supplied=kwargs.get("history_clips") is not None,
                               returned_cache=getattr(output, "past_key_values", None) is not None))
        return output


def inspect_session_sample(model, sample, tokenizer, *, device, max_history_prefix_tokens,
                           max_new_tokens, stop_on_step_end=False, cancelled=None, deadline=None,
                           output_mode="free"):
    batch = build_session_training_batch(
        (sample,), max_context_tokens=max_history_prefix_tokens, context_budget_kind=HISTORY_PREFIX_BUDGET,
        shared_prefix_token_count=0, shared_prefix_history_count=0,
        continuous_segment_id=sample.continuous_segment_id,
    )
    length = int(batch.context_lengths[0])
    context = tuple(int(value) for value in batch.input_ids[0, :length].tolist())
    representation = normalize_action_representation(getattr(sample, "action_representation",
        getattr(model, "action_representation", GUI_TOKENS_V1)))
    saved_representation = getattr(model, "action_representation", None)
    if saved_representation is not None and normalize_action_representation(saved_representation) != representation:
        raise ValueError("sample action representation disagrees with the saved model")
    if representation == NATIVE_TEXT_V1:
        memory_mask = getattr(batch, "history_memory_mask", None)
        if memory_mask is None or memory_mask.dtype != torch.bool or memory_mask.shape != batch.input_ids.shape:
            raise ValueError("native history must provide the explicit bool memory mask")
        positions = tuple(int(index) for index in memory_mask[0, :length].nonzero().flatten().tolist())
    else:
        positions = tuple(index for index, value in enumerate(context) if value == GUI_FRAME_MEMORY_PAD_ID)
    frame_indices = () if batch.frame_indices is None else tuple(int(value) for value in batch.frame_indices[0].tolist())
    if len(positions) != len(frame_indices):
        raise ValueError("History frame indices do not match context placeholders")
    prompt = GuiPrompt(context, positions, frame_indices, (0, 0), (0, 0), action_representation=representation)
    model_kwargs = {name: value for name in (
        "pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw",
    ) if (value := getattr(batch, name)) is not None}
    trace = _TraceCachedModel(model)
    provider = QwenActionLogitsProvider.from_prompt(
        trace, prompt, history_clips=batch.history_clips, model_kwargs=model_kwargs,
        mm_token_type_ids=None if batch.mm_token_type_ids is None else batch.mm_token_type_ids[:, :length],
        device=device, use_incremental_cache=True,
    )
    window_ms = getattr(sample.turn, "prediction_window_ms", None)
    if window_ms is not None:
        from guipilot.inference.window_action import generate_window_unconstrained, compare_window_prediction
        if representation != NATIVE_TEXT_V1 or output_mode != "free" or stop_on_step_end:
            raise ValueError("Window inspection supports only free native generation to message EOS")
        result = generate_window_unconstrained(provider, tokenizer, window_ms=window_ms,
            assistant_prefix_ids=sample.turn.assistant_prefix_ids,
            initial_state=sample.turn.current_input_state, max_new_tokens=max_new_tokens,
            cancelled=cancelled, deadline=deadline)
        result.update(compare_window_prediction(sample, result))
        result.update(selected_output_mode="free", output_mode_from_annotation=False)
    else:
        eos = {QWEN_IM_END_TOKEN_ID}
        tokenizer_eos = getattr(tokenizer, "eos_token_id", None)
        if tokenizer_eos is not None:
            eos.update(tokenizer_eos if isinstance(tokenizer_eos, (tuple, list)) else (tokenizer_eos,))
        selected_mode = output_mode
        if selected_mode == "sample":
            intent = sample.turn.assistant_intent_text
            selected_mode = "action" if intent is None else "empty-intention" if intent == "" else "intention"
        separator = tuple(tokenizer.encode("\n", add_special_tokens=False))
        prefixes = {"free": (), "action": (GUI_ACTION_STEP_BEGIN,),
                    "intention": (INTENTION_BEGIN_TOKEN_ID,),
                    "empty-intention": (INTENTION_BEGIN_TOKEN_ID, INTENTION_END_TOKEN_ID, *separator, GUI_ACTION_STEP_BEGIN)}
        if selected_mode not in prefixes:
            raise ValueError("Unknown output mode")
        if representation == NATIVE_TEXT_V1:
            if stop_on_step_end:
                raise ValueError("native_text_v1 stops at message EOS, never at a partial trajectory step")
            result = generate_native_unconstrained(provider, tokenizer, max_new_tokens=max_new_tokens,
                output_mode=selected_mode, cancelled=cancelled, deadline=deadline)
        else:
            result = generate_unconstrained(provider, tokenizer, max_new_tokens=max_new_tokens,
                eos_token_ids=tuple(sorted(eos)), stop_on_step_end=stop_on_step_end, cancelled=cancelled, deadline=deadline,
                program_prefix_token_ids=prefixes[selected_mode], force_action_after_intention=selected_mode == "intention",
                intention_separator_token_ids=separator)
        result.update(selected_output_mode=selected_mode, output_mode_from_annotation=output_mode == "sample")
    result.update(context_token_count=length, context_token_sha256=hashlib.sha256(
        json.dumps(context, separators=(",", ":")).encode()).hexdigest(),
        history_frame_count=len(frame_indices), cache_forward_calls=trace.calls,
        current_target_supplied_to_model=False,
        source_step=sample.turn.source_step, target_step=sample.turn.target_step,
        recording_segment_index=getattr(sample.turn, "recording_segment_index", 0),
        session_id=sample.turn.session_id, current_frame_path=sample.current_image_path,
        ordered_data_fingerprint=getattr(sample, "ordered_data_fingerprint", None),
        recorded_loss_enabled=getattr(sample.turn, "loss_enabled", None),
        recorded_supervision_keyframe=getattr(sample.turn, "supervision_keyframe", None),
        recorded_intention=sample.turn.assistant_intent_text,
        recorded_action_token_ids=list(sample.turn.action_token_ids))
    # No tensor/cache is returned: request-local provider/KV ownership ends here.
    return result


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--session-dir", required=True, action="append", type=Path)
    parser.add_argument("--sample-index", required=True, action="append", type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--resident-layers", type=int, default=1)
    parser.add_argument("--max-history-prefix-tokens", type=int, default=32768)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--stop-on-step-end", action="store_true")
    parser.add_argument("--output-mode", choices=("free", "action", "intention", "empty-intention", "sample"), default="free")
    parser.add_argument("--max-wall-seconds", type=float, default=600,
                        help="Cooperative deadline; cannot preempt a running load/frame preparation/model call")
    parser.add_argument("--control-file", type=Path)
    parser.add_argument("--control-generation", default="")
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if (not args.sample_index or min(args.sample_index) < 0 or len(args.sample_index) > 32
            or len(set(args.sample_index)) != len(args.sample_index)):
        parser.error("Select 1..32 distinct nonnegative sample indices")
    if not 1 <= args.max_new_tokens <= 16384 or not 1 <= args.resident_layers <= 64:
        parser.error("max-new-tokens must be1..16384 and resident-layers1..64")
    if not 1 <= args.max_history_prefix_tokens <= 32768 or not 0 < args.max_wall_seconds <= 1800:
        parser.error("History prefix must be1..32768; wall limit must be0..1800 seconds")
    if args.control_file is not None and not args.control_generation:
        parser.error("control-generation is required with control-file")
    model_path = args.model_path.resolve(strict=True)
    sessions = tuple(path.resolve(strict=True) for path in args.session_dir)
    output = args.output.resolve()
    if output.exists() or any(output.is_relative_to(path) for path in (model_path, *sessions)):
        parser.error("Report must be a new file outside model and recording directories")
    manifest_bytes = (model_path/"guipilot_production_manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    from guipilot.sample_contract import validate_sample_contract, saved_prediction_window_ms
    validate_sample_contract(manifest.get("training_state", {}).get("sample_contract"))
    if not manifest.get("full_weight_coverage"):
        parser.error("A complete trained production checkpoint is required")
    saved_config = json.loads((model_path/"config.json").read_text(encoding="utf-8"))
    config = GuiVLAModelConfig.from_model_path(model_path)
    representation = getattr(config, "action_representation", GUI_TOKENS_V1)
    window_ms = saved_prediction_window_ms(saved_config, manifest, training_mode=config.training_mode)
    if window_ms is not None and (representation != NATIVE_TEXT_V1 or args.output_mode != "free"
                                  or args.stop_on_step_end):
        parser.error("Prediction windows require --output-mode free and natural message EOS")
    schema_payload = saved_config.get("guipilot_training", {}).get(
        "semantic_action_schema" if representation == NATIVE_TEXT_V1 else "token_schema")
    if not isinstance(schema_payload, dict) or GuiTokenSchema.from_dict(schema_payload) != GuiTokenSchema():
        parser.error("This inspector requires the canonical semantic action schema")
    if representation == GUI_TOKENS_V1 and args.max_new_tokens > 2048:
        parser.error("legacy GUI-token inspection supports at most2048 new tokens")
    if representation == NATIVE_TEXT_V1 and args.stop_on_step_end:
        parser.error("native_text_v1 inspection ends only at the native message EOS")
    deadline = time.monotonic()+args.max_wall_seconds
    from guipilot.training.production_checkpoint import load_checkpoint_action_protocol
    saved_protocol = load_checkpoint_action_protocol(model_path)
    action_protocol = None if saved_protocol is None else saved_protocol.to_dict()
    tokenizer = load_qwen_tokenizer_for_gui(model_path,
        **({"action_representation": representation} if representation == NATIVE_TEXT_V1 else {}))
    build_config = SessionTrainingBuildConfig(
        max_history_prefix_tokens=args.max_history_prefix_tokens,
        history_frame_height=config.vision.image_height*2, history_frame_width=config.vision.image_width*2,
        action_protocol=action_protocol,
        training_mode=config.training_mode,
        action_representation=representation,
        prediction_window_ms=window_ms,
    )
    expected_order = manifest.get("training_state", {}).get("ordered_data_fingerprint")
    # The fingerprint includes the COMPLETE ordered raw stream. A limit here
    # would create a different dataset identity, not an unseen sample subset.
    samples = build_session_training_samples(sessions, tokenizer=tokenizer, config=build_config, for_inference=True,
        **({"saved_window_version": manifest["training_state"]["sample_contract"]["version"]} if window_ms else {}),
        limit=None if expected_order else max(args.sample_index)+1)
    if max(args.sample_index) >= len(samples):
        parser.error("sample-index is outside the selected Session sample sequence")
    dataset_order_verified = bool(expected_order and all(
        getattr(samples[index], "ordered_data_fingerprint", None) == expected_order for index in args.sample_index))
    if expected_order and not dataset_order_verified:
        parser.error("Selected recording dataset differs from the checkpoint's ordered-data fingerprint")

    def cancelled():
        if args.control_file is None:
            return False
        try:
            command = json.loads(args.control_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return command.get("command") == "stop" and command.get("generation") == args.control_generation

    payload = dict(format="guipilot.offline_free_generation_inspection.v1", checkpoint=str(model_path),
        checkpoint_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        checkpoint_global_step=manifest.get("global_step"),
        checkpoint_training_state={k: v for k, v in manifest.get("training_state", {}).items() if k != "intent_memory"},
        session_dirs=list(map(str, sessions)), input_protocol="qwen_session", build_config=asdict(build_config),
        history_teacher_forced=True, current_generation_unconstrained=args.output_mode == "free",
        generated_tokens_unconstrained=True, output_mode=args.output_mode, executes_actions=False, captures_screen=False,
        action_protocol=action_protocol,
        action_representation=representation,
        dataset_order_verified=dataset_order_verified,
        resident_layers=args.resident_layers, decoder="greedy_full_vocabulary", samples=[], errors=[],
        wall_limit_is_cooperative_between_model_calls=True)
    if window_ms is not None:
        payload.update(input_protocol="qwen_window_session", prediction_window_ms=window_ms,
                       history_content="executed_intervals_and_assistant_prefix",
                       token_exact_namespace="qwen_pair_edges_native_bpe")
    handle = None
    try:
        if not cancelled() and time.monotonic() < deadline:
            handle = build_runtime_model("gui-vla", steps=len(args.sample_index), device=args.device,
                model_path=model_path, qwen_resident_chunk_layers=args.resident_layers)
            payload["runtime_history_position_encoding"] = getattr(
                getattr(config, "bridge", None), "history_position_encoding", None)
            payload["history_position_migration_receipt"] = getattr(
                handle.model, "history_position_migration_receipt", None)
        for index in args.sample_index:
            if handle is None or cancelled() or time.monotonic() >= deadline:
                payload["stopped_before_sample"] = index
                payload["stop_reason"] = "cancelled" if cancelled() else "wall_time_limit"
                break
            from guipilot.training.intent_summary import resolve_evaluation_sample
            try:
                sample = resolve_evaluation_sample(samples, index, handle.model, handle.device,
                                                   cancelled=cancelled, deadline=deadline)
            except InterruptedError:
                payload["stopped_before_sample"] = index
                payload["stop_reason"] = "cancelled" if cancelled() else "wall_time_limit"
                break
            result = inspect_session_sample(handle.model, sample, tokenizer, device=handle.device,
                max_history_prefix_tokens=args.max_history_prefix_tokens, max_new_tokens=args.max_new_tokens,
                stop_on_step_end=args.stop_on_step_end, cancelled=cancelled, deadline=deadline,
                output_mode=args.output_mode)
            result["sample_index"] = index
            state = manifest.get("training_state", {})
            if dataset_order_verified and isinstance(state.get("completed_epochs"), int) and state["completed_epochs"] >= 1:
                result["training_coverage"] = "seen_before_checkpoint"
            elif dataset_order_verified and state.get("completed_epochs") == 0 and isinstance(state.get("sample_cursor"), int):
                result["training_coverage"] = "seen_before_checkpoint" if index < state["sample_cursor"] else "not_yet_seen_at_checkpoint"
            else:
                result["training_coverage"] = "not_established_by_this_inspection"
            payload["samples"].append(result)
            if result["generation_error"] is not None:
                payload["errors"].append(result["generation_error"])
                break
            if result["stop_reason"] in {"cancelled", "wall_time_limit"}:
                break
    except KeyboardInterrupt:
        payload["errors"].append({"type": "KeyboardInterrupt", "message": "User interrupted offline inspection"})
    except Exception as error:
        payload["errors"].append(_error(error))
    finally:
        if handle is not None:
            try:
                handle.close()
            except Exception as error:
                payload["errors"].append(_error(error))
    payload["strict_parse_success_count"] = sum(row["strict_parse_ok"] for row in payload["samples"])
    payload["strict_parse_failure_count"] = sum(not row["strict_parse_ok"] for row in payload["samples"])
    payload["text_integrity_failure_count"] = sum(not row["text_integrity_ok"] for row in payload["samples"])
    reasons = {row["stop_reason"] for row in payload["samples"]}
    reasons.add(payload.get("stop_reason"))
    payload["status"] = (
        "generation_error" if payload["errors"] else
        "cancelled" if "cancelled" in reasons else
        "wall_time_limit" if "wall_time_limit" in reasons else
        "invalid_output" if payload["strict_parse_failure_count"] else
        "text_integrity_warning" if payload["text_integrity_failure_count"] else
        "truncated_output" if any(row["truncated"] for row in payload["samples"]) else
        "ok" if payload["samples"] else "no_generation"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as destination:
        json.dump(payload, destination, indent=2, ensure_ascii=False, allow_nan=False)
        destination.write("\n")
    print(json.dumps({"output": str(output), "sample_count": len(payload["samples"]),
                      "status": payload["status"], "strict_parse_success_count": payload["strict_parse_success_count"],
                      "errors": payload["errors"], "executes_actions": False}, ensure_ascii=False))
    return 1 if payload["errors"] else 2 if payload["status"] in {
        "invalid_output", "truncated_output", "text_integrity_warning",
    } else 0


if __name__ == "__main__":
    raise SystemExit(main())
