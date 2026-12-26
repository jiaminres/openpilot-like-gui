from __future__ import annotations

# This module lives outside guipilot.data to keep inference imports acyclic.

from collections.abc import Sequence

from guipilot.action_representation import (
    GUI_TOKENS_V1, NATIVE_HISTORY_PAD_ID, NATIVE_TEXT_V1, normalize_action_representation,
)

from guipilot.action_protocol import (has_full_mouse_coordinate_protocol,
    validate_coordinate_system_prompt_budget)

from guipilot.models.gui_tokens import (
    QWEN_TOOL_RESPONSE_BEGIN_TEXT,
    QWEN_TOOL_RESPONSE_END_TEXT,
    GuiTokenSchema,
)


def _resolved_schema(schema: GuiTokenSchema | None) -> GuiTokenSchema:
    return schema or GuiTokenSchema()


def encode_raw_text(tokenizer, text: str) -> tuple[int, ...]:
    """Encode text without allowing the tokenizer to inject message boundaries."""

    encoded = tokenizer.encode(str(text), add_special_tokens=False)
    return tuple(int(token_id) for token_id in encoded)


def message_start_ids(tokenizer, role: str, *, schema: GuiTokenSchema | None = None) -> tuple[int, ...]:
    return (_resolved_schema(schema).im_start_id,) + encode_raw_text(tokenizer, f"{role}\n")


def message_end_ids(tokenizer, *, schema: GuiTokenSchema | None = None) -> tuple[int, ...]:
    return (_resolved_schema(schema).im_end_id,) + encode_raw_text(tokenizer, "\n")


def message_ids(tokenizer, role: str, content_ids: Sequence[int], *, schema: GuiTokenSchema | None = None) -> tuple[int, ...]:
    return (
        message_start_ids(tokenizer, role, schema=schema)
        + tuple(int(token_id) for token_id in content_ids)
        + message_end_ids(tokenizer, schema=schema)
    )


def system_message_ids(tokenizer, system_prompt: str, *, schema: GuiTokenSchema | None = None,
                       protocol=None) -> tuple[int, ...]:
    # The system text is complete at recording time. A saved action codec
    # cannot change the content in training, evaluation or live prefill.
    if not isinstance(system_prompt, str) or not system_prompt.strip():
        raise ValueError("system_prompt cannot be empty")
    if has_full_mouse_coordinate_protocol(protocol):
        validate_coordinate_system_prompt_budget(tokenizer, system_prompt, protocol)
    return message_ids(tokenizer, "system", encode_raw_text(tokenizer, system_prompt), schema=schema)


def _gui_delimiters(tokenizer, kind, schema, action_representation, legacy_gui_wrappers):
    """Native Qwen role/tool boundaries already delimit both tasks and observations."""
    native = normalize_action_representation(action_representation) == NATIVE_TEXT_V1
    if native and not legacy_gui_wrappers:
        return (), ()
    # Only archived window checkpoints and the original extended-token codec
    # used extra delimiters. Never strip tag-like text from the user's content.
    begin, end = f"<|gui_{kind}_begin|>", f"<|gui_{kind}_end|>"
    if native:
        return encode_raw_text(tokenizer, begin), encode_raw_text(tokenizer, end)
    token_ids = _resolved_schema(schema).token_ids
    return (token_ids[begin],), (token_ids[end],)


def task_delimiters(tokenizer, *, schema: GuiTokenSchema | None = None,
                    action_representation: str = GUI_TOKENS_V1, legacy_gui_wrappers: bool = False):
    return _gui_delimiters(tokenizer, "task", schema, action_representation, legacy_gui_wrappers)


def task_message_parts(tokenizer, task_text: str, *, schema: GuiTokenSchema | None = None,
                       action_representation: str = GUI_TOKENS_V1, legacy_gui_wrappers: bool = False):
    """Return prefix, original task text, suffix so ranges never include role markers."""
    task = str(task_text).strip()
    if not task:
        raise ValueError("task_text cannot be empty")
    left, right = task_delimiters(tokenizer, schema=schema, action_representation=action_representation,
                                  legacy_gui_wrappers=legacy_gui_wrappers)
    return (message_start_ids(tokenizer, "user", schema=schema) + left,
            encode_raw_text(tokenizer, task), right + message_end_ids(tokenizer, schema=schema))


def task_message_ids(tokenizer, task_text: str, *, schema: GuiTokenSchema | None = None,
                     action_representation: str = GUI_TOKENS_V1, legacy_gui_wrappers: bool = False) -> tuple[int, ...]:
    left, task, right = task_message_parts(tokenizer, task_text, schema=schema,
        action_representation=action_representation, legacy_gui_wrappers=legacy_gui_wrappers)
    return left + task + right


def tool_response_parts(tokenizer, *, schema: GuiTokenSchema | None = None):
    """Qwen's observation envelope, shared by current images and history."""
    return (message_start_ids(tokenizer, "user", schema=schema) + encode_raw_text(tokenizer, QWEN_TOOL_RESPONSE_BEGIN_TEXT),
            encode_raw_text(tokenizer, QWEN_TOOL_RESPONSE_END_TEXT) + message_end_ids(tokenizer, schema=schema))


def tool_response_message_ids(tokenizer, content_ids: Sequence[int], *, schema: GuiTokenSchema | None = None) -> tuple[int, ...]:
    left, right = tool_response_parts(tokenizer, schema=schema)
    return left + tuple(int(token_id) for token_id in content_ids) + right


def current_observation_content_ids(image_token_count: int, *, schema: GuiTokenSchema | None = None) -> tuple[int, ...]:
    count = int(image_token_count)
    if count <= 0:
        raise ValueError("image_token_count must be positive")
    resolved = _resolved_schema(schema)
    return (
        resolved.vision_start_id,
        *((resolved.image_pad_id,) * count),
        resolved.vision_end_id,
    )


def _history_content_parts(tokenizer, schema, action_representation, legacy_gui_wrappers):
    left, right = _gui_delimiters(tokenizer, "visual_memory", schema, action_representation, legacy_gui_wrappers)
    pad = NATIVE_HISTORY_PAD_ID if action_representation == NATIVE_TEXT_V1 else _resolved_schema(schema).memory_pad_id
    return left, pad, right


def history_observation_parts(tokenizer, *, schema: GuiTokenSchema | None = None,
        action_representation: str = GUI_TOKENS_V1, legacy_gui_wrappers: bool = False):
    """Split at the actual embedding slot. Its offset is len(left), not a search in prose."""
    before, after = tool_response_parts(tokenizer, schema=schema)
    left, pad, right = _history_content_parts(tokenizer, schema, action_representation, legacy_gui_wrappers)
    return before + left, pad, right + after


def history_observation_content_ids(tokenizer=None, *, schema: GuiTokenSchema | None = None,
        action_representation: str = GUI_TOKENS_V1) -> tuple[int, ...]:
    left, pad, right = _history_content_parts(tokenizer, schema, action_representation, False)
    return left + (pad,) + right


def assistant_payload_ids(
    tokenizer,
    *,
    action_token_ids: Sequence[int],
    intention_text: str | None = None,
    include_message_end: bool = True,
    schema: GuiTokenSchema | None = None,
    action_representation: str = GUI_TOKENS_V1,
) -> tuple[int, ...]:
    """Build an assistant payload while keeping natural-language intent outside action tokens."""

    resolved = _resolved_schema(schema)
    if normalize_action_representation(action_representation) == NATIVE_TEXT_V1:
        from guipilot.native_gui_codec import encode_assistant_target
        return encode_assistant_target(tokenizer, action_token_ids=action_token_ids,
            intention_text=intention_text,include_message_end=include_message_end,schema=resolved).token_ids
    action_ids = resolved.remap_gui_ids(action_token_ids)
    if intention_text is None:
        payload = action_ids
    else:
        payload = (
            (resolved.token_ids["<intention>"],)
            + encode_raw_text(tokenizer, str(intention_text))
            + (resolved.token_ids["</intention>"],)
            + encode_raw_text(tokenizer, "\n")
            + action_ids
        )
    return payload + (message_end_ids(tokenizer, schema=resolved) if include_message_end else ())


def history_turn_ids(
    tokenizer,
    *,
    assistant_token_ids: Sequence[int],
    schema: GuiTokenSchema | None = None,
    assistant_token_ids_are_gui_only: bool = False,
    include_visual_memory: bool = True,
    action_representation: str = GUI_TOKENS_V1,
    legacy_gui_wrappers: bool = False,
) -> tuple[int, ...]:
    """Build one compressed historical observation followed by its assistant output."""

    resolved = _resolved_schema(schema)
    representation = normalize_action_representation(action_representation)
    if assistant_token_ids_are_gui_only and representation == NATIVE_TEXT_V1:
        from guipilot.native_gui_codec import encode_semantic_gui_ids
        assistant = encode_semantic_gui_ids(tokenizer, assistant_token_ids, schema=resolved).token_ids
    else:
        assistant = (resolved.remap_gui_ids(assistant_token_ids) if assistant_token_ids_are_gui_only
                     else tuple(int(token_id) for token_id in assistant_token_ids))
    observation = ()
    if include_visual_memory:
        left, pad, right = history_observation_parts(tokenizer, schema=resolved,
            action_representation=representation, legacy_gui_wrappers=legacy_gui_wrappers)
        observation = left + (pad,) + right
    return (
        observation
        + message_start_ids(tokenizer, "assistant", schema=resolved)
        + assistant
        + message_end_ids(tokenizer, schema=resolved)
    )


def current_turn_prefix_ids(tokenizer, *, image_token_count: int, schema: GuiTokenSchema | None = None,
        action_representation: str = GUI_TOKENS_V1) -> tuple[int, ...]:
    """Build the current native-image observation and open the assistant message."""

    normalize_action_representation(action_representation)
    return (
        tool_response_message_ids(
            tokenizer,
            current_observation_content_ids(image_token_count, schema=schema),
            schema=schema,
        )
        + message_start_ids(tokenizer, "assistant", schema=schema)
    )
