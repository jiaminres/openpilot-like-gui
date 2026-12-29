"""Pure, explicit identity of derived decision samples and action timing."""
from collections.abc import Mapping
from guipilot.model_training_mode import ACTION_ONLY, history_images_enabled, normalize_training_mode
from guipilot.window_policy import PREDICTION_LEAD_MS, validate_prediction_window

SAMPLE_CONTRACT_VERSION = 3
WINDOW_CONTRACT_VERSION = 9  # Event-clock labels, sampled edge look-back, dual supervision.


def uses_legacy_window_wrappers(version: int | None) -> bool:
    if version is None:
        return False
    if type(version) is not int or version not in (4, 5, 6, 7, 8, WINDOW_CONTRACT_VERSION):
        raise ValueError("unsupported prediction-window history version")
    return version in (4, 5)


def current_sample_contract(training_mode: str = ACTION_ONLY, prediction_window_ms: int | None = None) -> dict[str, str | int]:
    mode = normalize_training_mode(training_mode)
    contract = {
        "version": SAMPLE_CONTRACT_VERSION,
        "sample_selection": "decision_spans",
        "action_dt_semantics": "post_action_hold",
        "history_visual_alignment": "completed_transition",
        "training_mode": mode,
        "history_visual_encoding": ("action_source_single_frame_yuv6" if history_images_enabled(mode)
                                    else "none_text_history_only"),
        "compact_policy": "recent_contiguous",
    }
    if prediction_window_ms is not None:
        contract.update(version=WINDOW_CONTRACT_VERSION, sample_selection="edge_anchored_groups",
                        compact_policy="parent_subtask_intent_v1",
                        long_hold_policy="explicit_until_next_edge",
                        action_codec="qwen_edges_absolute_1000", prediction_lead_ms=PREDICTION_LEAD_MS,
                        prediction_window_ms=validate_prediction_window(prediction_window_ms),
                        history_visual_alignment="past_observation_and_executed_interval",
                        history_action_policy="executed_before_observation",
                        pending_action_encoding="assistant_queue_across_children")
    return contract


def validate_sample_contract(value: object, training_mode: str | None = None) -> dict[str, str | int]:
    if not isinstance(value, Mapping):
        raise ValueError("sample_contract must explicitly match the current decision-sample contract")
    mode = value.get("training_mode") if training_mode is None else training_mode
    try:
        expected = current_sample_contract(mode, value.get("prediction_window_ms"))
    except ValueError as exc:
        raise ValueError("sample_contract has an invalid training_mode") from exc
    # Keep the saved descriptor exact. V4 also used the older compact policy;
    # V5 differs from V6 only in the serialized history. V7 also changes targets.
    if expected["version"] == WINDOW_CONTRACT_VERSION:
        if value.get("version") == 8:
            expected.update(version=8)
        if value.get("version") in (4, 5, 6, 7):
            expected.update(version=value["version"], action_codec="qwen_pair_edges",
                            pending_action_encoding="assistant_pair_prefix")
        if value.get("version") == 4:
            expected.update(version=4, compact_policy="recent_contiguous")
    if (not isinstance(value, Mapping) or set(value) != set(expected)
            or any(type(value[name]) is not type(item) or value[name] != item
                   for name, item in expected.items())):
        raise ValueError("sample_contract must explicitly match the current decision-sample contract")
    return dict(expected)


def validate_resume_contract(value: object) -> dict[str, str | int]:
    """Reading an old model is fine; a saved cursor refers to the old labels."""
    saved = validate_sample_contract(value)
    if "prediction_window_ms" in saved and saved["version"] != WINDOW_CONTRACT_VERSION:
        raise ValueError("旧窗口模型使用不同的监督目标，请用开始训练开启新素材阶段")
    return saved


def saved_prediction_window_ms(config: Mapping, manifest: Mapping, *,
                               training_mode: str | None = None) -> int | None:
    """A saved sample contract, not a UI default, decides the action grammar."""
    contracts = []
    for owner in (config.get("guipilot_training"), manifest.get("training_state")):
        if owner is None:
            continue
        if not isinstance(owner, Mapping):
            raise ValueError("saved model training metadata must be an object")
        if "sample_contract" in owner:
            contracts.append(validate_sample_contract(owner["sample_contract"], training_mode))
    if len(contracts) == 2 and contracts[0] != contracts[1]:
        raise ValueError("config and manifest sample_contract disagree")
    return contracts[0].get("prediction_window_ms") if contracts else None
