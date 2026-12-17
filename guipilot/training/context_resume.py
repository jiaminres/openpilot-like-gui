"""Explicit, auditable transitions between total-context and history budgets."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from collections.abc import Mapping
from typing import Any
from guipilot.training.sample_progress import SampleProgress
from guipilot.model_training_mode import normalize_training_mode
from guipilot.supervision_scope import MOUSE_COORDINATES_ONLY, saved_supervision_scope

HISTORY_PREFIX = "history_prefix"
TOTAL_CONTEXT = "total_context"
SUPERVISION_PROMPT_REBUILD = "supervision_prompt_rebuild_v1"
_FIELDS = frozenset({"context_budget_kind", "max_history_prefix_tokens", "ordered_data_fingerprint",
                     "input_plan_fingerprint", "plan_resume_receipts"})


def has_context_budget_fields(state: Mapping[str, Any]) -> bool:
    return bool(_FIELDS.intersection(state))


def checkpoint_context_budget_kind(state: Mapping[str, Any]) -> str:
    """Only absence of ALL new budget fields identifies the known old format."""
    if not has_context_budget_fields(state):
        return TOTAL_CONTEXT
    if state.get("context_budget_kind") != HISTORY_PREFIX:
        raise ValueError("incomplete/unsupported context budget protocol")
    limit = state.get("max_history_prefix_tokens")
    if type(limit) is not int or limit <= 0:
        raise ValueError("max_history_prefix_tokens must be positive")
    if "max_context_tokens" in state and (type(state["max_context_tokens"]) is not int or state["max_context_tokens"] != limit):
        raise ValueError("legacy numeric alias disagrees with the explicit history budget")
    for name in ("ordered_data_fingerprint", "input_plan_fingerprint"):
        if not isinstance(state.get(name), str) or not state[name]:
            raise ValueError(f"context budget protocol requires {name}")
    receipts = state.get("plan_resume_receipts", ())
    if not isinstance(receipts, (list, tuple)) or any(not isinstance(item, dict) for item in receipts):
        raise ValueError("invalid plan resume receipts")
    for receipt in receipts:
        if receipt.get("kind") == SUPERVISION_PROMPT_REBUILD:
            validate_supervision_prompt_receipt(receipt)
            continue
        if receipt.get("kind") != "training_plan_rebuild_v2":
            continue
        body = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
        digest = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        if receipt.get("receipt_sha256") != digest:
            raise ValueError("input-plan rebuild receipt checksum mismatch")
        normalize_training_mode(receipt.get("source_training_mode"))
        normalize_training_mode(receipt.get("destination_training_mode"))
        if (receipt.get("source_context_budget_kind") != HISTORY_PREFIX
                or receipt.get("destination_context_budget_kind") != HISTORY_PREFIX):
            raise ValueError("input-plan rebuild receipt has an invalid context contract")
    return HISTORY_PREFIX


def context_source_signature(metadata: Any) -> str:
    """Bind the exact validated source including its original plan/progress/Adam."""
    payload = dict(artifact_type=metadata.artifact_type, completed_epochs=metadata.completed_epochs,
                   global_step=metadata.global_step, training_state=metadata.training_state,
                   tokenizer=metadata.tokenizer)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _receipt_digest(receipt: Mapping[str, Any]) -> str:
    body = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _protocol_checksum(state: Mapping[str, Any]) -> str | None:
    value = state.get("action_protocol")
    if value is None:
        return None
    from guipilot.action_protocol import ActionProtocol
    return ActionProtocol.from_dict(value).to_dict()["checksum"]


def validate_supervision_prompt_receipt(receipt: Mapping[str, Any]) -> None:
    if receipt.get("receipt_sha256") != _receipt_digest(receipt):
        raise ValueError("supervision/prompt rebuild receipt checksum mismatch")
    for name in ("source_checkpoint_signature", "source_manifest_sha256", "source_ordered_data_fingerprint",
                 "ordered_data_fingerprint", "source_input_plan_fingerprint", "destination_input_plan_fingerprint",
                 "source_sample_fingerprint", "destination_sample_fingerprint", "dataset_fingerprint",
                 "ordered_decision_keys_sha256"):
        value = receipt.get(name)
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"supervision/prompt rebuild receipt requires SHA256 {name}")
    for side in ("source", "destination"):
        scope = saved_supervision_scope({"supervision_scope": receipt.get(f"{side}_supervision_scope")})
        if side == "source":
            source_scope = scope
        else:
            destination_scope = scope
        normalize_training_mode(receipt.get(f"{side}_training_mode"))
        if receipt.get(f"{side}_context_budget_kind") != HISTORY_PREFIX:
            raise ValueError("supervision/prompt rebuild requires the history-prefix contract")
        for suffix in ("action_protocol_checksum", "loss_objective_checksum"):
            value = receipt.get(f"{side}_{suffix}")
            if value is not None and (not isinstance(value, str) or len(value) != 64
                                     or any(c not in "0123456789abcdef" for c in value)):
                raise ValueError("supervision/prompt rebuild has invalid policy checksum")
    if ((source_scope == MOUSE_COORDINATES_ONLY) == (destination_scope == MOUSE_COORDINATES_ONLY)
            or receipt["source_sample_fingerprint"] != receipt["destination_sample_fingerprint"]
            or receipt.get("source_plan_revalidated") is not True
            or receipt.get("stable_decisions_revalidated") is not True):
        raise ValueError("supervision/prompt rebuild requires an explicit same-decision scope transition")
    for name, minimum in (("source_global_step", 0), ("source_sample_cursor", 0), ("source_optimizer_step", 0),
                          ("source_current_epoch_step", 0), ("source_completed_epochs", 0),
                          ("dataset_start_global_step", 0), ("epoch_sample_count", 1),
                          ("max_history_prefix_tokens", 1), ("target_epochs", 1)):
        if type(receipt.get(name)) is not int or receipt[name] < minimum:
            raise ValueError(f"supervision/prompt rebuild has invalid {name}")
    if not isinstance(receipt.get("training_run_id"), str) or not receipt["training_run_id"]:
        raise ValueError("supervision/prompt rebuild requires the original run identity")
    if (type(receipt.get("inherit_optimizer")) is not bool
            or receipt.get("destination_initial_optimizer_step") !=
            (receipt["source_optimizer_step"] if receipt["inherit_optimizer"] else 0)):
        raise ValueError("supervision/prompt rebuild has an invalid optimizer inheritance record")


def make_supervision_prompt_resume_receipt(metadata: Any, *, ordered_data_fingerprint: str,
        input_plan_fingerprint: str, max_history_prefix_tokens: int, epoch_sample_count: int,
        sample_fingerprint: str, dataset_fingerprint: str, ordered_decision_keys_sha256: str,
        supervision_scope: str, action_protocol: Mapping[str, Any], loss_objective: Mapping[str, Any] | None,
        training_mode: str, target_epochs: int, inherit_optimizer: bool = True) -> dict[str, Any]:
    """Call only after an exact old-plan reconstruction and stable-decision proof."""
    state = metadata.training_state
    receipt = dict(kind=SUPERVISION_PROMPT_REBUILD,
        source_checkpoint_signature=context_source_signature(metadata),
        source_manifest_sha256=hashlib.sha256(metadata.manifest_path.read_bytes()).hexdigest(),
        source_context_budget_kind=checkpoint_context_budget_kind(state), destination_context_budget_kind=HISTORY_PREFIX,
        source_global_step=metadata.global_step, source_sample_cursor=state["sample_cursor"],
        source_current_epoch_step=state["current_epoch_step"], source_completed_epochs=metadata.completed_epochs,
        source_optimizer_step=state["optimizer_step"], source_sample_fingerprint=state["sample_fingerprint"],
        destination_sample_fingerprint=sample_fingerprint, dataset_fingerprint=dataset_fingerprint,
        source_ordered_data_fingerprint=state["ordered_data_fingerprint"],
        ordered_data_fingerprint=ordered_data_fingerprint,
        source_input_plan_fingerprint=state["input_plan_fingerprint"], destination_input_plan_fingerprint=input_plan_fingerprint,
        source_supervision_scope=saved_supervision_scope(state), destination_supervision_scope=supervision_scope,
        source_action_protocol_checksum=_protocol_checksum(state), destination_action_protocol_checksum=action_protocol["checksum"],
        source_loss_objective_checksum=(state.get("loss_objective") or {}).get("checksum"),
        destination_loss_objective_checksum=None if loss_objective is None else loss_objective["checksum"],
        source_training_mode=state.get("training_mode", "joint"), destination_training_mode=training_mode,
        training_run_id=state["training_run_id"], dataset_start_global_step=state.get("dataset_start_global_step", 0),
        max_history_prefix_tokens=max_history_prefix_tokens, epoch_sample_count=epoch_sample_count,
        target_epochs=target_epochs, ordered_decision_keys_sha256=ordered_decision_keys_sha256,
        inherit_optimizer=inherit_optimizer,
        destination_initial_optimizer_step=state["optimizer_step"] if inherit_optimizer else 0,
        source_plan_revalidated=True, stable_decisions_revalidated=True)
    receipt["receipt_sha256"] = _receipt_digest(receipt)
    validate_supervision_prompt_receipt(receipt)
    return receipt


def make_plan_resume_receipt(metadata: Any, *, sample_cursor: int, ordered_data_fingerprint: str,
                             input_plan_fingerprint: str, max_history_prefix_tokens: int,
                             epoch_sample_count: int, training_mode: str | None = None) -> dict[str, Any]:
    receipt = dict(source_checkpoint_signature=context_source_signature(metadata),
                source_context_budget_kind=checkpoint_context_budget_kind(metadata.training_state),
                source_global_step=metadata.global_step, source_sample_cursor=sample_cursor,
                source_sample_fingerprint=metadata.training_state.get("sample_fingerprint"),
                destination_context_budget_kind=HISTORY_PREFIX,
                destination_input_plan_fingerprint=input_plan_fingerprint,
                ordered_data_fingerprint=ordered_data_fingerprint,
                max_history_prefix_tokens=max_history_prefix_tokens, epoch_sample_count=epoch_sample_count,
                training_run_id=metadata.training_state["training_run_id"])
    if checkpoint_context_budget_kind(metadata.training_state) == HISTORY_PREFIX:
        receipt.update(kind="training_plan_rebuild_v2",
            source_input_plan_fingerprint=metadata.training_state["input_plan_fingerprint"],
            source_training_mode=metadata.training_state.get("training_mode", "joint"),
            destination_training_mode=training_mode,
            dataset_start_global_step=metadata.training_state.get("dataset_start_global_step", 0))
        receipt["receipt_sha256"] = hashlib.sha256(json.dumps(receipt, sort_keys=True,
            separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    return receipt


def plan_receipt_proves_source(current: Any, source: Any) -> bool:
    """A matching raw hash alone never grants cross-plan pruning/rebinding."""
    state = current.training_state
    try:
        if checkpoint_context_budget_kind(state) != HISTORY_PREFIX:
            return False
        source_kind = checkpoint_context_budget_kind(source.training_state)
        signature = context_source_signature(source)
    except (KeyError, TypeError, ValueError):
        return False
    if source_kind == HISTORY_PREFIX and _prompt_receipt_chain_proves_source(current, source):
        return True
    if source_kind == HISTORY_PREFIX:
        old = source.training_state
        if (old.get("sample_fingerprint") != state.get("sample_fingerprint")
                or old.get("ordered_data_fingerprint") != state.get("ordered_data_fingerprint")
                or old.get("epoch_sample_count") != state.get("epoch_sample_count")
                or old.get("training_run_id") != state.get("training_run_id")
                or old.get("dataset_start_global_step", 0) != state.get("dataset_start_global_step", 0)
                or source.global_step > current.global_step
                or old.get("sample_cursor", 0) > state.get("sample_cursor", 0)):
            return False
        reachable = {old["input_plan_fingerprint"]}
        saw_exact_source = False
        for receipt in state.get("plan_resume_receipts", ()):
            if receipt.get("kind") != "training_plan_rebuild_v2":
                continue
            body = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
            digest = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
            if receipt.get("receipt_sha256") != digest:
                return False
            if (receipt.get("training_run_id") != state["training_run_id"]
                    or receipt.get("ordered_data_fingerprint") != state["ordered_data_fingerprint"]
                    or receipt.get("source_sample_fingerprint") != state["sample_fingerprint"]
                    or receipt.get("epoch_sample_count") != state["epoch_sample_count"]
                    or receipt.get("dataset_start_global_step", 0) != state.get("dataset_start_global_step", 0)):
                return False
            if receipt.get("source_checkpoint_signature") == signature:
                if (receipt.get("source_input_plan_fingerprint") != old["input_plan_fingerprint"]
                        or receipt.get("source_global_step") != source.global_step
                        or receipt.get("source_sample_cursor") != old["sample_cursor"]):
                    return False
                saw_exact_source = True
            if saw_exact_source and receipt.get("source_input_plan_fingerprint") in reachable:
                reachable.add(receipt.get("destination_input_plan_fingerprint"))
        final = any(receipt.get("kind") == "training_plan_rebuild_v2"
            and receipt.get("destination_input_plan_fingerprint") == state["input_plan_fingerprint"]
            and receipt.get("max_history_prefix_tokens") == state["max_history_prefix_tokens"]
            and receipt.get("destination_training_mode") == state.get("training_mode")
            for receipt in state.get("plan_resume_receipts", ()))
        return saw_exact_source and state["input_plan_fingerprint"] in reachable and final
    return any(receipt.get("source_checkpoint_signature") == signature
               and receipt.get("source_context_budget_kind") == TOTAL_CONTEXT
               and receipt.get("source_global_step") == source.global_step <= current.global_step
               and receipt.get("training_run_id") == source.training_state.get("training_run_id") == state.get("training_run_id")
               and receipt.get("ordered_data_fingerprint") == state["ordered_data_fingerprint"]
               and receipt.get("epoch_sample_count") == state["epoch_sample_count"]
               and receipt.get("destination_input_plan_fingerprint") == state["input_plan_fingerprint"]
               and receipt.get("destination_context_budget_kind") == HISTORY_PREFIX
               and receipt.get("max_history_prefix_tokens") == state["max_history_prefix_tokens"]
               and type(receipt.get("source_sample_cursor")) is int
               and (receipt["source_sample_cursor"] == state["sample_cursor"] if source.global_step == current.global_step
                    else receipt["source_sample_cursor"] < state["sample_cursor"])
               for receipt in state.get("plan_resume_receipts", ()))


def _prompt_receipt_chain_proves_source(current: Any, source: Any) -> bool:
    """Follow exact-source plan and prompt edges without rewriting either raw identity."""
    state, old = current.training_state, source.training_state
    try:
        if (old.get("sample_identity_kind") != "stable_decision_v1"
                or state.get("sample_identity_kind") != "stable_decision_v1"
                or old.get("sample_fingerprint") != state.get("sample_fingerprint")
                or old.get("dataset_fingerprint") != state.get("dataset_fingerprint")
                or old.get("epoch_sample_count") != state.get("epoch_sample_count")
                or old.get("training_run_id") != state.get("training_run_id")
                or old.get("dataset_start_global_step", 0) != state.get("dataset_start_global_step", 0)
                or source.global_step > current.global_step
                or old.get("sample_cursor", 0) > state.get("sample_cursor", 0)):
            return False
        signature = context_source_signature(source)
        start = (old["ordered_data_fingerprint"], old["input_plan_fingerprint"], _protocol_checksum(old))
        finish = (state["ordered_data_fingerprint"], state["input_plan_fingerprint"], _protocol_checksum(state))
        reachable: set[tuple[str, str, str | None]] = set()
        saw_prompt = False
        for receipt in state.get("plan_resume_receipts", ()):
            kind = receipt.get("kind")
            if kind not in ("training_plan_rebuild_v2", SUPERVISION_PROMPT_REBUILD):
                continue
            if receipt.get("receipt_sha256") != _receipt_digest(receipt):
                return False
            if (receipt.get("training_run_id") != state["training_run_id"]
                    or receipt.get("source_sample_fingerprint") != state["sample_fingerprint"]
                    or receipt.get("epoch_sample_count") != state["epoch_sample_count"]
                    or receipt.get("dataset_start_global_step", 0) != state.get("dataset_start_global_step", 0)):
                return False
            if kind == SUPERVISION_PROMPT_REBUILD:
                validate_supervision_prompt_receipt(receipt)
                saw_prompt = True
                if receipt["dataset_fingerprint"] != state["dataset_fingerprint"]:
                    return False
                left = (receipt["source_ordered_data_fingerprint"], receipt["source_input_plan_fingerprint"],
                        receipt["source_action_protocol_checksum"])
                right = (receipt["ordered_data_fingerprint"], receipt["destination_input_plan_fingerprint"],
                         receipt["destination_action_protocol_checksum"])
                candidates = (left,)
            else:
                candidates = tuple(node for node in (*reachable, start)
                    if node[:2] == (receipt.get("ordered_data_fingerprint"), receipt.get("source_input_plan_fingerprint")))
            for left in candidates:
                if receipt.get("source_checkpoint_signature") == signature:
                    if (left != start or receipt.get("source_global_step") != source.global_step
                            or receipt.get("source_sample_cursor") != old["sample_cursor"]):
                        return False
                    reachable.add(start)
                if left not in reachable:
                    continue
                if kind == "training_plan_rebuild_v2":
                    right = (left[0], receipt["destination_input_plan_fingerprint"], left[2])
                reachable.add(right)
        return saw_prompt and finish in reachable
    except (KeyError, TypeError, ValueError):
        return False


@dataclass(frozen=True, slots=True)
class PreparedContextResume:
    progress: SampleProgress
    legacy_receipts: tuple[dict[str, Any], ...]
    plan_receipts: tuple[dict[str, Any], ...]
    ordered_data_fingerprint: str
    input_plan_fingerprint: str
    max_history_prefix_tokens: int

    def checkpoint_fields(self) -> dict[str, Any]:
        return dict(context_budget_kind=HISTORY_PREFIX, max_history_prefix_tokens=self.max_history_prefix_tokens,
                    ordered_data_fingerprint=self.ordered_data_fingerprint,
                    input_plan_fingerprint=self.input_plan_fingerprint,
                    plan_resume_receipts=list(self.plan_receipts))
