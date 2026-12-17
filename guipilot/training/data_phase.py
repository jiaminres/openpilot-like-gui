"""Explicit dataset-stage provenance, without importing models or tensor libraries.

A receipt is integrity-checked bookkeeping, not a signature or a substitute for
comparing the actual destination dataset fingerprints during normal resume.
The builder accepts an already verified manifest mapping; its caller owns the
on-disk manifest hash and the existing optimizer-index/header verification.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from collections.abc import Mapping
from typing import Any
from guipilot.model_training_mode import JOINT, normalize_training_mode
from guipilot.training.context_resume import SUPERVISION_PROMPT_REBUILD, validate_supervision_prompt_receipt

DATA_PHASE_FORMAT = "guipilot.explicit_data_phase"
DATA_PHASE_VERSION = 1
SAME_OUTPUT_PHASE_PROOF = "same_output_data_phase_v1"
DATA_PHASE_RECEIPTS = "data_phase_receipts"
DATA_PHASE_ID = "data_phase_id"
DATASET_START_GLOBAL_STEP = "dataset_start_global_step"
_FINGERPRINTS = ("sample_fingerprint", "ordered_data_fingerprint", "input_plan_fingerprint")
_FIELDS = frozenset((DATA_PHASE_RECEIPTS, DATA_PHASE_ID, DATASET_START_GLOBAL_STEP))
_SOURCE_FIELDS = frozenset((
    "training_run_id", "global_step", "optimizer_step", "sample_cursor", "current_epoch_step",
    "completed_epochs", "epoch_sample_count", DATASET_START_GLOBAL_STEP, DATA_PHASE_ID,
    "gradient_window_complete", "previous_receipt_sha256", "dataset_fingerprint", *_FINGERPRINTS,
))
_TARGET_FIELDS = frozenset(("training_run_id", DATA_PHASE_ID, DATASET_START_GLOBAL_STEP,
                            "epoch_sample_count", "dataset_fingerprint", *_FINGERPRINTS))
# This legacy plan fingerprint includes B; record it, but preserve the existing
# guarantee that changing B/G alone does not change a dataset-stage identity.
# A prompt replan can legitimately change the ordered *input* fingerprint;
# verify both endpoints together below. Physical sample identity stays fixed.
_BINDING_FIELDS = _TARGET_FIELDS - {"dataset_fingerprint", "ordered_data_fingerprint", "input_plan_fingerprint"}
_RECEIPT_FIELDS = frozenset(("format", "version", "source_manifest_sha256", "source", "target", "receipt_sha256"))


def normalize_checkpoint_dataset_label(value: str) -> str:
    """Deterministic ASCII basename, never a filesystem path."""
    if not isinstance(value,str) or not value.strip():
        raise ValueError("checkpoint dataset label must be nonempty text")
    clean=re.sub(r"[^A-Za-z0-9_-]+","-",value.strip()).strip("-_")
    if not clean:
        clean="dataset-"+hashlib.sha256(value.encode()).hexdigest()[:10]
    return clean[:32].rstrip("-_")


def validate_same_output_data_phase_proof(value: Any, *, source_manifest_sha256: str,
        source_global_step: int) -> dict[str, Any]:
    fields={"kind","output_dir","source_artifact_name","owned_checkpoints","proof_sha256"}
    if not isinstance(value,dict) or set(value)!=fields or value["kind"]!=SAME_OUTPUT_PHASE_PROOF:
        raise ValueError("invalid same-output data phase proof")
    body={key:item for key,item in value.items() if key!="proof_sha256"}
    if value["proof_sha256"]!=_digest(body):
        raise ValueError("same-output data phase proof hash mismatch")
    root=value["output_dir"]
    if not isinstance(root,str) or not Path(root).is_absolute() or str(Path(root).resolve())!=root:
        raise ValueError("same-output data phase proof needs an exact absolute output root")
    name=value["source_artifact_name"]
    if not isinstance(name,str) or Path(name).name!=name or name in (".",".."):
        raise ValueError("invalid same-output source artifact basename")
    anchors=value["owned_checkpoints"]
    if not isinstance(anchors,list) or not anchors:
        raise ValueError("same-output data phase proof needs verified source anchors")
    seen=set()
    source_found=False
    for anchor in anchors:
        if not isinstance(anchor,dict) or set(anchor)!={"artifact_name","manifest_sha256","checkpoint_signature","global_step"}:
            raise ValueError("invalid same-output checkpoint anchor")
        basename=anchor["artifact_name"]
        if (not isinstance(basename,str) or Path(basename).name!=basename or basename.startswith(".")
                or basename in seen):
            raise ValueError("invalid or repeated same-output checkpoint basename")
        seen.add(basename)
        _sha256(anchor["manifest_sha256"],"owned manifest SHA")
        _sha256(anchor["checkpoint_signature"],"owned checkpoint signature")
        step=_integer(anchor["global_step"],"owned checkpoint global_step")
        if step>source_global_step:
            raise ValueError("same-output anchor is ahead of the confirmed source")
        if basename==name:
            source_found=(anchor["manifest_sha256"]==source_manifest_sha256 and step==source_global_step)
    if not source_found:
        raise ValueError("same-output proof does not bind its exact confirmed source")
    return json.loads(json.dumps(value,allow_nan=False))


def has_data_phase_fields(state: Mapping[str, Any]) -> bool:
    return bool(_FIELDS.intersection(state))


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{name} must be a nonempty identifier")
    return value


def _sha256(value: Any, name: str) -> str:
    if (not isinstance(value, str) or len(value) != 64
            or any(char not in "0123456789abcdef" for char in value)):
        raise ValueError(f"{name} must be a lowercase SHA256 hex digest")
    return value


def _digest(payload: Mapping[str, Any]) -> str:
    try:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise ValueError("data phase receipt must contain finite JSON metadata") from exc
    return hashlib.sha256(raw).hexdigest()


def _validate_coordinate(state: Mapping[str, Any], *, global_step: int, completed_epochs: int) -> None:
    """Check local sample arithmetic independently of the lifetime step axis."""
    step = _integer(global_step, "global_step")
    epochs = _integer(completed_epochs, "completed_epochs")
    origin = _integer(state.get(DATASET_START_GLOBAL_STEP, 0), DATASET_START_GLOBAL_STEP)
    cursor = _integer(state.get("sample_cursor"), "sample_cursor")
    count = _integer(state.get("epoch_sample_count"), "epoch_sample_count", 1)
    current = _integer(state.get("current_epoch_step"), "current_epoch_step")
    if origin > step:
        raise ValueError("dataset origin exceeds global step")
    stage_steps, within = step - origin, cursor % count
    if (epochs != cursor // count or state.get("global_step") != step
            or type(state.get("global_step")) is not int
            or type(state.get("completed_epochs")) is not int or state["completed_epochs"] != epochs
            or (within == 0 and current != 0) or (within > 0 and not 0 < current <= within)
            or current > stage_steps or stage_steps > cursor or epochs > stage_steps - current):
        raise ValueError("inconsistent dataset-stage sample/microstep progress")


def _validate_receipt(receipt: Any) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    if not isinstance(receipt, dict):
        raise ValueError("invalid data phase receipt fields")
    version = receipt.get("version")
    fields = _RECEIPT_FIELDS | ({"optimizer_policy"} if version in (2,3) else set())
    if version==3:
        fields|={"same_output_restart"}
    if set(receipt) != fields:
        raise ValueError("invalid data phase receipt fields")
    if (receipt["format"] != DATA_PHASE_FORMAT or type(receipt["version"]) is not int
            or receipt["version"] not in (DATA_PHASE_VERSION, 2, 3)):
        raise ValueError("unsupported data phase receipt format/version")
    _sha256(receipt["source_manifest_sha256"], "source_manifest_sha256")
    _sha256(receipt["receipt_sha256"], "receipt_sha256")
    body = {name: value for name, value in receipt.items() if name != "receipt_sha256"}
    if receipt["receipt_sha256"] != _digest(body):
        raise ValueError("data phase receipt integrity hash does not match")
    source, target = receipt["source"], receipt["target"]
    source_fields = _SOURCE_FIELDS | ({"training_mode", "optimizer_origin_global_step", "optimizer_origin_step", "plan_resume_receipts"}
                                     if version in (2,3) else set())
    target_fields = _TARGET_FIELDS | ({"training_mode", "optimizer_origin_step"} if version in (2,3) else set())
    if version==3:
        target_fields|={"same_output_data_phase","checkpoint_dataset_label","phase_step"}
    if not isinstance(source, dict) or set(source) != source_fields:
        raise ValueError("invalid data phase source fields")
    if not isinstance(target, dict) or set(target) != target_fields:
        raise ValueError("invalid data phase target fields")
    for label, item in (("source", source), ("target", target)):
        _identifier(item["training_run_id"], f"{label}.training_run_id")
        for name in (*_FINGERPRINTS, "dataset_fingerprint"):
            _sha256(item[name], f"{label}.{name}")
        _integer(item["epoch_sample_count"], f"{label}.epoch_sample_count", 1)
        _integer(item[DATASET_START_GLOBAL_STEP], f"{label}.{DATASET_START_GLOBAL_STEP}")
    _identifier(target[DATA_PHASE_ID], f"target.{DATA_PHASE_ID}")
    origin = source[DATASET_START_GLOBAL_STEP]
    if origin:
        _identifier(source[DATA_PHASE_ID], f"source.{DATA_PHASE_ID}")
        _sha256(source["previous_receipt_sha256"], "source.previous_receipt_sha256")
    elif source[DATA_PHASE_ID] is not None or source["previous_receipt_sha256"] is not None:
        raise ValueError("initial source cannot claim an inherited data phase")
    _validate_coordinate(source, global_step=source["global_step"], completed_epochs=source["completed_epochs"])
    if source["gradient_window_complete"] is not True:
        raise ValueError("data phase source is not a complete gradient window")
    adam = _integer(source["optimizer_step"], "source.optimizer_step")
    if not 0 < source["global_step"] or adam > source["global_step"]:
        raise ValueError("data phase source has invalid global/Adam progress")
    if target[DATASET_START_GLOBAL_STEP] != source["global_step"]:
        raise ValueError("data phase target origin does not equal source global step")
    if source["training_run_id"] == target["training_run_id"]:
        raise ValueError("a new data phase requires a new training run identity")
    if source[DATA_PHASE_ID] == target[DATA_PHASE_ID]:
        raise ValueError("a new data phase requires a new data phase identity")
    if version == 1 and all(source[name] == target[name] for name in _FINGERPRINTS):
        raise ValueError("data phase transition did not change the dataset/input identity")
    if version in (2,3):
        normalize_training_mode(source["training_mode"])
        normalize_training_mode(target["training_mode"])
        policy = receipt["optimizer_policy"]
        expected_adam = adam if policy == "inherit_compatible" else 0
        if policy not in ("inherit_compatible", "fresh") or type(target["optimizer_origin_step"]) is not int or target["optimizer_origin_step"] != expected_adam:
            raise ValueError("independent optimizer inheritance policy disagrees with its origin")
        origin = _integer(source["optimizer_origin_global_step"], "source.optimizer_origin_global_step")
        origin_step = _integer(source["optimizer_origin_step"], "source.optimizer_origin_step")
        if origin > source["global_step"] or not origin_step <= adam <= origin_step + source["global_step"] - origin:
            raise ValueError("source optimizer origin and saved Adam progress disagree")
    if version==3:
        validate_same_output_data_phase_proof(receipt["same_output_restart"],
            source_manifest_sha256=receipt["source_manifest_sha256"],source_global_step=source["global_step"])
        label=target["checkpoint_dataset_label"]
        if (target["same_output_data_phase"] is not True or normalize_checkpoint_dataset_label(label)!=label
                or type(target["phase_step"]) is not int or target["phase_step"]!=0
                or re.fullmatch(r"[A-Za-z0-9_-]{1,64}",target[DATA_PHASE_ID]) is None):
            raise ValueError("invalid same-output data phase display/name identity")
        if source["sample_fingerprint"]==target["sample_fingerprint"] and source["epoch_sample_count"]==target["epoch_sample_count"]:
            raise ValueError("same-output restart requires changed physical decision samples")
    return source, target


def _optimizer_origin(receipt: Mapping[str, Any]) -> int:
    return receipt["target"].get("optimizer_origin_step", receipt["source"]["optimizer_step"])


def _input_plan_reaches(state: Mapping[str, Any], anchor: Mapping[str, Any]) -> bool:
    """Follow in-stage replan edges without editing the immutable stage receipt."""
    reachable = {(anchor["ordered_data_fingerprint"], anchor["input_plan_fingerprint"])}
    receipts = state.get("plan_resume_receipts", ())
    if not isinstance(receipts, (list, tuple)):
        return False
    for receipt in receipts:
        if not isinstance(receipt, dict):
            return False
        kind = receipt.get("kind")
        if kind not in ("training_plan_rebuild_v2", SUPERVISION_PROMPT_REBUILD):
            continue
        if (receipt.get("training_run_id") != state["training_run_id"]
                or receipt.get("source_sample_fingerprint") != state["sample_fingerprint"]
                or receipt.get("epoch_sample_count") != state["epoch_sample_count"]):
            return False
        source_ordered = destination_ordered = receipt.get("ordered_data_fingerprint")
        if kind == SUPERVISION_PROMPT_REBUILD:
            validate_supervision_prompt_receipt(receipt)
            if (receipt[DATASET_START_GLOBAL_STEP] != state[DATASET_START_GLOBAL_STEP]
                    or receipt["dataset_fingerprint"] != state.get("dataset_fingerprint")
                    or not state[DATASET_START_GLOBAL_STEP] <= receipt["source_global_step"] <= state["global_step"]
                    or receipt["source_sample_cursor"] > state["sample_cursor"]):
                return False
            source_ordered = receipt["source_ordered_data_fingerprint"]
        else:
            body = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
            digest = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"),
                                               allow_nan=False).encode()).hexdigest()
            if receipt.get("receipt_sha256") != digest:
                return False
        source_plan = receipt.get("source_input_plan_fingerprint")
        destination_plan = receipt.get("destination_input_plan_fingerprint")
        if not all(isinstance(value, str) and value
                   for value in (source_ordered, destination_ordered, source_plan, destination_plan)):
            return False
        if (source_ordered, source_plan) in reachable:
            reachable.add((destination_ordered, destination_plan))
    destination = (state.get("ordered_data_fingerprint"), state.get("input_plan_fingerprint"))
    return all(isinstance(value, str) and value for value in destination) and destination in reachable


def validate_data_phase_receipts(
        state: Mapping[str, Any], *, global_step: int, completed_epochs: int,
) -> tuple[dict[str, Any], ...]:
    """Validate the complete chain and bind its terminal stage to saved state.

    Does not authorize a different actual dataset: ordinary resume must still
    compare all of its independently computed destination fingerprints.
    """
    if not isinstance(state, Mapping):
        raise ValueError("data phase state must be a mapping")
    _integer(global_step, "global_step")
    _integer(completed_epochs, "completed_epochs")
    origin = _integer(state.get(DATASET_START_GLOBAL_STEP, 0), DATASET_START_GLOBAL_STEP)
    if origin == 0:
        if DATA_PHASE_RECEIPTS in state or DATA_PHASE_ID in state:
            raise ValueError("data phase receipts/identity require a nonzero explicit dataset origin")
        return ()
    _validate_coordinate(state, global_step=global_step, completed_epochs=completed_epochs)
    if state.get("gradient_window_complete") is not True:
        raise ValueError("data phase state requires a complete gradient window")
    receipts = state.get(DATA_PHASE_RECEIPTS)
    if not isinstance(receipts, (list, tuple)) or not receipts:
        raise ValueError("nonzero dataset origin requires explicit data phase receipts")
    previous = None
    seen_runs: set[str] = set()
    seen_phases: set[str] = set()
    last_source = last_target = None
    for receipt in receipts:
        source, target = _validate_receipt(receipt)
        if previous is None:
            if source[DATASET_START_GLOBAL_STEP] != 0 or source["previous_receipt_sha256"] is not None:
                raise ValueError("data phase chain is missing its initial source")
            seen_runs.add(source["training_run_id"])
        else:
            if source["previous_receipt_sha256"] != previous["receipt_sha256"]:
                raise ValueError("data phase receipt chain hash is broken")
            for name in _BINDING_FIELDS:
                if source[name] != previous["target"][name]:
                    raise ValueError(f"data phase chain source/previous target disagree: {name}")
            if not _input_plan_reaches(source, previous["target"]):
                raise ValueError("data phase chain source ordered data or input plan lacks a valid replan receipt")
            delta = source["global_step"] - previous["target"][DATASET_START_GLOBAL_STEP]
            old_adam = _optimizer_origin(previous)
            if receipt["version"] in (2,3) and source["optimizer_origin_global_step"] >= previous["target"][DATASET_START_GLOBAL_STEP]:
                delta = source["global_step"] - source["optimizer_origin_global_step"]
                old_adam = source["optimizer_origin_step"]
            if not old_adam <= source["optimizer_step"] <= old_adam + delta:
                raise ValueError("data phase chain has discontinuous Adam progress")
            if previous["version"] in (2,3) and receipt["version"] not in (2,3):
                raise ValueError("data phase chain lost its explicit training mode")
        if target["training_run_id"] in seen_runs or target[DATA_PHASE_ID] in seen_phases:
            raise ValueError("data phase chain reuses a run/phase identity")
        seen_runs.add(target["training_run_id"])
        seen_phases.add(target[DATA_PHASE_ID])
        previous, last_source, last_target = receipt, source, target
    assert last_source is not None and last_target is not None
    for name in _BINDING_FIELDS:
        if state.get(name) != last_target[name] or type(state.get(name)) is not type(last_target[name]):
            raise ValueError(f"data phase state does not match its terminal receipt: {name}")
    if not _input_plan_reaches(state, last_target):
        raise ValueError("data phase state ordered data or input plan lacks a valid replan receipt")
    if previous["version"]==3:
        if (state.get("same_output_data_phase") is not True
                or state.get("checkpoint_dataset_label")!=last_target["checkpoint_dataset_label"]
                or type(state.get("phase_step")) is not int or state["phase_step"]!=global_step-origin):
            raise ValueError("same-output phase step/label does not match its receipt and global origin")
    elif state.get("same_output_data_phase"):
        raise ValueError("same-output data phase marker requires its explicit receipt")
    adam = _integer(state.get("optimizer_step"), "optimizer_step")
    delta = global_step - origin
    adam_origin = _optimizer_origin(previous)
    reset_origin = state.get("optimizer_origin_global_step", 0)
    if type(reset_origin) is not int or not 0 <= reset_origin <= global_step:
        raise ValueError("invalid optimizer global origin")
    if reset_origin >= origin:
        adam_origin = _integer(state.get("optimizer_origin_step", 0), "optimizer_origin_step")
        delta = global_step - reset_origin
    if not adam_origin <= adam <= adam_origin + delta:
        raise ValueError("data phase state lost/restarted its inherited Adam step")
    if adam > global_step:
        raise ValueError("data phase Adam step exceeds the lifetime global step")
    return tuple(json.loads(json.dumps(item, allow_nan=False)) for item in receipts)


def build_data_phase_receipt(
        source: Mapping[str, Any], *, source_manifest_sha256: str,
        target_training_run_id: str, target_phase_id: str,
        target_sample_fingerprint: str, target_ordered_data_fingerprint: str,
        target_input_plan_fingerprint: str, target_epoch_sample_count: int,
        target_dataset_fingerprint: str,
        target_training_mode: str | None = None,
        inherit_optimizer: bool = True,
        same_output_restart_proof: Mapping[str, Any] | None = None,
        target_checkpoint_dataset_label: str | None = None,
) -> dict[str, Any]:
    """Build one new link from a caller-verified, immutable full checkpoint.

    The caller must use an independent output directory unless a verified
    same-output proof is supplied, and actually load the
    original model and optimizer. No files, weights, or source fields change.
    ``target_phase_id`` names the DATA stage, not a B/G schedule phase.
    """
    if not isinstance(source, Mapping):
        raise ValueError("data phase source manifest must be a mapping")
    _sha256(source_manifest_sha256, "source_manifest_sha256")
    if (source.get("format") != "guipilot.production_training_artifact"
            or type(source.get("version")) is not int or source["version"] != 2
            or source.get("artifact_type") not in ("full_step_checkpoint", "full_epoch_checkpoint", "full_production_model")
            or source.get("verified") is not True or source.get("full_weight_coverage") is not True):
        raise ValueError("data phase source must be a verified complete production checkpoint")
    files = source.get("weight_files")
    if (not isinstance(files, list) or "model.safetensors.index.json" not in files
            or "optimizer.safetensors.index.json" not in files):
        raise ValueError("data phase source must declare model and optimizer indexes")
    state = source.get("training_state")
    if (not isinstance(state, Mapping) or state.get("progress_format") != "sample_cursor"
            or type(state.get("progress_version")) is not int or state["progress_version"] != 1
            or state.get("context_budget_kind") != "history_prefix"
            or state.get("optimizer_state_location") != "optimizer.safetensors.index.json"):
        raise ValueError("data phase source lacks the current progress/optimizer protocol")
    _validate_coordinate(state, global_step=source.get("global_step"), completed_epochs=source.get("completed_epochs"))
    inherited = validate_data_phase_receipts(state, global_step=source["global_step"], completed_epochs=source["completed_epochs"])
    source_record = {name: state.get(name) for name in _SOURCE_FIELDS}
    source_record[DATASET_START_GLOBAL_STEP] = state.get(DATASET_START_GLOBAL_STEP, 0)
    source_record[DATA_PHASE_ID] = state.get(DATA_PHASE_ID)
    source_record["previous_receipt_sha256"] = inherited[-1]["receipt_sha256"] if inherited else None
    target = dict(training_run_id=target_training_run_id, data_phase_id=target_phase_id,
                  dataset_start_global_step=source["global_step"], epoch_sample_count=target_epoch_sample_count,
                  dataset_fingerprint=target_dataset_fingerprint,
                  sample_fingerprint=target_sample_fingerprint, ordered_data_fingerprint=target_ordered_data_fingerprint,
                  input_plan_fingerprint=target_input_plan_fingerprint)
    extras = {}
    if type(inherit_optimizer) is not bool:
        raise ValueError("optimizer inheritance must be boolean")
    if target_training_mode is not None:
        old_mode = normalize_training_mode(state.get("training_mode", JOINT))
        new_mode = normalize_training_mode(target_training_mode)
        source_record["training_mode"] = old_mode
        source_record["optimizer_origin_global_step"] = state.get("optimizer_origin_global_step", 0)
        source_record["optimizer_origin_step"] = state.get("optimizer_origin_step", 0)
        source_record["plan_resume_receipts"] = json.loads(json.dumps(state.get("plan_resume_receipts", ()), allow_nan=False))
        target.update(training_mode=new_mode, optimizer_origin_step=state["optimizer_step"] if inherit_optimizer else 0)
        extras["optimizer_policy"] = "inherit_compatible" if inherit_optimizer else "fresh"
    elif not inherit_optimizer:
        raise ValueError("independent optimizer inheritance requires the explicit current start receipt")
    version=2 if target_training_mode is not None else DATA_PHASE_VERSION
    if same_output_restart_proof is not None:
        if target_training_mode is None or target_checkpoint_dataset_label is None:
            raise ValueError("same-output restart needs explicit mode and dataset label")
        proof=validate_same_output_data_phase_proof(dict(same_output_restart_proof),
            source_manifest_sha256=source_manifest_sha256,source_global_step=source["global_step"])
        target.update(same_output_data_phase=True,checkpoint_dataset_label=normalize_checkpoint_dataset_label(target_checkpoint_dataset_label),
                      phase_step=0)
        extras["same_output_restart"]=proof
        version=3
    elif target_checkpoint_dataset_label is not None:
        raise ValueError("dataset checkpoint label requires a same-output restart proof")
    body = dict(format=DATA_PHASE_FORMAT, version=version,
                source_manifest_sha256=source_manifest_sha256, source=source_record, target=target, **extras)
    receipt = {**body, "receipt_sha256": _digest(body)}
    _validate_receipt(receipt)
    initial = dict(target, progress_format="sample_cursor", progress_version=1,
                   sample_cursor=0, current_epoch_step=0, completed_epochs=0,
                   global_step=source["global_step"], optimizer_step=target.get("optimizer_origin_step", state["optimizer_step"]),
                   gradient_window_complete=True, data_phase_receipts=[*inherited, receipt])
    validate_data_phase_receipts(initial, global_step=source["global_step"], completed_epochs=0)
    return json.loads(json.dumps(receipt, allow_nan=False))
