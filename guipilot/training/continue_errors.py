"""Tensor-free, narrow worker-to-client protocol for changed Continue samples."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
from pathlib import Path
from typing import Any

CONTINUE_DATASET_MISMATCH_PREFIX = "GUIPILOT_CONTINUE_DATASET_MISMATCH "
_FORMAT = "guipilot.continue_dataset_mismatch"
_FIELDS = frozenset(("sample_fingerprint", "epoch_sample_count", "dataset_fingerprint"))


def training_request_fingerprint(argv: Sequence[str]) -> str:
    if isinstance(argv,(str,bytes)) or any(not isinstance(item,str) for item in argv):
        raise ValueError("training request must be the exact ordered CLI argument strings")
    return hashlib.sha256(json.dumps(list(argv),ensure_ascii=False,separators=(",", ":")).encode()).hexdigest()


def _sha256(value: Any) -> bool:
    return isinstance(value,str) and len(value)==64 and all(char in '0123456789abcdef' for char in value)


class ContinueDatasetMismatch(RuntimeError):
    """Only a valid dataset's stable physical decisions differ from its saved source."""
    def __init__(self, *, source_checkpoint: str | Path, source_manifest_sha256: str,
                 mismatches: Mapping[str, Any]):
        self.source_checkpoint=str(Path(source_checkpoint).resolve())
        self.source_manifest_sha256=source_manifest_sha256
        self.mismatches=dict(mismatches)
        super().__init__("继续训练的样本集与最后完整检查点不一致；未开始训练、未重置样本进度。")

    def marker_line(self, *, output_dir: str | Path, supervision_scope: str, request_sha256: str) -> str:
        payload=dict(format=_FORMAT,version=1,code="physical_samples_changed",
            source_checkpoint=self.source_checkpoint,source_manifest_sha256=self.source_manifest_sha256,
            output_dir=str(Path(output_dir).resolve()),supervision_scope=supervision_scope,
            request_sha256=request_sha256,mismatches=self.mismatches)
        line=CONTINUE_DATASET_MISMATCH_PREFIX+json.dumps(payload,ensure_ascii=False,separators=(",", ":"))
        if parse_continue_dataset_mismatch(line) is None:
            raise ValueError("invalid structured Continue dataset mismatch")
        return line


def parse_continue_dataset_mismatch(line: str) -> dict[str, Any] | None:
    if not isinstance(line,str) or not line.startswith(CONTINUE_DATASET_MISMATCH_PREFIX):
        return None
    try:
        value=json.loads(line[len(CONTINUE_DATASET_MISMATCH_PREFIX):])
    except (ValueError,TypeError):
        return None
    fields={"format","version","code","source_checkpoint","source_manifest_sha256","output_dir",
            "supervision_scope","request_sha256","mismatches"}
    if (not isinstance(value,dict) or set(value)!=fields or value["format"]!=_FORMAT
            or type(value["version"]) is not int or value["version"]!=1
            or value["code"]!="physical_samples_changed"
            or not _sha256(value["source_manifest_sha256"]) or not _sha256(value["request_sha256"])
            or not isinstance(value["source_checkpoint"],str) or not value["source_checkpoint"]
            or not isinstance(value["output_dir"],str) or not value["output_dir"]):
        return None
    from guipilot.supervision_scope import normalize_supervision_scope
    try:
        normalize_supervision_scope(value["supervision_scope"])
    except ValueError:
        return None
    mismatches=value["mismatches"]
    if not isinstance(mismatches,dict) or not mismatches or not set(mismatches)<=_FIELDS:
        return None
    for name,pair in mismatches.items():
        if not isinstance(pair,dict) or set(pair)!={"saved","current"} or pair["saved"]==pair["current"]:
            return None
        if name=="epoch_sample_count":
            if any(type(item) is not int or item<=0 for item in pair.values()):
                return None
        elif any(not _sha256(item) for item in pair.values()):
            return None
    return value
