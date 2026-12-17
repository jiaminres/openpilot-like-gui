"""Dataset-stage contract tests runnable with stdlib unittest and no Torch.

Production-checkpoint pure validation functions are extracted from their AST;
the tensor-bearing production module is deliberately never imported here.
"""
from __future__ import annotations

import ast
from collections.abc import Mapping
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest

from guipilot.training.context_resume import checkpoint_context_budget_kind, has_context_budget_fields, HISTORY_PREFIX
from guipilot.training.data_phase import build_data_phase_receipt, validate_data_phase_receipts
from guipilot.training.sample_progress import (
    SampleProgress, has_sample_progress_fields, is_sample_cursor_state, sample_progress_from_state,
)
from guipilot.model_training_mode import JOINT, normalize_training_mode


def _hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _manifest(state=None):
    if state is None:
        state = dict(SampleProgress(_hash("sample-old"), 10, 10, 5, 0).to_state(),
                     training_run_id="source-run", gradient_window_complete=True, optimizer_step=3,
                     optimizer_state_location="optimizer.safetensors.index.json", dataset_fingerprint=_hash("plan-old-B2"),
                     ordered_data_fingerprint=_hash("ordered-old"), input_plan_fingerprint=_hash("input-old"),
                     context_budget_kind="history_prefix", max_history_prefix_tokens=32768,
                     lora_recipe={"head_rank": 32}, supervision_policy="all", history_turn_sample_ratio=1.0)
    return dict(format="guipilot.production_training_artifact", version=2, artifact_type="full_step_checkpoint",
                verified=True, full_weight_coverage=True, weight_files=["model.safetensors.index.json", "optimizer.safetensors.index.json"],
                global_step=state["global_step"], completed_epochs=state["completed_epochs"], training_state=copy.deepcopy(state))


def _switch(source=None, *, run="target-run", phase="dataset-phase-1", suffix="new", count=12):
    source = _manifest() if source is None else source
    receipt = build_data_phase_receipt(source, source_manifest_sha256=_hash("raw source manifest"),
        target_training_run_id=run, target_phase_id=phase, target_sample_fingerprint=_hash(f"sample-{suffix}"),
        target_ordered_data_fingerprint=_hash(f"ordered-{suffix}"), target_input_plan_fingerprint=_hash(f"input-{suffix}"),
        target_epoch_sample_count=count, target_dataset_fingerprint=_hash(f"plan-{suffix}-B2"))
    target = receipt["target"]
    progress = SampleProgress(target["sample_fingerprint"], 0, count, source["global_step"], 0, source["global_step"])
    state = dict(source["training_state"])
    state.update(progress.to_state())
    state.update(target)
    state.update(gradient_window_complete=True, optimizer_step=source["training_state"]["optimizer_step"],
                 data_phase_receipts=[*source["training_state"].get("data_phase_receipts", ()), receipt])
    return source, receipt, state


def _rehash(receipt):
    body = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    receipt["receipt_sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"),
                                                        ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _restore(state):
    return sample_progress_from_state(state, global_step=state["global_step"], completed_epochs=state["completed_epochs"])


class DataPhaseTests(unittest.TestCase):
    def test_old_origin_zero_roundtrip_and_serialization_unchanged(self):
        progress = SampleProgress("old-fixture", 3, 10, 2, 2)
        self.assertEqual(progress.stage_microsteps, 2)
        self.assertNotIn("dataset_start_global_step", progress.to_state())
        self.assertEqual(_restore(progress.to_state()), progress)

    def test_new_stage_keeps_global_and_adam_but_resets_only_local_coordinate(self):
        source, receipt, state = _switch()
        progress = _restore(state)
        self.assertEqual((progress.global_step, progress.stage_microsteps, progress.sample_cursor,
                          progress.current_epoch_step, progress.completed_epochs), (5, 0, 0, 0, 0))
        self.assertEqual(state["optimizer_step"], 3)
        self.assertEqual(receipt["source"]["sample_cursor"], 10)
        self.assertEqual(state["dataset_start_global_step"], source["global_step"])
        self.assertNotEqual(state["training_run_id"], source["training_state"]["training_run_id"])

    def test_new_stage_advance_preserves_origin_and_roundtrip(self):
        _, _, state = _switch()
        progress = _restore(state).advance(3).advance(12)
        self.assertEqual((progress.global_step, progress.dataset_start_global_step, progress.completed_epochs), (7, 5, 1))
        self.assertEqual(progress.stage_microsteps, 2)
        state.update(progress.to_state(), optimizer_step=4)
        self.assertEqual(_restore(state), progress)
        self.assertEqual(progress.advance(14).current_epoch_step, 1)

    def test_nonzero_offset_alone_is_not_a_resume_protocol(self):
        state = dict(SampleProgress(_hash("new"), 0, 12, 5, 0, 5).to_state(), gradient_window_complete=True)
        with self.assertRaisesRegex(ValueError, "receipts"):
            _restore(state)

    def test_partial_phase_fields_cannot_fall_back_to_legacy(self):
        for extra in ({"dataset_start_global_step": 5}, {"data_phase_id": "x"}, {"data_phase_receipts": []}):
            with self.subTest(extra=extra):
                state = dict(_manifest()["training_state"], **extra)
                self.assertTrue(has_sample_progress_fields(state))
                with self.assertRaises(ValueError):
                    _restore(state)

    def test_offsets_are_strict_integers_within_global_axis(self):
        for offset in (True, -1, 6, "5", 5.0):
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                SampleProgress("new", 0, 12, 5, 0, offset)

    def test_local_coordinate_uses_stage_microsteps_not_old_lifetime(self):
        for cursor, current, step in ((1, 1, 5), (0, 0, 6), (12, 0, 5), (1, 2, 6)):
            with self.subTest(cursor=cursor, current=current, step=step), self.assertRaises(ValueError):
                SampleProgress("new", cursor, 12, step, current, 5)

    def test_builder_does_not_mutate_source_or_its_inherited_receipts(self):
        source = _manifest()
        before = copy.deepcopy(source)
        _, _, state = _switch(source)
        state["data_phase_receipts"][0]["source"]["sample_cursor"] = 999
        self.assertEqual(source, before)

    def test_invalid_source_is_rejected(self):
        for key, value in (("verified", False), ("verified", 1), ("full_weight_coverage", False),
                           ("version", True), ("artifact_type", "adapter_only"), ("weight_files", [])):
            with self.subTest(key=key, value=value):
                source = _manifest()
                source[key] = value
                with self.assertRaises(ValueError):
                    _switch(source)

    def test_invalid_source_progress_optimizer_and_fingerprints_rejected(self):
        for key, value in (("gradient_window_complete", False), ("gradient_window_complete", 1),
                           ("optimizer_step", True), ("optimizer_step", 6),
                           ("optimizer_state_location", "other.json"), ("context_budget_kind", "total_context"),
                           ("sample_fingerprint", "short"), ("ordered_data_fingerprint", "A" * 64),
                           ("global_step", 4), ("completed_epochs", 0), ("epoch_sample_count", True)):
            with self.subTest(key=key, value=value):
                source = _manifest()
                source["training_state"][key] = value
                with self.assertRaises(ValueError):
                    _switch(source)

    def test_builder_requires_new_run_and_different_data_identity(self):
        with self.assertRaisesRegex(ValueError, "new training run"):
            _switch(run="source-run")
        with self.assertRaisesRegex(ValueError, "did not change"):
            _switch(suffix="old", count=10)

    def test_invalid_target_types_rejected(self):
        for run, phase, count in (("", "p", 12), (True, "p", 12), ("r", "", 12), ("r", "p", True), ("r", "p", 0)):
            with self.subTest(run=run, phase=phase, count=count), self.assertRaises(ValueError):
                _switch(run=run, phase=phase, count=count)

    def test_raw_receipt_tampering_is_detected(self):
        _, _, state = _switch()
        state["data_phase_receipts"][0]["source"]["optimizer_step"] += 1
        with self.assertRaisesRegex(ValueError, "integrity hash"):
            _restore(state)

    def test_target_state_is_bound_to_each_stable_identity_field(self):
        _, _, initial = _switch()
        for key, value in (("training_run_id", "other-run"), ("data_phase_id", "other-stage"),
                           ("dataset_start_global_step", 4), ("sample_fingerprint", _hash("other")),
                           ("ordered_data_fingerprint", _hash("other")), ("input_plan_fingerprint", _hash("other")),
                           ("epoch_sample_count", 13)):
            with self.subTest(key=key):
                state = copy.deepcopy(initial)
                state[key] = value
                with self.assertRaises(ValueError):
                    _restore(state)

    def test_no_adam_reset_or_update_without_microsteps(self):
        _, _, initial = _switch()
        for adam in (0, 2, 4, True):
            with self.subTest(adam=adam):
                state = dict(initial, optimizer_step=adam)
                with self.assertRaises(ValueError):
                    _restore(state)

    def test_adam_update_range_tracks_only_new_stage_steps(self):
        _, _, state = _switch()
        state.update(_restore(state).advance(2).to_state())
        for adam in (3, 4):
            self.assertEqual(_restore(dict(state, optimizer_step=adam)).global_step, 6)
        with self.assertRaises(ValueError):
            _restore(dict(state, optimizer_step=5))

    def test_incomplete_destination_gradient_window_rejected(self):
        _, _, state = _switch()
        for flag in (False, 1, None):
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                _restore(dict(state, gradient_window_complete=flag))

    def test_rehashed_semantic_corruption_rejected(self):
        _, _, initial = _switch()
        for section, key, value in (("source", "gradient_window_complete", False),
                                    ("source", "global_step", True), ("source", "optimizer_step", 6),
                                    ("source", "previous_receipt_sha256", "a" * 64),
                                    ("source", "data_phase_id", "invented"),
                                    ("target", "dataset_start_global_step", 4),
                                    ("target", "training_run_id", "source-run"),
                                    ("target", "epoch_sample_count", True),
                                    ("target", "sample_fingerprint", "bad")):
            with self.subTest(section=section, key=key):
                state = copy.deepcopy(initial)
                receipt = state["data_phase_receipts"][0]
                receipt[section][key] = value
                _rehash(receipt)
                with self.assertRaises(ValueError):
                    _restore(state)

    def test_receipt_unknown_missing_fields_and_hash_shapes_rejected(self):
        _, _, initial = _switch()
        for change in ("missing", "unknown", "hash", "manifest_hash", "version_bool"):
            with self.subTest(change=change):
                state = copy.deepcopy(initial)
                receipt = state["data_phase_receipts"][0]
                if change == "missing":
                    del receipt["source"]
                elif change == "unknown":
                    receipt["extra"] = True
                elif change == "hash":
                    receipt["receipt_sha256"] = "g" * 64
                elif change == "manifest_hash":
                    receipt["source_manifest_sha256"] = "BAD"
                    _rehash(receipt)
                else:
                    receipt["version"] = True
                    _rehash(receipt)
                with self.assertRaises(ValueError):
                    _restore(state)

    def test_multi_stage_chain_roundtrip_and_no_source_change(self):
        _, _, first = _switch()
        first.update(_restore(first).advance(12).to_state(), optimizer_step=4)
        source = _manifest(first)
        before = copy.deepcopy(source)
        _, receipt, second = _switch(source, run="third-run", phase="dataset-phase-2", suffix="third")
        self.assertEqual(source, before)
        self.assertEqual((second["global_step"], second["sample_cursor"], second["optimizer_step"]), (6, 0, 4))
        self.assertEqual(len(second["data_phase_receipts"]), 2)
        self.assertEqual(receipt["source"]["previous_receipt_sha256"], first["data_phase_receipts"][-1]["receipt_sha256"])
        self.assertEqual(_restore(second).stage_microsteps, 0)

    def test_chain_truncation_reordering_and_duplicates_rejected(self):
        _, _, first = _switch()
        first.update(_restore(first).advance(12).to_state(), optimizer_step=4)
        _, _, second = _switch(_manifest(first), run="third-run", phase="dataset-phase-2", suffix="third")
        chain = second["data_phase_receipts"]
        for broken in ([chain[1]], list(reversed(chain)), [chain[0], chain[0]], [*chain, chain[1]]):
            with self.subTest(length=len(broken)), self.assertRaises(ValueError):
                _restore(dict(second, data_phase_receipts=broken))

    def test_chain_cannot_reuse_an_earlier_run_or_data_phase_id(self):
        _, _, first = _switch()
        for run, phase in (("source-run", "p2"), ("third-run", "dataset-phase-1")):
            with self.subTest(run=run, phase=phase), self.assertRaises(ValueError):
                _switch(_manifest(first), run=run, phase=phase, suffix="third")

    def test_batch_or_schedule_changes_do_not_change_data_phase_identity(self):
        _, _, state = _switch()
        changed = dict(state, dataset_fingerprint=_hash("plan-new-B20"),
                       training_phase={"phase_id": "different-schedule"}, micro_batch_size=20,
                       gradient_accumulation_steps=3)
        self.assertEqual(_restore(changed), _restore(state))
        # B-dependent source-plan hash may differ from the preceding initial snapshot.
        _switch(_manifest(changed), run="third-run", phase="dataset-phase-2", suffix="third")

    def test_validator_returns_detached_receipt_values(self):
        _, _, state = _switch()
        validated = validate_data_phase_receipts(state, global_step=5, completed_epochs=0)
        validated[0]["source"]["sample_cursor"] = 987
        self.assertEqual(state["data_phase_receipts"][0]["source"]["sample_cursor"], 10)


class ProductionDataPhasePureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "guipilot/training/production_checkpoint.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                       and node.name in ("checkpoint_supervision_scope", "checkpoint_loss_objective", "checkpoint_action_protocol", "checkpoint_training_mode", "_validate_training_state",
                                         "checkpoint_run_identity", "same_checkpoint_trajectory")]
        cls.namespace = dict(Any=object, Mapping=Mapping, ProductionCheckpointMetadata=SimpleNamespace,
            has_context_budget_fields=has_context_budget_fields, checkpoint_context_budget_kind=checkpoint_context_budget_kind,
            has_sample_progress_fields=has_sample_progress_fields, is_sample_cursor_state=is_sample_cursor_state,
            sample_progress_from_state=sample_progress_from_state, HISTORY_PREFIX=HISTORY_PREFIX, json=json,
            JOINT=JOINT, normalize_training_mode=normalize_training_mode)
        cls.namespace["plan_receipt_proves_source"] = lambda *args: True
        # These pure fixtures represent legacy independent-output V1/V2
        # transitions, never an authenticated same-output filesystem proof.
        cls.namespace["data_phase_receipt_proves_source"] = lambda *args: False
        exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), cls.namespace)

    def test_manifest_training_validation_rejects_origin_without_receipts(self):
        _, _, state = _switch()
        validate = self.namespace["_validate_training_state"]
        validate(state, context="test")
        del state["data_phase_receipts"]
        with self.assertRaises(ValueError):
            validate(state, context="test")

    def test_manifest_validation_keeps_lifetime_adam_limit(self):
        _, _, state = _switch()
        state["optimizer_step"] = state["global_step"] + 1
        with self.assertRaises(ValueError):
            self.namespace["_validate_training_state"](state, context="test")

    def test_extracted_manifest_validator_also_runs_actual_inverse_profile_checks(self):
        from guipilot.training.token_loss_policy import TokenLossPolicy
        _, _, state = _switch()
        policy = TokenLossPolicy.from_counts({3: 10, 9: 2},
            ordered_data_fingerprint=state["ordered_data_fingerprint"], train_start_tokens=False)
        state.update(train_start_tokens=False, loss_weighting="inverse_frequency", loss_objective=policy.to_dict())
        validate = self.namespace["_validate_training_state"]
        validate(state, context="test")
        state["loss_objective"]["checksum"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "checksum"):
            validate(state, context="test")

    def test_trajectory_identity_is_new_and_stable_across_only_B_G_changes(self):
        source, _, state = _switch()
        identity = self.namespace["checkpoint_run_identity"]
        def metadata(value):
            return SimpleNamespace(training_state=value, completed_epochs=value["completed_epochs"], global_step=value["global_step"])
        first = identity(metadata(state))
        self.assertIsNotNone(first)
        self.assertNotEqual(first, identity(metadata(source["training_state"])))
        changed = dict(state, dataset_fingerprint=_hash("B20"), micro_batch_size=20, gradient_accumulation_steps=3)
        self.assertEqual(first, identity(metadata(changed)))
        broken = dict(state, dataset_start_global_step=4)
        self.assertIsNone(identity(metadata(broken)))

    def test_dataset_ancestry_is_not_same_trajectory_pruning_permission(self):
        source, _, state = _switch()
        def metadata(value):
            return SimpleNamespace(training_state=value, completed_epochs=value["completed_epochs"], global_step=value["global_step"])
        same = self.namespace["same_checkpoint_trajectory"]
        # Even a legacy-plan proof cannot collapse two data-stage identities.
        self.assertFalse(same(metadata(source["training_state"]), metadata(state)))
        self.assertFalse(same(metadata(state), metadata(source["training_state"])))
        self.assertTrue(same(metadata(state), metadata(dict(state, micro_batch_size=20))))

    def test_no_tensor_libraries_were_imported(self):
        # Keep this valid in the eventual full pytest process, which legitimately
        # imports Torch for unrelated tests. Audit these modules in isolation.
        code = ("import sys; import guipilot.training.sample_progress; import guipilot.training.data_phase; "
                "assert not {'torch','fla','safetensors','cupy'}.intersection(n.split('.')[0] for n in sys.modules); "
                "assert not any(n=='guipilot.models' or n.startswith('guipilot.models.') for n in sys.modules)")
        result = subprocess.run([sys.executable, "-S", "-c", code],
                                cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
