"""Integration of real input edges, pair vocabulary and both training masks."""

import json

import pytest

from guipilot.action_representation import NATIVE_TEXT_V1
from guipilot.data import session_training as training
from guipilot.model_training_mode import JOINT
from guipilot.sample_contract import current_sample_contract, validate_sample_contract
from guipilot.supervision_scope import MOUSE_COORDINATES_ONLY
from guipilot.window_actions import WINDOW_END_ID, decode_window_actions
from guipilot.window_samples import build_window_samples, executed_between_observations
from tests.test_session_training import DeterministicTextTokenizer, _write_session


def _build(root, ms, monkeypatch):
    # No downloaded tokenizer needed to test the data plumbing; the real vocabulary
    # and IDs are independently checked against the actual tokenizer at launch.
    monkeypatch.setattr(
        "guipilot.window_actions.validate_window_tokenizer", lambda _: 7193
    )
    config = training.SessionTrainingBuildConfig(
        prediction_window_ms=ms,
        training_mode=JOINT,
        action_representation=NATIVE_TEXT_V1,
    )
    return training.build_session_training_samples(
        [root], tokenizer=DeterministicTextTokenizer(), config=config
    )


def test_window_training_protocol_contract_is_explicit():
    contract = current_sample_contract(JOINT, 500)
    assert validate_sample_contract(contract) == contract
    assert (
        contract["prediction_lead_ms"] == 320
        and contract["prediction_window_ms"] == 500
    )
    assert "prediction_window_ms" not in current_sample_contract(JOINT)
    for k, v in (
        ("prediction_window_ms", 300),
        ("prediction_lead_ms", 250),
        ("action_codec", "legacy"),
    ):
        with pytest.raises(ValueError):
            validate_sample_contract({**contract, k: v})
    with pytest.raises(ValueError):
        training.SessionTrainingBuildConfig(prediction_window_ms=500)


@pytest.mark.parametrize("ms", [500, 750, 1000])
def test_window_client_cli_and_prompt_are_in_sync(tmp_path, ms):
    from guipilot.recorder.training_ui import NATIVE_SUPERVISION_LABELS
    from guipilot.supervision_scope import INCLUDE_START_TOKENS
    from guipilot.training import cli
    from tests.test_training_start_tokens_client import Value, form

    page = form(tmp_path, tmp_path / "fixture-model")
    page.training_action_representation = NATIVE_TEXT_V1
    page.training_supervision_scope_label = Value(
        NATIVE_SUPERVISION_LABELS[INCLUDE_START_TOKENS]
    )
    page.training_prediction_window_ms = Value(str(ms))
    from guipilot.recorder.training_ui import FROZEN_COMPUTE_LABELS
    page.training_frozen_compute = Value(FROZEN_COMPUTE_LABELS["mxfp8"])
    page._on_training_start_tokens_changed()
    argv = page._training_command()
    assert argv[argv.index("--prediction-window-ms") + 1] == str(ms)
    assert argv[argv.index("--frozen-compute") + 1] == "mxfp8"
    parser = cli.build_arg_parser()
    base = [
        "--session-dir",
        str(tmp_path),
        "--model-path",
        str(tmp_path / "model"),
        "--output-dir",
        str(tmp_path / "out"),
        "--action-representation",
        NATIVE_TEXT_V1,
        "--dry-run",
    ]
    assert cli.config_from_args(parser.parse_args(base)).prediction_window_ms == 500
    cfg = cli.config_from_args(
        parser.parse_args(base + ["--prediction-window-ms", str(ms)])
    )
    assert cfg.prediction_window_ms == ms
    p = cli._resolve_training_action_protocol(
        None,
        start_new_data_phase=False,
        action_representation=cfg.action_representation,
        prediction_window_ms=ms,
    )
    assert f"{ms}毫秒" in p.text and "320毫秒" in p.text
    assert "<|gui_action_step_begin|>" not in p.text


@pytest.mark.parametrize("ms", [500, 750, 1000])
def test_window_samples_align_review_history_masks_and_token_clock(
    tmp_path, monkeypatch, ms
):
    root = _write_session(tmp_path / "material", steps=35)
    rows = build_window_samples(
        training.load_recording_session(root), root, window_ms=ms
    )
    plan = _build(root, ms, monkeypatch)
    rows = tuple(row for row in rows if row.loss_enabled)
    assert len(plan) == len(rows) >= 2
    assert plan[0].history_frame_count == 0 and plan[1].history_frame_count == 1
    assert training.inspect_session_training_sequence(
        [root], prediction_window_ms=ms
    ).included_turn_count == len(plan)
    for sample, row in zip(plan, rows, strict=True):
        assert sample.turn.window_id == row.window_id
        assert (
            row.target_ids == sample.target_ids
            and sample.target_ids[-1] == WINDOW_END_ID
        )
        tokenizer = DeterministicTextTokenizer()
        assert sample.current_suffix_ids == (
            training.tool_response_message_ids(tokenizer, training.current_observation_content_ids(
                sample.turn.current_image_token_count))
            + training.message_start_ids(tokenizer, "assistant") + row.prefix_ids)
        assert row.prefix_ids == sample.turn.assistant_prefix_ids
        assert WINDOW_END_ID not in row.prefix_ids
        assert 113165 not in sample.current_suffix_ids
        assert sample.turn.decision_start_us - row.observation_us == row.actual_lead_us
        assert row.actual_lead_us == 320000 or row.warmup
        assert sample.turn.decision_end_us == row.target_end_us
        assert sample.turn.dt_ms == row.duration_ms
        assert decode_window_actions(
            sample.target_ids, window_ms=ms, initial_state=row.initial_state
        )
        assert training.session_training_target_labels(sample) == sample.target_ids
        coords = training.session_training_target_labels(
            sample, supervision_scope=MOUSE_COORDINATES_ONLY
        )
        assert tuple(id != -100 for id in coords) == row.coordinate_mask
    assert any(plan[0].coordinate_target_positions)
    history = training.history_context_token_ids(plan[1].history_state)
    executed = executed_between_observations(rows[0], rows[1])
    assert executed == plan[0].turn.executed_history_ids
    assert plan[0].target_ids == rows[0].target_ids
    ending = executed + (WINDOW_END_ID,) + tuple(DeterministicTextTokenizer().encode("\n"))
    assert history[-len(ending) :] == ending
    cycler = training.SessionTrainingBatchCycler.from_samples(
        plan,
        max_history_prefix_tokens=32768,
        micro_batch_size=2,
        action_protocol=plan.config.action_protocol,
        training_mode=JOINT,
    )
    assert cycler.sample_contract == current_sample_contract(JOINT, ms)
    batch = cycler.batch_for_step()
    assert int((batch.labels != -100).sum()) == sum(
        map(lambda item: len(item.target_ids), plan[:2])
    )
    assert int(batch.history_memory_mask.sum()) == 1
    for i, sample in enumerate(plan[:2]):
        split = batch.context_lengths[i]
        prefix = sample.turn.assistant_prefix_ids
        assert batch.input_ids[i, split-len(prefix):split].tolist() == list(prefix)
        assert (batch.labels[i, :split] == -100).all()
        assert batch.labels[i, split] == sample.target_ids[0]
        assert batch.labels[i, split+len(sample.target_ids)-1] == WINDOW_END_ID


def test_excluded_window_breaks_context_and_timing_changes_identity(
    tmp_path, monkeypatch
):
    root = _write_session(tmp_path / "source", steps=35)
    before = _build(root, 500, monkeypatch)
    session = training.load_recording_session(root)
    session["window_annotations"] = {before[1].turn.window_id: {"mode": "exclude"}}
    (root / "session.json").write_text(json.dumps(session), encoding="utf8")
    after = _build(root, 500, monkeypatch)
    assert after[1].turn.window_id == before[2].turn.window_id
    assert (
        after[1].history_frame_count == 0
        and after[1].continuous_segment_id != after[0].continuous_segment_id
    )
    other = _build(root, 750, monkeypatch)
    assert (
        before[0].ordered_data_fingerprint
        != after[0].ordered_data_fingerprint
        != other[0].ordered_data_fingerprint
    )


@pytest.mark.parametrize("held_ms", [3000, 5000])
@pytest.mark.parametrize("ms", [500, 750, 1000])
def test_long_walk_only_trains_down_and_release(tmp_path, monkeypatch, ms, held_ms):
    import numpy as np
    from tests.canonical_recording_helpers import EventfulTestSessionWriter
    from guipilot.capture import GuiInputSnapshot

    root = tmp_path / "walk"
    with EventfulTestSessionWriter(
        root, system_prompt="游戏助手", capture_width=16, capture_height=8,
        capture_region=dict(left=0,top=0,width=16,height=8), overwrite=True,
    ) as writer:
        writer.start_task("保持向左直到松开")
        for timestamp in [0, 500, *range(1000, 500 + held_ms, 500), 500+held_ms, 800+held_ms]:
            writer.write_step(
                np.zeros((8,16,3), dtype=np.uint8),
                input_snapshot=GuiInputSnapshot(timestamp_s=timestamp/1000, cursor_x=5, cursor_y=5,
                    keys_down=("KEY_LEFT",) if 500 <= timestamp < 500+held_ms else ()),
                timestamp_ms=timestamp)
        writer.finish_task(status="achieved")
    plan=_build(root,ms,monkeypatch)
    assert len(plan)==2
    down, up = plan
    assert down.turn.dt_ms==held_ms
    assert len(down.target_ids)==3  # Left + duration + EOS
    assert up.history_frame_count==1
    for sample,kind in [(down,"key_down"),(up,"key_up")]:
        groups=decode_window_actions(sample.target_ids,initial_state=sample.turn.current_input_state)
        assert [(e.kind,e.value) for g in groups for e in g.events]==[(kind,"LEFT")]
    assert sum(group.duration_ms for group in decode_window_actions(down.target_ids))==held_ms
