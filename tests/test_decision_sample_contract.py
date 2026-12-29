"""Causal post-action decisions; pixels never stand in for missing observations."""
import json

import numpy as np
import pytest

from guipilot.actions.parser import parse_gui_action_tokens
from guipilot.capture import GuiInputSnapshot, RecordingSessionWriter, load_recording_session
from guipilot.data.recording_session import input_state_target_action_token_ids, iter_recording_session_action_records
from guipilot.data.session_training import (
    HistoryContextEntry, HistoryContextEntryKind, SessionTrainingBuildConfig,
    build_session_training_cycler, build_session_training_samples, history_context_entries,
    inspect_session_training_sequence, load_turns, select_retained_history_entries,
)
from guipilot.models.gui_tokens import QWEN_IM_START_TOKEN_ID
from guipilot.sample_contract import current_sample_contract, validate_sample_contract


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [1000 + ord(c) for c in text]


def timeline(path, frames, events):
    """Rows: (ms, keys, buttons, x, y, wheel_y); separate real clocks."""
    def snapshot(row):
        ms, keys, buttons, x, y, wheel = row
        return GuiInputSnapshot(timestamp_s=ms/1000, keys_down=keys,
                                mouse_buttons_down=buttons, cursor_x=x, cursor_y=y, wheel_delta_y=wheel)
    with RecordingSessionWriter(path, system_prompt="desktop helper", capture_width=16, capture_height=8,
                                overwrite=True) as writer:
        writer.start_task("task A")
        for index, row in enumerate(frames):
            writer.write_step(np.full((8, 16, 3), index, dtype=np.uint8),
                              timestamp_ms=row[0], input_snapshot=snapshot(row))
        for row in events:
            writer.write_input_event(timestamp_ms=row[0], timestamp_us=row[0]*1000,
                                     event_type="fixture_input", input_snapshot=snapshot(row))
        writer.finish_task(status="achieved")
    return path


def row(ms, keys=(), buttons=(), x=0, y=0, wheel=0):
    return ms, keys, buttons, x, y, wheel


def config(**kwargs):
    return SessionTrainingBuildConfig(training_mode='joint', max_history_prefix_tokens=4096,
                                     history_frame_height=8, history_frame_width=16, **kwargs)


@pytest.fixture
def held_recording(tmp_path):
    return timeline(tmp_path/'held',
        [row(0), row(20, ('KEY_A',)), row(50, ('KEY_A',)), row(80, ('KEY_A',)),
         row(120), row(180), row(220, ('KEY_B',)), row(260, ('KEY_B',))],
        [row(10, ('KEY_A',)), row(100), row(200, ('KEY_B',))])


def test_fixed_contract_rejects_missing_unknown_and_bool_version():
    expected = current_sample_contract()
    assert validate_sample_contract(expected) == expected
    assert current_sample_contract() is not expected
    for bad in (None, {}, {**expected, 'version': True}, {**expected, 'extra': 1},
                {**expected, 'action_dt_semantics': 'pre_action_wait'}):
        with pytest.raises(ValueError, match='sample_contract'):
            validate_sample_contract(bad)
    assert expected['version'] == 3
    assert expected['training_mode'] == 'action_only'
    assert expected['history_visual_encoding'] == 'none_text_history_only'
    old = {key: value for key,value in expected.items() if key != 'history_visual_encoding'}
    old['version'] = 1
    with pytest.raises(ValueError, match='sample_contract'):
        validate_sample_contract(old)


@pytest.mark.parametrize('old_argument', ['supervision_policy', 'history_turn_sample_ratio'])
def test_removed_sample_switches_are_not_silent_compatibility_aliases(old_argument):
    with pytest.raises(TypeError):
        SessionTrainingBuildConfig(**{old_argument: 'all' if old_argument == 'supervision_policy' else 1.0})


def test_hold_frames_are_not_samples_and_release_is_not_moved_into_press(held_recording):
    turns, bounds = load_turns((held_recording,))
    assert len(turns) == 3 and bounds[0].step_count == 8
    assert bounds[0].omitted_event_count == 0
    assert [t.source_step for t in turns] == [0, 3, 5]
    assert [t.target_step for t in turns] == [3, 5, 7]
    plans = [parse_gui_action_tokens(t.action_token_ids).steps for t in turns]
    assert [len(p) for p in plans] == [1, 1, 1]
    assert plans[0][0].key_down_ids == (0,)  # A applies now, then holds 90ms -> 100 bucket
    assert plans[0][0].dt_ms == 100
    assert plans[1][0].key_down_ids == () and plans[1][0].dt_ms == 100
    assert turns[0].source_event_gap_us == 10000  # honest image alignment, not a fake 5ms
    assert turns[0].decision_end_us == 100000
    assert turns[-1].decision_end_us == 260000


def test_completed_pair_enters_only_next_prediction_not_its_own_input(held_recording):
    samples = build_session_training_samples((held_recording,), tokenizer=Tokenizer(), config=config())
    assert [s.history_frame_count for s in samples] == [0, 1, 2]
    first_history = [e for e in history_context_entries(samples[1].history_state) if e.frame_pair]
    assert first_history[0].frame_pair == ('frames/frame_000000.png', 'frames/frame_000003.png')
    assert first_history[0].frame_index == 0
    assert first_history[0].frame_pair[1] == samples[1].current_image_path
    assert samples[0].history_frame_count == 0  # frame3 is not supplied early to sample0
    assert all('frame_000002' not in p for e in first_history for p in e.frame_pair)


def test_pointer_path_uses_intermediate_edge_pictures_in_raw_review(tmp_path):
    path = timeline(tmp_path/'drag',
        [row(0), row(20, ('KEY_A',), ('MOUSE_LEFT',), 1, 1),
         row(70, ('KEY_A',), ('MOUSE_LEFT',), 2, 1),
         row(120, ('KEY_A',), ('MOUSE_LEFT',), 2, 2),
         row(150, ('KEY_A',), ('MOUSE_LEFT',), 2, 2), row(170), row(220)],
        [row(10, ('KEY_A',), ('MOUSE_LEFT',), 1, 1),
         row(60, ('KEY_A',), ('MOUSE_LEFT',), 2, 1),
         row(110, ('KEY_A',), ('MOUSE_LEFT',), 2, 2), row(160)])
    turns, _ = load_turns((path,))
    assert len(turns) == 4 and [t.raw_input_event_count for t in turns] == [1, 1, 1, 1]
    plan = [step for t in turns[:3] for step in parse_gui_action_tokens(t.action_token_ids).steps]
    assert len(plan) == 3 and [s.dt_ms for s in plan] == [50, 50, 50]
    assert all(s.key_down_ids == (0,) and s.mouse_buttons_down == ('left',) for s in plan)
    assert plan[0].abs_x_bin < plan[1].abs_x_bin == plan[2].abs_x_bin
    assert plan[0].abs_y_bin == plan[1].abs_y_bin < plan[2].abs_y_bin
    samples = build_session_training_samples((path,), tokenizer=Tokenizer(), config=config())
    assert len(samples) == 4 and samples[1].history_frame_count == 1
    pair = next(e.frame_pair for e in history_context_entries(samples[1].history_state) if e.frame_pair)
    assert pair == ('frames/frame_000000.png', 'frames/frame_000001.png')


def test_transient_press_release_without_picture_remains_multiple_steps(tmp_path):
    path = timeline(tmp_path/'burst', [row(0), row(30), row(80, ('KEY_B',))],
                    [row(10, ('KEY_A',)), row(15), row(50, ('KEY_B',))])
    turns, bounds = load_turns((path,))
    assert len(turns) == 2 and bounds[0].omitted_event_count == 0
    plan = parse_gui_action_tokens(turns[0].action_token_ids).steps
    assert [s.key_down_ids for s in plan] == [(0,), ()]
    assert turns[0].raw_input_event_indices == (0, 1)
    assert turns[0].source_step == 0 and turns[0].target_step == 1


def test_no_future_terminal_image_is_invented_for_unobserved_input(tmp_path):
    path = timeline(tmp_path/'tail', [row(0), row(20)], [row(30, ('KEY_A',))])
    turns, bounds = load_turns((path,))
    assert turns == () and bounds[0].omitted_event_count == 1
    with pytest.raises(ValueError, match='no closed causal'):
        build_session_training_samples((path,), tokenizer=Tokenizer(), config=config())


def test_source_picture_with_post_event_input_sample_is_not_a_pre_event_input(tmp_path):
    path = timeline(tmp_path/'future-input-state', [row(0), row(20, ('KEY_A',))], [row(10, ('KEY_A',))])
    steps = [json.loads(line) for line in (path/'steps.jsonl').read_text(encoding='utf-8').splitlines()]
    steps[0]['input_observation'] = dict(strategy='initial_snapshot',
        observation_timestamp_us=0, capture_ended_us=0,
        input_sample_timestamp_us=15000, input_sample_timestamp_ms=15)
    (path/'steps.jsonl').write_text(''.join(json.dumps(step)+'\n' for step in steps), encoding='utf-8')
    turns, boundaries = load_turns((path,))
    assert turns == () and boundaries[0].omitted_event_count == 1


def test_late_state_sample_cannot_forge_a_post_action_result_picture(tmp_path):
    path = timeline(tmp_path/'future-state-not-result', [row(0), row(20)], [row(15, ('KEY_A',))])
    steps = [json.loads(line) for line in (path/'steps.jsonl').read_text(encoding='utf-8').splitlines()]
    steps[1]['input_observation'] = dict(strategy='terminal_snapshot',
        observation_timestamp_us=20000, capture_ended_us=10000,
        input_sample_timestamp_us=20000, input_sample_timestamp_ms=20)
    (path/'steps.jsonl').write_text(''.join(json.dumps(step)+'\n' for step in steps), encoding='utf-8')
    turns, boundaries = load_turns((path,))
    assert turns == () and boundaries[0].omitted_event_count == 1


def test_periodic_or_late_observations_alone_are_not_decisions(tmp_path):
    path = timeline(tmp_path/'idle', [row(0), row(20), row(100), row(200)], [])
    assert load_turns((path,))[0] == ()


def test_explicit_empty_intention_is_a_real_semantic_hold_boundary(tmp_path):
    path = timeline(tmp_path/'semantic-idle', [row(0), row(20), row(100), row(200)], [])
    payload = load_recording_session(path)
    payload['frame_intent_overrides'] = {'1': {'mode': 'empty'}}
    (path/'session.json').write_text(json.dumps(payload), encoding='utf-8')
    turns, _ = load_turns((path,))
    assert len(turns) == 1 and turns[0].source_step == 1 and turns[0].target_step == 3
    assert turns[0].explicit_no_input and turns[0].assistant_intent_text == ''
    assert turns[0].decision_start_us == 20000 and turns[0].decision_end_us == 200000


def test_equal_hold_events_extend_previous_command_before_quantization(tmp_path):
    path = timeline(tmp_path/'repeated-hold', [row(0), row(40, ('KEY_A',)), row(80, ('KEY_A',)), row(120)],
                    [row(10, ('KEY_A',)), row(20, ('KEY_A',)), row(100)])
    turn = load_turns((path,))[0][0]
    steps = parse_gui_action_tokens(turn.action_token_ids).steps
    assert turn.raw_input_event_count == 2
    assert len(steps) == 1 and steps[0].key_down_ids == (0,) and steps[0].dt_ms == 100


def test_opposite_wheel_impulses_are_not_summed_away(tmp_path):
    path = timeline(tmp_path/'opposite-wheel', [row(0), row(40)], [row(10, wheel=1), row(20, wheel=-1)])
    turns, _ = load_turns((path,))
    assert len(turns) == 1
    assert [s.wheel_y for s in parse_gui_action_tokens(turns[0].action_token_ids).steps] == [1, -1]


def test_focus_loss_starts_an_excluded_response_not_an_included_hold(tmp_path):
    path = timeline(tmp_path/'focus', [row(0), row(20, ('KEY_A',)), row(80, ('KEY_A',)), row(140)],
                    [row(10, ('KEY_A',)), row(100)])
    events = [json.loads(line) for line in (path/'events.jsonl').read_text(encoding='utf-8').splitlines()]
    events[1]['input_state']['focus']['focused'] = False
    (path/'events.jsonl').write_text(''.join(json.dumps(event)+'\n' for event in events), encoding='utf-8')
    turns, _ = load_turns((path,))
    assert turns[0].loss_enabled
    assert not turns[1].loss_enabled and turns[1].training_mode.source == 'focus'


def test_wheel_impulse_is_not_replayed_by_long_post_hold(tmp_path):
    path = timeline(tmp_path/'wheel', [row(0), row(20, wheel=1), row(7000)], [row(10, wheel=1)])
    turn = load_turns((path,))[0][0]
    plan = parse_gui_action_tokens(turn.action_token_ids).steps
    assert sum(s.wheel_y for s in plan) == 1
    assert [s.dt_ms for s in plan] == [3000, 3000, 1000]
    assert plan[0].wheel_y == 1 and all(s.wheel_y == 0 for s in plan[1:])


def test_absolute_move_occurs_once_while_target_state_is_held():
    before = dict(keys_down=[], mouse_buttons_down=[], cursor=dict(x=0, y=0), wheel_delta=dict(dx=0, dy=0))
    after = {**before, 'keys_down': ['KEY_A'], 'cursor': dict(x=100, y=0)}
    plan = parse_gui_action_tokens(input_state_target_action_token_ids(
        after, current_input_state=before, dt_ms=7000, action_space='absolute_pointer')).steps
    assert plan[0].abs_x_bin == 100 and all(s.abs_x_bin is None and s.abs_y_bin is None for s in plan[1:])
    assert all(s.key_down_ids == (0,) for s in plan)


def test_export_uses_same_decisions_actions_and_contract(held_recording):
    turns, _ = load_turns((held_recording,))
    records = tuple(iter_recording_session_action_records(held_recording))
    assert len(records) == len(turns)
    for item, turn in zip(records, turns, strict=True):
        assert item.target_action_ids == turn.action_token_ids
        assert item.step_index == turn.source_step and item.target_step_index == turn.target_step
        assert item.metadata['sample_contract'] == current_sample_contract()
        assert item.metadata['target_frame_path'] == turn.result_frame_path


def test_compact_keeps_contiguous_near_suffix_without_priority_or_skipping():
    entries = tuple(HistoryContextEntry(ids=tuple(range(size)), force_keep=important)
                    for size, important in [(2, True), (20, True), (4, False), (6, False)])
    retained = select_retained_history_entries(base_context_ids=(), history_entries=entries,
        current_suffix_ids=(), max_context_tokens=40, history_context_ratio=.3)
    assert retained == entries[-2:]  # 10 fits; next20 blocks; never go back to pick old2
    huge_newest = entries + (HistoryContextEntry(ids=tuple(range(13))),)
    assert select_retained_history_entries(base_context_ids=(), history_entries=huge_newest,
        current_suffix_ids=(), max_context_tokens=40, history_context_ratio=.3) == ()


def test_tasks_remain_real_user_messages_system_never_claims_success(held_recording):
    payload = load_recording_session(held_recording)
    first = payload['task_segments'][0]
    payload['task_segments'] = [{**first, 'end_step': 3, 'status': 'failed'},
                               {**first, 'task_id': 'task_2', 'start_step': 3, 'end_step': 8,
                                'user_instruction': 'task B', 'status': 'aborted'}]
    (held_recording/'session.json').write_text(json.dumps(payload), encoding='utf-8')
    samples = build_session_training_samples((held_recording,), tokenizer=Tokenizer(), config=config())
    assert len({s.base_context_ids for s in samples}) == 1
    assert samples[-1].base_context_ids == samples[0].base_context_ids
    task_entries = [e for e in history_context_entries(samples[-1].history_state)
                    if e.entry_kind == HistoryContextEntryKind.TASK]
    assert [e.task_text for e in task_entries] == ['task A', 'task B']
    assert all(e.ids[0] == QWEN_IM_START_TOKEN_ID for e in task_entries)


def test_summary_reports_decisions_not_raw_adjacent_frames(held_recording):
    summary = inspect_session_training_sequence((held_recording,))
    assert summary.turn_count == summary.decision_sample_count == 3
    assert summary.session_boundaries[0].step_count == 8


def test_repeated_task_text_with_new_identity_still_keeps_real_user_boundary(held_recording):
    payload = load_recording_session(held_recording)
    first = payload['task_segments'][0]
    payload['task_segments'] = [{**first, 'end_step': 3, 'status': 'failed'},
                               {**first, 'task_id': 'same_text_new_task', 'start_step': 3, 'end_step': 8,
                                'status': 'aborted'}]
    (held_recording/'session.json').write_text(json.dumps(payload), encoding='utf-8')
    samples = build_session_training_samples((held_recording,), tokenizer=Tokenizer(), config=config())
    assert len({s.turn.task_id for s in samples}) == 2
    tasks = [e for e in history_context_entries(samples[-1].history_state)
             if e.entry_kind == HistoryContextEntryKind.TASK]
    assert [e.task_text for e in tasks] == ['task A', 'task A']


def test_current_contract_binds_input_identity_but_lossmask_does_not(held_recording):
    on = build_session_training_cycler((held_recording,), tokenizer=Tokenizer(), config=config())
    off = build_session_training_cycler((held_recording,), tokenizer=Tokenizer(), config=config(train_start_tokens=False))
    assert on.sample_contract == current_sample_contract('joint')
    assert on.ordered_data_fingerprint == off.ordered_data_fingerprint
    assert on.input_plan_fingerprint == off.input_plan_fingerprint
    assert on.sample_fingerprint == off.sample_fingerprint
