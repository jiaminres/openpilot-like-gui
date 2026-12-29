import sys
import subprocess

import pytest

from guipilot.window_actions import (
    WINDOW_END_ID, WindowActionDecoder, WindowEvent, WindowState,
    decode_window_actions, describe_action_pair, encode_window_actions, events_from_state_change,
    iter_action_pairs, validate_window_tokenizer, window_system_prompt,
)

PAIRS = dict(iter_action_pairs())


def _ids(*pairs):
    return tuple(i for text in pairs for i in PAIRS[text]) + (WINDOW_END_ID,)


def test_reference_vocabulary_and_minimal_import():
    assert len(PAIRS) == len(set(PAIRS.values())) == 5737
    assert sum(text[-1] not in "壹贰叁肆伍陆柒二三四五六七八九十" for text in PAIRS) == 3097
    assert all(s.startswith(" ") and len(pair) == 2 for s, pair in PAIRS.items())
    assert PAIRS[" FX微"] == (27959, 96420)
    assert PAIRS[" ML半"] == (19014, 96569)
    assert " Hu V" not in PAIRS
    assert PAIRS[" scroll W"] == (8786, 457)
    assert " Hold0" not in PAIRS and " WH0" not in PAIRS
    assert "<|" not in window_system_prompt()
    subprocess.run([sys.executable, "-c", "import sys,guipilot.window_actions; "
                    "assert not ({'torch','tkinter','transformers'} & sys.modules.keys())"], check=True)


def test_incompatible_tokenizer_rejected():
    class Invalid:
        def encode(self, text, add_special_tokens):
            return [0]

    with pytest.raises(ValueError, match="native Qwen"):
        validate_window_tokenizer(Invalid())


def test_lookup_all_pairs_and_no_ambiguous_tail():
    for text, pair in PAIRS.items():
        assert describe_action_pair(*pair)["text"] == text
    assert describe_action_pair(357, 95986)["duration_ms"] == 3000
    assert describe_action_pair(357, 108331)["duration_ms"] == 3
    assert describe_action_pair(*PAIRS[" WH A"])["value"] == 10
    with pytest.raises(ValueError):
        describe_action_pair(22041, 15)


def test_exact_example_and_carry_across_windows():
    events = [WindowEvent(t, k, v) for t, k, v in [
        (0, "key_down", "KEY_A"), (75, "key_up", "A"),
        (250, "key_down", "B"), (325, "key_up", "B")]]
    target = encode_window_actions(events, window_ms=500)
    assert target.token_ids == (357, 18, 264, 22, 417, 18, 292, 22, 248046)
    assert target.text == " A3 a7 B3 b7"
    assert not any(target.coordinate_mask)
    assert decode_window_actions(target.token_ids, window_ms=500) == target.groups
    held = WindowState(("KEY_A",), ("MOUSE_LEFT",))
    for duration, text in [(500, " Hold半"), (750, " Hold长"), (1000, " Hold秒")]:
        idle = encode_window_actions([], window_ms=duration, initial_state=held)
        assert idle.text == text and idle.groups[-1].state == held
        assert idle.groups[-1].events == ()
    with pytest.raises(ValueError, match="explicit"):
        decode_window_actions([WINDOW_END_ID], window_ms=500, initial_state=held)
    release = decode_window_actions(_ids(" a3"), window_ms=500, initial_state=held)
    assert release[-1].state == WindowState((), ("left",))


def test_stream_atomic_commit_and_early_end():
    parser = WindowActionDecoder(window_ms=500)
    for token in (*PAIRS[" Ctrl0"], 357):
        assert parser.feed(token) is None
        assert parser.state == WindowState()
    group = parser.feed(18)
    assert group.state == WindowState(("CTRL", "A"))
    assert group.offset_ms == 0 and group.duration_ms == 75
    assert parser.feed(WINDOW_END_ID) is None and parser.ended
    assert parser.finish() == (group,)
    with pytest.raises(ValueError):
        parser.feed(WINDOW_END_ID)


def test_execution_skips_redundant_edges_without_losing_other_actions_or_time():
    ids = (*PAIRS[" ml三"], 498, 20, 16, 17, 11, 20, 16, 17, 60, *_ids(" ml1", " A0", " A2", " A3", " a1", " a0", " B1"))
    with pytest.raises(ValueError, match="invalid edge"):
        decode_window_actions(ids)
    decoder = WindowActionDecoder(skip_redundant_edges=True)
    groups = tuple(g for token in ids if (g := decoder.feed(token)) is not None)
    assert decoder.finish() == groups and decoder.skipped_edges == 5
    assert [g.offset_ms for g in groups] == [0, 3000, 3025, 3075, 3150, 3175]
    assert groups[0].events == () and groups[0].state == WindowState()
    assert groups[1].events == (WindowEvent(3000, "absolute", (512, 512)),)
    assert groups[2].events == (WindowEvent(3025, "key_down", "A"),)
    assert groups[3].events == () and groups[3].state.keys_down == ("A",)
    assert groups[4].events == (WindowEvent(3150, "key_up", "A"),)
    assert groups[5].events == (WindowEvent(3175, "key_down", "B"),)


def test_execution_uses_queued_state_and_still_rejects_damaged_pairs():
    decoder = WindowActionDecoder(initial_state=WindowState((), ("left",)), skip_redundant_edges=True)
    for token in _ids(" ML2", " ml1", " ml1"):
        decoder.feed(token)
    held, release, idle = decoder.finish()
    assert held.events == () and held.state.mouse_buttons_down == ("left",)
    assert release.events == (WindowEvent(50, "button_up", "left"),)
    assert idle.events == () and idle.state == WindowState()
    for ids in (_ids(" A0", " a1"), (498, 19, *PAIRS[" ml1"]), (15278, WINDOW_END_ID)):
        decoder = WindowActionDecoder(skip_redundant_edges=True)
        with pytest.raises(ValueError):
            for token in ids:
                decoder.feed(token)


@pytest.mark.parametrize("ids", [
    (1,), (True,), (357,), (357, WINDOW_END_ID), (357, 18), (22041, 15), (357, 999999),
    _ids(" Ctrl0"), _ids(" A0", " Hold1"), _ids(" A0", " a1"), _ids(" A1", " A1"), _ids(" a3"),
    (498, WINDOW_END_ID), (498, 15, 11, 60, *_ids(" Hold3")),
    (498, 15, 15, 15, 15, 11, 15, 60, *_ids(" Hold3")),
    (498, 15, 11, 220, 220, 15, 60, *_ids(" Hold3")),
    (498, 15, 11, 15, 60, WINDOW_END_ID), (498, 15, 11, 15, 60, 498, 16, 11, 15, 60, *_ids(" Hold3")),
    (21607, 15, 29649, 15, *_ids(" Hold3")), _ids(" WH1"), _ids(" WH1", " wh2", " Hold5"),
    (WINDOW_END_ID, 357), (357, 15, WINDOW_END_ID),
])
def test_rejects_partial_corrupt_or_overrunning(ids):
    with pytest.raises(ValueError):
        decode_window_actions(ids, window_ms=500)


@pytest.mark.parametrize("head", [498, 58])
@pytest.mark.parametrize("after_comma", [(), (220,)])
def test_decimal_point_commit_needs_duration(head, after_comma):
    decoder = WindowActionDecoder()
    for token in (head, 19, 24, 24, 11, *after_comma, 24, 21, 16, 60, 19014):
        assert decoder.feed(token) is None
        assert not decoder.state.mouse_buttons_down
    group = decoder.feed(19)
    assert group.events == (WindowEvent(0, "absolute", (499, 961)), WindowEvent(0, "button_down", "left"))
    assert group.duration_ms == 100


def test_drag_mask_and_wheel_impulses():
    events = [WindowEvent(0, "absolute", (512, 512)), WindowEvent(0, "button_down", "left"),
              WindowEvent(75, "absolute", (576, 512)), WindowEvent(175, "button_up", "left")]
    target = encode_window_actions(events, window_ms=250)
    assert target.text == " [512,512] ML3 [576,512] Hold4 ml3"
    assert target.coordinate_positions == (*range(9), *range(11, 20))
    assert not target.coordinate_mask[-1]
    assert [event for group in target.groups for event in group.events] == events
    assert target.groups[1].state.mouse_buttons_down == ("left",)
    assert target.groups[2].state.mouse_buttons_down == ()
    result = decode_window_actions((498, 16, 11, 220, 15, 60, *_ids(" WH W", " scroll1", " Hold5")),
                                   window_ms=500)
    assert result[0].events == (WindowEvent(0, "absolute", (1, 0)), WindowEvent(0, "wheel", (32, -1)))


def test_all_coordinate_buckets_round_trip():
    for value in range(1000):
        event = WindowEvent(0, "absolute", (value, 999-value))
        target = encode_window_actions([event], window_ms=500)
        assert target.groups[0].events == (event,)
        assert target.text == f" [{value},{999-value}] Hold半"
        assert target.coordinate_mask == (True,) * (len(target.token_ids)-3) + (False, False, False)
    for xy in ((0, 1000), (-1, 5)):
        with pytest.raises(ValueError):
            WindowEvent(0, "absolute", xy)


def test_recorded_state_changes_not_repeated_and_large_impulses_not_lost():
    before = dict(keys_down=["KEY_A"], cursor={"x": 0, "y": 1500})
    after = dict(keys_down=["KEY_A"], mouse_buttons_down=["MOUSE_LEFT"],
                 cursor={"x": 1500, "y": 0}, wheel_delta={"dx": -65, "dy": 2})
    events = events_from_state_change(before, after, offset_ms=10)
    result = encode_window_actions(events, window_ms=320, initial_state=before)
    emitted = [e for g in result.groups for e in g.events]
    for kind, expected in (("absolute", (999, 0)), ("wheel", (-65, 2))):
        assert tuple(sum(e.value[i] for e in emitted if e.kind == kind) for i in (0, 1)) == expected
    assert not any(e.kind == "key_down" for e in emitted)
    assert result.groups[-1].state == WindowState(("A",), ("left",))
    assert events_from_state_change(after, dict(after, wheel_delta={}), offset_ms=0) == ()


def test_quantization_preserves_order_and_half_open_boundary():
    points = [WindowEvent(t, "absolute", (i, i)) for i, t in enumerate((2, 8, 9, 237, 416, 499))]
    target = encode_window_actions(points, window_ms=500)
    actual = [e for g in target.groups for e in g.events]
    assert [e.value for e in actual] == [e.value for e in points]
    assert all(a.offset_ms < b.offset_ms for a, b in zip(actual, actual[1:]))
    assert abs(target.duration_ms - 500) <= 12
    assert abs(actual[-1].offset_ms - 499) <= 10
    for invalid in ([WindowEvent(500, "key_down", "A")], points[::-1], [points[0]]*501):
        with pytest.raises(ValueError):
            encode_window_actions(invalid, window_ms=500)


@pytest.mark.parametrize("tick,expected", [(0, [0, 1]), (85, [85, 86]), (319, [318, 319])])
@pytest.mark.parametrize("args", [dict(exact_offsets=True), dict(exact_end=True), {}])
def test_coincident_mouse_tap_keeps_both_edges_inside_its_own_interval(tick, expected, args):
    raw = [WindowEvent(tick, kind, "right") for kind in ("button_down", "button_up")]
    encoded = encode_window_actions(raw, window_ms=320, **args)
    edges = [e for group in encoded.groups for e in group.events]
    assert [e.offset_ms for e in raw] == [tick, tick]
    assert [e.offset_ms for e in edges] == expected
    assert [e.kind for e in edges] == ["button_down", "button_up"]
    assert encoded.duration_ms == 320 and encoded.groups[-1].state == WindowState()


def test_mouse_tap_respects_keys_and_fails_if_there_is_no_free_tick():
    keys = [WindowEvent(81, "key_down", "A"), WindowEvent(86, "key_up", "A")]
    tap = [WindowEvent(85, "button_down", "left"), WindowEvent(85, "button_up", "left")]
    target = encode_window_actions([keys[0], *tap, keys[1]], window_ms=320, exact_offsets=True)
    assert [e.offset_ms for g in target.groups for e in g.events] == [81, 84, 85, 86]
    with pytest.raises(ValueError, match="too many"):
        encode_window_actions([WindowEvent(0, e.kind, e.value) for e in tap], window_ms=1, exact_offsets=True)
    with pytest.raises(ValueError, match="毫秒"):
        encode_window_actions([WindowEvent(1, e.kind, e.value) for e in keys], window_ms=320, exact_offsets=True)


@pytest.mark.parametrize("ms", [*range(1, 8), *range(1000, 10001, 1000)])
def test_short_and_long_durations_fit_one_pair_without_future_target(ms):
    target = encode_window_actions([WindowEvent(0, "key_down", "A")], window_ms=ms)
    assert target.duration_ms == ms and len(target.token_ids) == 3
    assert decode_window_actions(target.token_ids) == target.groups
    assert decode_window_actions(target.token_ids, window_ms=500) == target.groups
    assert decode_window_actions(target.token_ids, window_ms=1000) == target.groups


def test_explicit_tail_and_late_drag_do_not_replay_or_truncate():
    assert encode_window_actions([WindowEvent(0, "key_down", "A")], window_ms=499).text == " A半"
    assert encode_window_actions([WindowEvent(0, "key_down", "A")], window_ms=1999).text == " A二"
    events = [WindowEvent(0, "button_down", "left"), WindowEvent(3000, "absolute", (0, 1))]
    target = encode_window_actions(events, window_ms=18000)
    assert target.text == " ML三 [0,1] Hold十 Hold五"
    groups = decode_window_actions(target.token_ids, window_ms=500)
    assert [e for g in groups for e in g.events] == events
    assert sum(g.duration_ms for g in groups) == 18000
    assert groups[-1].state == WindowState((), ("left",))
    release = encode_window_actions([WindowEvent(0, "button_up", "left")], window_ms=1,
                                    initial_state=groups[-1].state)
    assert release.text == " ml壹" and release.groups[-1].state == WindowState()


def test_terminal_timing_error_bounded_without_decoder_padding():
    for ms in [*range(1, 1001), 25399, 320123]:
        target = encode_window_actions([WindowEvent(0, "key_down", "A")], window_ms=ms)
        assert abs(target.duration_ms - ms) <= 12
        assert len(target.token_ids) <= 2 * (ms//10000 + 5) + 1
    assert decode_window_actions(_ids(" A1"), window_ms=500)[0].duration_ms == 25
