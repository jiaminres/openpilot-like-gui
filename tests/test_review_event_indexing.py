from guipilot.recorder import review_steps


def test_full_session_review_event_indexes_scan_event_timestamps_once(monkeypatch):
    count = 1000
    def state(keys=()):
        return {"keys_down": list(keys), "mouse_buttons_down": [],
                "cursor": {"x": 0, "y": 0}, "wheel_delta": {"dx": 0, "dy": 0}}
    steps = [{"step_index": i, "timestamp_ms": i, "dt_from_previous_observation_ms": int(i > 0),
              "input_state": state(("KEY_A",) if i % 2 else ())}
             for i in range(count + 1)]
    events = tuple({"event_index": i - 1, "timestamp_us": i * 1000,
                    "timestamp_ms": i, "input_state": steps[i]["input_state"]}
                   for i in range(1, count + 1))
    calls = 0
    original = review_steps.input_event_timestamp_us
    def measured(event):
        nonlocal calls
        calls += 1
        return original(event)
    monkeypatch.setattr(review_steps, "input_event_timestamp_us", measured)
    assert review_steps.input_down_step_indices(steps, input_events=events) == tuple(range(0, count, 2))
    assert calls == count
    calls = 0
    result = review_steps.gallery_keyframe_indices(steps, {}, interval_ms=100000,
                                                  input_events=events)
    assert set(range(count)).issubset(result)
    assert calls == count


def test_snapshot_metadata_without_events_cannot_manufacture_action_edges():
    steps = [
        {"step_index": 0, "timestamp_ms": 0, "input_state": {"keys_down": [], "mouse_buttons_down": []}},
        {"step_index": 1, "timestamp_ms": 100, "input_state": {"keys_down": ["KEY_A"], "mouse_buttons_down": []}},
    ]
    assert review_steps.input_down_step_indices(steps, input_events=()) == ()
    assert review_steps.action_preview_for_step(steps, 0, action_space="absolute_pointer", input_events=()) == (
        "记录事件：0 个（无输入观察）",
    )


def test_real_event_preview_displays_its_recorded_time():
    empty = {"keys_down": [], "mouse_buttons_down": [], "cursor": {"x": 0, "y": 0}}
    held = {**empty, "mouse_buttons_down": ["MOUSE_LEFT"]}
    steps = [{"step_index": 0, "timestamp_ms": 0, "input_state": empty},
             {"step_index": 1, "timestamp_ms": 130, "input_state": held}]
    events = ({"event_index": 0, "timestamp_ms": 102, "timestamp_us": 102000,
               "event_type": "mouse_press", "input_state": held},)
    text = "\n".join(review_steps.action_preview_for_step(
        steps, 0, action_space="absolute_pointer", input_events=events))
    assert "+102.0 ms" in text
    assert "轮询观察" not in text
