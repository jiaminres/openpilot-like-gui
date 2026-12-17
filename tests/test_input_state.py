import ctypes

import threading
import pytest

from guipilot.capture import GuiInputSnapshot
import guipilot.capture.input_state as input_state_module


def test_pressed_input_state_from_backend_recovers_holds_that_precede_raw_input_registration():
    # Shift 和左键在消息窗口注册前已经按住，首个录制 snapshot 仍必须包含它们。
    backend = FakeInputBackend(keys_down={0x10, 0x01}, cursor=(0, 0))

    keys_down, mouse_buttons_down = input_state_module.pressed_input_state_from_backend(
        backend,
        key_by_vk={0x10: "KEY_SHIFT", 0x41: "KEY_A"},
    )

    assert keys_down == {"KEY_SHIFT"}
    assert mouse_buttons_down == {"MOUSE_LEFT"}


def test_raw_input_poller_registers_keyboard_and_mouse_on_one_ordered_message_thread(
    monkeypatch,
):
    # 两类设备共用一个 Win32 消息队列，键盘/鼠标边缘才不会被两个 Python 线程重新排序。
    registrations = []

    def fake_message_loop(*, stop_event, ready_event, devices, **_kwargs):
        registrations.append((devices, threading.get_ident()))
        ready_event.set()
        stop_event.wait(timeout=2.0)

    monkeypatch.setattr(input_state_module.sys, "platform", "win32")
    monkeypatch.setattr(
        input_state_module, "_run_raw_input_message_loop", fake_message_loop
    )

    poller = input_state_module.WindowsRawInputStatePoller(
        cursor_backend=FakeInputBackend(keys_down=set(), cursor=(0, 0)),
        key_vk_map={},
    )
    try:
        assert len(poller._started_threads) == 1
        assert registrations == [
            (("keyboard", "mouse"), poller._started_threads[0].ident)
        ]
    finally:
        poller.close()


def test_raw_input_dispatch_accepts_keyboard_buffer_smaller_than_mouse_union():
    header = input_state_module._RAWINPUTHEADER()
    header.dwType = input_state_module._RIM_TYPEKEYBOARD
    header.dwSize = ctypes.sizeof(input_state_module._RAWINPUTHEADER) + ctypes.sizeof(
        input_state_module._RAWKEYBOARD
    )
    keyboard = input_state_module._RAWKEYBOARD()
    keyboard.VKey = 65
    keyboard.Flags = 0
    keyboard.Message = input_state_module._WM_KEYDOWN
    payload = bytes(header) + bytes(keyboard)
    assert len(payload) < ctypes.sizeof(input_state_module._RAWINPUT)

    events = []

    input_state_module._dispatch_raw_input(
        FakeRawInputUser32(payload),
        123,
        event_timestamp_s=10.25,
        on_keyboard=lambda **event: events.append(("keyboard", event)),
        on_mouse=lambda **event: events.append(("mouse", event)),
    )

    assert events == [
        (
            "keyboard",
            {
                "event_timestamp_s": 10.25,
                "vkey": 65,
                "make_code": 0,
                "flags": 0,
                "message": input_state_module._WM_KEYDOWN,
            },
        )
    ]


def test_raw_input_dispatch_rejects_short_second_read():
    # 第二次读取返回字节数小于查询长度时，payload 不完整，不能解析出半个输入事件。
    header = input_state_module._RAWINPUTHEADER()
    header.dwType = input_state_module._RIM_TYPEKEYBOARD
    keyboard = input_state_module._RAWKEYBOARD()
    keyboard.VKey = 65
    payload = bytes(header) + bytes(keyboard)
    events = []

    input_state_module._dispatch_raw_input(
        ShortReadRawInputUser32(payload),
        123,
        event_timestamp_s=10.25,
        on_keyboard=lambda **event: events.append(("keyboard", event)),
        on_mouse=lambda **event: events.append(("mouse", event)),
    )

    assert events == []


@pytest.mark.parametrize("mouse", [False, True])
@pytest.mark.parametrize("bound", [False, True])
def test_message_pump_uses_queued_msg_time_before_default_processing(mouse, bound):
    header = input_state_module._RAWINPUTHEADER()
    part = input_state_module._RAWMOUSE() if mouse else input_state_module._RAWKEYBOARD()
    header.dwType = input_state_module._RIM_TYPEMOUSE if mouse else input_state_module._RIM_TYPEKEYBOARD
    header.dwSize = ctypes.sizeof(header) + ctypes.sizeof(part)
    msg = input_state_module._MSG(hwnd=17, message=input_state_module._WM_INPUT,
                                  lParam=123, time=0xffffffff)
    msg.pt.x, msg.pt.y = -45, 360
    seen = []
    class Clock:
        def to_perf_counter_s(self, stamp):
            assert stamp == 0xffffffff
            return 20.125
    class User32(FakeRawInputUser32):
        def TranslateMessage(self, _):
            seen.append("translate")
        def DispatchMessageW(self, _):
            seen.append("dispatch")
    ui = User32(bytes(header) + bytes(part))
    def key(**kw):
        assert kw.get("message_cursor") == ((-45, 360) if bound else None)
        seen.append(("key", kw["event_timestamp_s"]))
    def pointer(**kw):
        assert kw.get("message_cursor") == ((-45, 360) if bound else None)
        seen.append(("mouse", kw["event_timestamp_s"]))
    input_state_module._dispatch_queued_message(ui, msg, 17, Clock(), key, pointer, pass_message_cursor=bound)
    assert seen == [("mouse" if mouse else "key", 20.125), "translate", "dispatch"]
    # Messages for unrelated windows must not produce input records.
    seen.clear()
    input_state_module._dispatch_queued_message(ui, msg, 18, Clock(), key, pointer)
    assert seen == ["translate", "dispatch"]


@pytest.mark.skipif(input_state_module.sys.platform != "win32", reason="real Windows message queue")
def test_real_windows_queue_delayed_read_keeps_system_posting_time():
    # Private thread queue and a private WM_APP message: no desktop input or capture.
    from concurrent.futures import ThreadPoolExecutor
    import time
    from guipilot.capture.windows_message_clock import WindowsMessageClock

    def replay():
        ui = ctypes.WinDLL("user32", use_last_error=True)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        ui.PeekMessageW.argtypes = (ctypes.POINTER(input_state_module._MSG), ctypes.wintypes.HWND,
                                    ctypes.wintypes.UINT, ctypes.wintypes.UINT, ctypes.wintypes.UINT)
        ui.PostThreadMessageW.argtypes = (ctypes.wintypes.DWORD, ctypes.wintypes.UINT,
                                          ctypes.wintypes.WPARAM, ctypes.wintypes.LPARAM)
        clock = WindowsMessageClock()
        msg = input_state_module._MSG()
        private = 0x8000 + 123
        ui.PeekMessageW(ctypes.byref(msg), None, private, private, 0)  # create the private queue
        before = time.perf_counter()
        assert ui.PostThreadMessageW(kernel.GetCurrentThreadId(), private, 0, 0)
        posted = time.perf_counter()
        time.sleep(.08)
        assert ui.PeekMessageW(ctypes.byref(msg), None, private, private, 1)
        stamp = clock.to_perf_counter_s(msg.time)
        assert before - .035 <= stamp <= posted + .005
        assert time.perf_counter() - stamp >= .070
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(replay).result(timeout=5)


def test_raw_input_poller_accumulates_high_resolution_wheel_remainders():
    # 绕过 Windows 窗口线程，只构造 _on_raw_mouse/snapshot 所需的状态。
    poller = input_state_module.WindowsRawInputStatePoller.__new__(
        input_state_module.WindowsRawInputStatePoller
    )
    poller.cursor_backend = FakeInputBackend(keys_down=set(), cursor=(7, 9))
    poller.key_by_vk = {}
    poller.keys_down = set()
    poller.mouse_buttons_down = set()
    poller.wheel_raw_delta_x = 0
    poller.wheel_raw_delta_y = 0
    poller.pending_state_events = input_state_module.deque()
    poller.event_count = 0
    poller.keyboard_event_count = 0
    poller.mouse_event_count = 0
    poller._error = None
    poller._lock = threading.Lock()

    vertical_outputs = []
    for index in range(4):
        poller._on_raw_mouse(
            event_timestamp_s=0.0,
            dx=0,
            dy=0,
            button_flags=input_state_module._RI_MOUSE_WHEEL,
            button_data=30,
        )
        vertical_outputs.append(poller.snapshot(timestamp_s=float(index)).wheel_delta_y)

    assert vertical_outputs == [0, 0, 0, 1]
    assert poller.wheel_raw_delta_y == 0

    # 负方向同样保留有符号余数，不能被 Python 负数整除规则提前变成 -1。
    negative_outputs = []
    for index in range(4):
        poller._on_raw_mouse(
            event_timestamp_s=1.0,
            dx=0,
            dy=0,
            button_flags=input_state_module._RI_MOUSE_WHEEL,
            button_data=-30,
        )
        negative_outputs.append(poller.snapshot(timestamp_s=10.0 + index).wheel_delta_y)

    assert negative_outputs == [0, 0, 0, -1]
    assert poller.wheel_raw_delta_y == 0


def test_raw_input_poller_preserves_fast_mouse_press_and_release_edges():
    # 手工构造不启动 Win32 窗口的 poller，只验证 Raw Input 状态队列。
    poller = input_state_module.WindowsRawInputStatePoller.__new__(
        input_state_module.WindowsRawInputStatePoller
    )
    poller.cursor_backend = FakeInputBackend(keys_down=set(), cursor=(17, 29))
    poller.key_by_vk = {}
    poller.keys_down = set()
    poller.mouse_buttons_down = set()
    poller.wheel_raw_delta_x = 0
    poller.wheel_raw_delta_y = 0
    poller.pending_state_events = input_state_module.deque()
    poller.event_count = 0
    poller.keyboard_event_count = 0
    poller.mouse_event_count = 0
    poller._error = None
    poller._lock = threading.Lock()

    # down/up 都发生在第一次 snapshot 前，旧实现只会看到最终空保持态。
    poller._on_raw_mouse(
        event_timestamp_s=2.0,
        dx=0,
        dy=0,
        button_flags=input_state_module._RI_MOUSE_LEFT_BUTTON_DOWN,
        button_data=0,
    )
    poller.cursor_backend.cursor = (31, 41)
    poller._on_raw_mouse(
        event_timestamp_s=3.0,
        dx=0,
        dy=0,
        button_flags=input_state_module._RI_MOUSE_LEFT_BUTTON_UP,
        button_data=0,
    )
    poller.cursor_backend.cursor = (99, 99)

    pressed = poller.snapshot(timestamp_s=1.0)
    released = poller.snapshot(timestamp_s=2.0)

    assert pressed.mouse_buttons_down == ("MOUSE_LEFT",)
    assert (pressed.cursor_x, pressed.cursor_y) == (17, 29)
    assert pressed.capture_reason == "mouse_press"
    assert released.mouse_buttons_down == ()
    assert (released.cursor_x, released.cursor_y) == (31, 41)
    assert released.capture_reason == "mouse_release"


def test_raw_input_poller_preserves_three_fast_drag_points_then_mouse_and_key_release(monkeypatch):
    # 输入轨迹完整排队，不以减少截图为理由丢弃尚未消费的中间点。
    poller = input_state_module.WindowsRawInputStatePoller.__new__(
        input_state_module.WindowsRawInputStatePoller
    )
    poller.cursor_backend = FakeInputBackend(keys_down=set(), cursor=(10, 10))
    poller.key_by_vk = {0x41: "KEY_A"}
    poller.keys_down = {"KEY_A"}
    poller.physical_keys_down = {}
    poller.mouse_buttons_down = {"MOUSE_LEFT"}
    poller.wheel_raw_delta_x = 0
    poller.wheel_raw_delta_y = 0
    poller.pending_state_events = input_state_module.deque()
    poller.event_count = 0
    poller.keyboard_event_count = 0
    poller.mouse_event_count = 0
    poller._error = None
    poller._lock = threading.Lock()
    clock = iter((1., 1.0003, 1.0006, 1.0008, 1.001))
    monkeypatch.setattr(input_state_module.time, "perf_counter", lambda: pytest.fail("callback read the clock"))

    poller.cursor_backend.cursor = (20, 25)
    poller._on_raw_mouse(event_timestamp_s=next(clock), dx=10, dy=15, button_flags=0, button_data=0)
    poller.cursor_backend.cursor = (40, 45)
    poller._on_raw_mouse(event_timestamp_s=next(clock), dx=20, dy=20, button_flags=0, button_data=0)
    poller.cursor_backend.cursor = (60, 65)
    poller._on_raw_mouse(event_timestamp_s=next(clock), dx=20, dy=20, button_flags=0, button_data=0)
    poller._on_raw_mouse(event_timestamp_s=next(clock), dx=0, dy=0, button_flags=input_state_module._RI_MOUSE_LEFT_BUTTON_UP, button_data=0)
    poller._on_raw_keyboard(event_timestamp_s=next(clock), vkey=0x41, make_code=0x1E, flags=input_state_module._RI_KEY_BREAK,
                           message=input_state_module._WM_KEYUP)

    assert len(poller.pending_state_events) == 5
    snapshots = [poller.snapshot() for _ in range(5)]
    assert [item.timestamp_s for item in snapshots] == [1., 1.0003, 1.0006, 1.0008, 1.001]
    assert [item.capture_reason for item in snapshots] == ["mouse_drag"] * 3 + ["mouse_release", "key_release"]
    assert [(item.cursor_x, item.cursor_y) for item in snapshots[:3]] == [(20, 25), (40, 45), (60, 65)]
    assert [item.mouse_buttons_down for item in snapshots] == [("MOUSE_LEFT",)] * 3 + [(), ()]
    assert [item.keys_down for item in snapshots] == [("KEY_A",)] * 4 + [()]
    assert not poller.pending_state_events


def test_raw_mouse_path_backlog_keeps_all_4096_points_then_stops_explicitly():
    poller = input_state_module.WindowsRawInputStatePoller.__new__(input_state_module.WindowsRawInputStatePoller)
    poller.cursor_backend = FakeInputBackend(keys_down=set(), cursor=(0, 0))
    poller.keys_down, poller.mouse_buttons_down = set(), set()
    poller.pending_state_events = input_state_module.deque()
    poller._lock, poller._stop_event, poller._error = threading.Lock(), threading.Event(), None
    assert input_state_module.MAX_PENDING_RAW_INPUT_EVENTS == 4096
    with poller._lock:
        for index in range(4096):
            poller._append_pending_state_event(poller._current_state_event(
                timestamp_s=index / 1000., capture_reason="mouse_move", cursor=(index, index)))
        assert poller._error is None
        assert len(poller.pending_state_events) == 4096
        poller._append_pending_state_event(poller._current_state_event(
            timestamp_s=4.096, capture_reason="mouse_move", cursor=(4096, 4096)))
    assert poller._stop_event.is_set()
    assert isinstance(poller._error, RuntimeError) and "4096" in str(poller._error)
    assert [event.cursor[0] for event in poller.pending_state_events] == list(range(4096))
    with pytest.raises(RuntimeError, match="poller failed"):
        poller.snapshot()
    assert len(poller.pending_state_events) == 4096


def test_raw_input_snapshot_uses_system_message_time_instead_of_late_callback(monkeypatch):
    poller = input_state_module.WindowsRawInputStatePoller.__new__(
        input_state_module.WindowsRawInputStatePoller
    )
    poller.cursor_backend = FakeInputBackend(keys_down=set(), cursor=(17, 29))
    poller.key_by_vk = {}
    poller.keys_down = set()
    poller.mouse_buttons_down = set()
    poller.wheel_raw_delta_x = 0
    poller.wheel_raw_delta_y = 0
    poller.pending_state_events = input_state_module.deque()
    poller.event_count = 0
    poller.keyboard_event_count = 0
    poller.mouse_event_count = 0
    poller._error = None
    poller._lock = threading.Lock()

    monkeypatch.setattr(input_state_module.time, "perf_counter", lambda: 999.0)
    poller._on_raw_mouse(
        event_timestamp_s=12.345,
        dx=0,
        dy=0,
        button_flags=input_state_module._RI_MOUSE_LEFT_BUTTON_DOWN,
        button_data=0,
    )

    snap = poller.snapshot()
    assert snap.timestamp_s == 12.345 and snap.timestamp_source == "windows_msg_time"


def test_raw_input_poller_keeps_canonical_modifier_pressed_until_both_physical_keys_release():
    # 左右 Shift 映射到同一个训练 key，但释放其中一侧不能提前生成 canonical release。
    poller = input_state_module.WindowsRawInputStatePoller.__new__(
        input_state_module.WindowsRawInputStatePoller
    )
    poller.cursor_backend = FakeInputBackend(keys_down=set(), cursor=(0, 0))
    poller.key_by_vk = {0x10: "KEY_SHIFT"}
    poller.keys_down = set()
    poller.physical_keys_down = {}
    poller.mouse_buttons_down = set()
    poller.wheel_raw_delta_x = 0
    poller.wheel_raw_delta_y = 0
    poller.pending_state_events = input_state_module.deque()
    poller.event_count = 0
    poller.keyboard_event_count = 0
    poller.mouse_event_count = 0
    poller._error = None
    poller._lock = threading.Lock()

    # 左 Shift 和右 Shift 使用不同扫描码，但输出协议都使用 KEY_SHIFT。
    poller._on_raw_keyboard(
        event_timestamp_s=10.0,
        vkey=0x10, make_code=0x2A, flags=0, message=input_state_module._WM_KEYDOWN
    )
    poller._on_raw_keyboard(
        event_timestamp_s=11.0,
        vkey=0x10, make_code=0x36, flags=0, message=input_state_module._WM_KEYDOWN
    )
    poller._on_raw_keyboard(
        event_timestamp_s=12.0,
        vkey=0x10,
        make_code=0x2A,
        flags=input_state_module._RI_KEY_BREAK,
        message=input_state_module._WM_KEYUP,
    )

    # 右 Shift 仍按住，所以队列里只有第一次 canonical press，没有 release。
    assert poller.keys_down == {"KEY_SHIFT"}
    assert len(poller.pending_state_events) == 1
    assert poller.snapshot(timestamp_s=1.0).keys_down == ("KEY_SHIFT",)

    poller._on_raw_keyboard(
        event_timestamp_s=13.0,
        vkey=0x10,
        make_code=0x36,
        flags=input_state_module._RI_KEY_BREAK,
        message=input_state_module._WM_KEYUP,
    )

    assert poller.keys_down == set()
    assert poller.snapshot(timestamp_s=2.0).keys_down == ()


def test_raw_input_poller_releases_key_that_was_already_held_at_registration():
    # 启动前按住的键没有对应 Raw Input keydown；首次 keyup 仍必须清除初始化保持态。
    backend = FakeInputBackend(keys_down={0x10}, cursor=(0, 0))
    poller = input_state_module.WindowsRawInputStatePoller.__new__(
        input_state_module.WindowsRawInputStatePoller
    )
    poller.cursor_backend = backend
    poller.key_by_vk = {0x10: "KEY_SHIFT"}
    poller.keys_down = {"KEY_SHIFT"}
    poller.physical_keys_down = {}
    poller.mouse_buttons_down = set()
    poller.wheel_raw_delta_x = 0
    poller.wheel_raw_delta_y = 0
    poller.pending_state_events = input_state_module.deque()
    poller.event_count = 0
    poller.keyboard_event_count = 0
    poller.mouse_event_count = 0
    poller._error = None
    poller._lock = threading.Lock()

    # Win32 在派发 keyup 时已经把异步保持态更新为未按下。
    backend.keys_down.clear()
    poller._on_raw_keyboard(
        event_timestamp_s=14.0,
        vkey=0x10,
        make_code=0x2A,
        flags=input_state_module._RI_KEY_BREAK,
        message=input_state_module._WM_KEYUP,
    )

    assert poller.keys_down == set()
    assert poller.snapshot(timestamp_s=1.0).keys_down == ()


@pytest.fixture
def seeded_keyboard_poller(monkeypatch):
    """Run the real constructor with a private Python thread, never a native window."""
    pollers = []

    def private_loop(*, stop_event, ready_event, **_kwargs):
        ready_event.set()
        stop_event.wait(timeout=2.)

    class BaselineOnlyBackend(ForegroundInputBackend):
        def __init__(self, keys):
            super().__init__(keys_down=keys, cursor=(0, 0), foreground_process_id=999)
            self.allow_async_query = True
            self.queries = []

        def key_is_down(self, vk):
            assert self.allow_async_query, "queued keyboard edges must not query newer async state"
            self.queries.append(vk)
            return super().key_is_down(vk)

    monkeypatch.setattr(input_state_module.sys, "platform", "win32")
    monkeypatch.setattr(input_state_module, "_run_raw_input_message_loop", private_loop)

    def make(keys=(), *, excluded=(), target_hwnd=None, foreground_hwnd=7):
        backend = BaselineOnlyBackend(keys)
        backend.hwnd = backend.hit_hwnd = foreground_hwnd
        backend.foreground_window = lambda: backend.hwnd
        backend.root_window_at_point = lambda _x, _y: backend.hit_hwnd
        poller = input_state_module.WindowsRawInputStatePoller(
            cursor_backend=backend,
            key_vk_map={"KEY_A": 0x41, "KEY_SHIFT": 0x10, "KEY_CTRL": 0x11, "KEY_ALT": 0x12, "KEY_TAB": 9},
            target_hwnd=target_hwnd,
            excluded_foreground_process_ids=excluded)
        pollers.append(poller)
        backend.allow_async_query = False
        return poller, backend

    yield make
    for poller in pollers:
        poller.close()


def _keyboard_edge(poller, vkey, scan, flags=0, *, up=False, stamp=1.):
    poller._on_raw_keyboard(
        event_timestamp_s=stamp, vkey=vkey, make_code=scan,
        flags=flags | (input_state_module._RI_KEY_BREAK if up else 0),
        message=input_state_module._WM_KEYUP if up else input_state_module._WM_KEYDOWN)


def _target_mouse(poller, flags, stamp, *, wheel=0, dx=0, point=None):
    poller._on_raw_mouse(event_timestamp_s=stamp, dx=dx, dy=0, button_flags=flags,
                         button_data=wheel, message_cursor=point)


@pytest.mark.parametrize("target_hwnd", [True, False, 0, -1, "7", 1.5, 1 << 64])
def test_target_hwnd_must_be_a_valid_integer(seeded_keyboard_poller, target_hwnd):
    with pytest.raises(ValueError, match="target_hwnd"):
        seeded_keyboard_poller(target_hwnd=target_hwnd)


@pytest.mark.parametrize("active", [True, False])
def test_bound_registration_hides_activation_click_alt_tab_and_background_holds(seeded_keyboard_poller, active):
    poller, backend = seeded_keyboard_poller(
        {0x41, 0x09, 0x12, 0xA4, 0x01}, target_hwnd=7, foreground_hwnd=7 if active else 8)
    expected = ("KEY_A",) if active else ()
    initial = poller.current_state_snapshot()
    assert initial.keys_down == expected and not initial.mouse_buttons_down
    backend.hwnd = backend.hit_hwnd = 7
    assert poller.discard_pending_events(timestamp_s=.5).keys_down == expected
    for vk, scan in ((0x41, 0x1E), (0x09, 0x0F), (0x12, 0x38)):
        _keyboard_edge(poller, vk, scan, stamp=1.)  # Startup aliases acquire their actual scan codes.
    assert poller.snapshot().keys_down == expected
    for vk, scan in ((0x09, 0x0F), (0x12, 0x38), (0x41, 0x1E)):
        _keyboard_edge(poller, vk, scan, up=True, stamp=2.)
    _target_mouse(poller, input_state_module._RI_MOUSE_LEFT_BUTTON_UP, 2.)
    assert [x.capture_reason for x in poller.pending_state_events] == (["key_release"] if active else [])
    assert not poller.suppressed_mouse_buttons and not poller.suppressed_physical_keys
    _keyboard_edge(poller, 0x41, 0x1E, stamp=3.)
    assert poller.pending_state_events[-1].keys_down == ("KEY_A",)


def test_bound_background_rejects_same_pid_other_hwnd_mouse_wheel_and_repeat(seeded_keyboard_poller):
    poller, backend = seeded_keyboard_poller(target_hwnd=7)
    backend.cursor = (10, 20)
    poller.discard_pending_events(timestamp_s=.1)
    backend.hwnd = backend.hit_hwnd = 8  # foreground PID unchanged
    backend.cursor = (810, 820)
    _keyboard_edge(poller, 0x41, 0x1E, stamp=1.)
    _target_mouse(poller, input_state_module._RI_MOUSE_LEFT_BUTTON_DOWN, 1.1)
    _target_mouse(poller, 0, 1.2, dx=15)
    _target_mouse(poller, input_state_module._RI_MOUSE_WHEEL, 1.3, wheel=240)
    state = poller.current_state_snapshot()
    assert (state.cursor_x, state.cursor_y) == (10, 20)
    assert not state.keys_down and not state.mouse_buttons_down and not poller.pending_state_events
    backend.hwnd = backend.hit_hwnd = 7
    _keyboard_edge(poller, 0x41, 0x1E, stamp=1.4)
    _keyboard_edge(poller, 0x41, 0x1E, stamp=1.5, up=True)
    _target_mouse(poller, input_state_module._RI_MOUSE_LEFT_BUTTON_UP, 1.6)
    assert not poller.pending_state_events
    _target_mouse(poller, input_state_module._RI_MOUSE_LEFT_BUTTON_DOWN, 1.7)
    assert poller.snapshot().mouse_buttons_down == ("MOUSE_LEFT",)


def test_bound_hit_uses_posted_point_before_foreground_switch_not_live_cursor(seeded_keyboard_poller):
    poller, backend = seeded_keyboard_poller(target_hwnd=7)
    backend.cursor = (10, 20)  # live cursor is already back in-game
    backend.root_window_at_point = lambda x, y: 8 if (x, y) == (910, 340) else 7
    _target_mouse(poller, input_state_module._RI_MOUSE_LEFT_BUTTON_DOWN, 1., point=(910, 340))
    _target_mouse(poller, 0, 1.05, dx=5, point=(1, 2))
    _target_mouse(poller, input_state_module._RI_MOUSE_LEFT_BUTTON_UP, 1.1, point=(10, 20))
    assert not poller.pending_state_events
    _target_mouse(poller, input_state_module._RI_MOUSE_LEFT_BUTTON_DOWN, 1.2, point=(5, 6))
    click = poller.snapshot()
    assert (click.cursor_x, click.cursor_y) == (5, 6)


def test_target_pause_preserves_source_time_and_never_seeds_switch_controls(seeded_keyboard_poller):
    poller, backend = seeded_keyboard_poller(target_hwnd=7)
    poller.discard_pending_events(timestamp_s=.1)
    _keyboard_edge(poller, 0x12, 0x38, stamp=1.)  # Alt precedes the switch.
    _keyboard_edge(poller, 0x09, 0x0F, stamp=1.1)
    backend.hwnd = backend.hit_hwnd = 8
    poller.begin_target_pause(2.)
    _keyboard_edge(poller, 0x41, 0x1E, stamp=1.95)  # pre-loss event dispatched later
    assert [e.timestamp_s for e in poller.drain_pending_events_through(2.)] == [1., 1.1, 1.95]
    _keyboard_edge(poller, 0x10, 0x2A, stamp=2.2)
    backend.hwnd = backend.hit_hwnd = 7
    backend.cursor = (450, 230)
    _target_mouse(poller, input_state_module._RI_MOUSE_LEFT_BUTTON_DOWN, 3.)  # click activates target
    _target_mouse(poller, 0, 3.1, dx=7)
    _target_mouse(poller, input_state_module._RI_MOUSE_WHEEL, 3.2, wheel=120)
    assert not poller.pending_state_events
    baseline = poller.end_target_pause(timestamp_s=4.)
    assert baseline.timestamp_s == 4. and baseline.keys_down == ("KEY_A",)
    assert not baseline.mouse_buttons_down and (baseline.cursor_x, baseline.cursor_y) == (450, 230)
    for vk, scan in ((0x09, 0x0F), (0x12, 0x38), (0x10, 0x2A)):
        _keyboard_edge(poller, vk, scan, up=True, stamp=4.1)
    _target_mouse(poller, input_state_module._RI_MOUSE_LEFT_BUTTON_UP, 4.2)
    assert not poller.pending_state_events
    _keyboard_edge(poller, 0x41, 0x1E, up=True, stamp=4.3)
    assert [e.capture_reason for e in poller.pending_state_events] == ["key_release"]


def test_bound_delayed_pause_and_delayed_callback_neither_leak_into_next_epoch(seeded_keyboard_poller):
    poller, _backend = seeded_keyboard_poller(target_hwnd=7)
    poller.discard_pending_events(timestamp_s=.1)
    _keyboard_edge(poller, 0x41, 0x1E, stamp=1.15)  # loss notification lagged behind Raw Input
    poller.begin_target_pause(1.)
    assert not poller.drain_pending_events_through(1.)
    assert not poller.end_target_pause(timestamp_s=5.).keys_down
    _keyboard_edge(poller, 0x10, 0x2A, stamp=4.95)  # queued in another application
    _target_mouse(poller, input_state_module._RI_MOUSE_LEFT_BUTTON_DOWN, 4.99)
    _target_mouse(poller, 0, 5., dx=2)
    assert not poller.current_state_snapshot().keys_down
    assert not poller.current_state_snapshot().mouse_buttons_down
    _keyboard_edge(poller, 0x41, 0x1E, up=True, stamp=5.1)
    _keyboard_edge(poller, 0x10, 0x2A, up=True, stamp=5.2)
    _target_mouse(poller, input_state_module._RI_MOUSE_LEFT_BUTTON_UP, 5.3)
    assert not poller.pending_state_events
    _keyboard_edge(poller, 0x41, 0x1E, stamp=5.4)
    assert poller.snapshot().keys_down == ("KEY_A",)


def test_bound_game_release_during_pause_stays_released_and_wheel_residue_isolated(seeded_keyboard_poller):
    poller, backend = seeded_keyboard_poller(target_hwnd=7)
    _keyboard_edge(poller, 0x41, 0x1E, stamp=1.)
    poller.begin_target_pause(2.)
    poller.drain_pending_events_through(2.)
    backend.hwnd = backend.hit_hwnd = 8
    _keyboard_edge(poller, 0x41, 0x1E, up=True, stamp=3.)
    _target_mouse(poller, input_state_module._RI_MOUSE_WHEEL, 3.1, wheel=60)
    backend.hwnd = backend.hit_hwnd = 7
    assert not poller.end_target_pause(timestamp_s=4.).keys_down
    _target_mouse(poller, input_state_module._RI_MOUSE_WHEEL, 4.1, wheel=60)
    assert not poller.pending_state_events
    _target_mouse(poller, input_state_module._RI_MOUSE_WHEEL, 4.2, wheel=60)
    assert poller.snapshot().wheel_delta_y == 1


def test_game_drag_and_background_click_keep_distinct_ownership_across_pause(seeded_keyboard_poller):
    poller, backend = seeded_keyboard_poller(target_hwnd=7)
    backend.cursor = (50, 25)
    _target_mouse(poller, input_state_module._RI_MOUSE_RIGHT_BUTTON_DOWN, 1.)
    poller.begin_target_pause(2.)
    assert len(poller.drain_pending_events_through(2.)) == 1
    backend.hwnd = backend.hit_hwnd = 8
    backend.cursor = (810, 300)
    _target_mouse(poller, input_state_module._RI_MOUSE_LEFT_BUTTON_DOWN, 2.5)
    backend.hwnd = 7  # Alt+Tab returns without putting the cursor back over the window.
    snap = poller.end_target_pause(timestamp_s=3.)
    assert (snap.cursor_x, snap.cursor_y, snap.mouse_buttons_down) == (50, 25, ("MOUSE_RIGHT",))
    backend.hit_hwnd = 7
    _target_mouse(poller, input_state_module._RI_MOUSE_LEFT_BUTTON_UP, 3.1)
    _target_mouse(poller, input_state_module._RI_MOUSE_RIGHT_BUTTON_UP, 3.2)
    assert [event.timestamp_s for event in poller.pending_state_events] == [3.2]
    assert not poller._button_down_times


def test_bound_controller_remains_excluded_without_losing_prior_game_release(seeded_keyboard_poller):
    poller, backend = seeded_keyboard_poller(target_hwnd=7, excluded={123})
    _keyboard_edge(poller, 0x41, 0x1E, stamp=1.)
    backend.foreground_process = 123
    backend.hwnd = backend.hit_hwnd = 8
    _keyboard_edge(poller, 0x10, 0x2A, stamp=2.)
    _keyboard_edge(poller, 0x41, 0x1E, up=True, stamp=2.1)
    backend.foreground_process = 999
    backend.hwnd = backend.hit_hwnd = 7
    _keyboard_edge(poller, 0x10, 0x2A, up=True, stamp=2.2)
    assert [(e.timestamp_s, e.keys_down) for e in poller.pending_state_events] == [(1., ("KEY_A",)), (2.1, ())]


@pytest.mark.parametrize("same_tick", (False, True))
def test_late_keyboard_release_does_not_read_future_async_repress(seeded_keyboard_poller, same_tick):
    poller, backend = seeded_keyboard_poller()
    # By the time the first older UP callback is dispatched, asynchronous OS
    # state already reflects a later A press. Replaying must use only the FIFO.
    backend.keys_down = {0x41}
    stamps = [7.] * 4 if same_tick else [7., 7.001, 7.002, 7.003]
    states = []
    for up, stamp in zip((False, True, False, True), stamps):
        _keyboard_edge(poller, 0x41, 0x1E, up=up, stamp=stamp)
        states.append(set(poller.keys_down))
    assert states == [{"KEY_A"}, set(), {"KEY_A"}, set()]
    events = tuple(poller.pending_state_events)
    assert [event.capture_reason for event in events] == ["key_press", "key_release"] * 2
    assert [event.keys_down for event in events] == [("KEY_A",), (), ("KEY_A",), ()]
    assert [event.timestamp_s for event in events] == stamps
    assert poller.keyboard_event_count == 4


@pytest.mark.parametrize("repeat_before_release", (False, True))
def test_initial_ordinary_hold_releases_without_new_async_query(seeded_keyboard_poller, repeat_before_release):
    poller, backend = seeded_keyboard_poller({0x41})
    assert poller.snapshot(timestamp_s=0.).keys_down == ("KEY_A",)
    assert (0x41, -1, 0) in poller.physical_keys_down
    if repeat_before_release:
        _keyboard_edge(poller, 0x41, 0x1E)
        _keyboard_edge(poller, 0x41, 0x1E)
        assert not poller.pending_state_events
    backend.keys_down = {0x41}  # newer state must not veto this source-time UP
    _keyboard_edge(poller, 0x41, 0x1E, up=True)
    assert poller.keys_down == set()
    assert poller.physical_keys_down == {}
    assert [event.capture_reason for event in poller.pending_state_events] == ["key_release"]


_MODIFIER_CASES = (
    (0x10, "KEY_SHIFT", 0xA0, 0xA1, 0x2A, 0x36, 0),
    (0x11, "KEY_CTRL", 0xA2, 0xA3, 0x1D, 0x1D, input_state_module._RI_KEY_E0),
    (0x12, "KEY_ALT", 0xA4, 0xA5, 0x38, 0x38, input_state_module._RI_KEY_E0),
)


@pytest.mark.parametrize("generic,key,left,right,left_scan,right_scan,right_flags", _MODIFIER_CASES)
def test_initial_two_modifier_sides_release_independently(
    seeded_keyboard_poller, generic, key, left, right, left_scan, right_scan, right_flags,
):
    poller, backend = seeded_keyboard_poller({generic, left, right})
    assert left in backend.queries and right in backend.queries
    assert poller.keys_down == {key}
    _keyboard_edge(poller, generic, left_scan, up=True)
    assert poller.keys_down == {key} and not poller.pending_state_events
    _keyboard_edge(poller, generic, right_scan, right_flags, up=True)
    assert poller.keys_down == set() and poller.physical_keys_down == {}
    assert [event.capture_reason for event in poller.pending_state_events] == ["key_release"]


@pytest.mark.parametrize("initial_left", (False, True))
@pytest.mark.parametrize("generic,key,left,right,left_scan,right_scan,right_flags", _MODIFIER_CASES)
def test_modifier_aliases_and_repeat_down_share_one_physical_identity(
    seeded_keyboard_poller, initial_left, generic, key, left, right, left_scan, right_scan, right_flags,
):
    poller, _backend = seeded_keyboard_poller({generic, left} if initial_left else ())
    _keyboard_edge(poller, generic, left_scan)
    _keyboard_edge(poller, left, 0)  # same side, explicit VK form: autorepeat
    _keyboard_edge(poller, right, 0)
    assert len(poller.physical_keys_down) == 2
    _keyboard_edge(poller, left, 0, up=True)
    assert poller.keys_down == {key}
    _keyboard_edge(poller, generic, right_scan, right_flags, up=True)
    assert poller.keys_down == set() and poller.physical_keys_down == {}
    expected = ["key_release"] if initial_left else ["key_press", "key_release"]
    assert [event.capture_reason for event in poller.pending_state_events] == expected


@pytest.mark.parametrize("generic,key,left,right,left_scan,right_scan,right_flags", _MODIFIER_CASES)
def test_suppressed_modifier_alias_release_does_not_create_an_orphan_event(
    seeded_keyboard_poller, generic, key, left, right, left_scan, right_scan, right_flags,
):
    poller, backend = seeded_keyboard_poller(excluded={123})
    backend.foreground_process = 123
    _keyboard_edge(poller, generic, left_scan)
    assert poller.keys_down == {key} and not poller.pending_state_events
    backend.foreground_process = 999
    _keyboard_edge(poller, left, 0, up=True)
    assert poller.keys_down == set() and not poller.pending_state_events
    assert poller.suppressed_physical_keys == set()
    _keyboard_edge(poller, right, 0)
    _keyboard_edge(poller, generic, right_scan, right_flags, up=True)
    assert [event.capture_reason for event in poller.pending_state_events] == ["key_press", "key_release"]


@pytest.mark.parametrize("vk", [0x31, 0x32, 0x33, 0x34, 0x0D, 0x1B, 0x25, 0x26, 0x27, 0x28])
def test_overlay_key_does_not_leak_into_game_snapshots_or_later_events(seeded_keyboard_poller, vk):
    poller, backend = seeded_keyboard_poller(excluded={123})
    poller.key_by_vk[vk] = "KEY_OVERLAY"
    _keyboard_edge(poller, 0x41, 0x1E, stamp=1.)
    assert poller.snapshot().keys_down == ("KEY_A",)
    backend.foreground_process = 123
    _keyboard_edge(poller, vk, 1, stamp=2.)
    _keyboard_edge(poller, 0x41, 0x1E, stamp=2.1)  # Game hold auto-repeats over UI.
    assert poller.keys_down == {"KEY_A", "KEY_OVERLAY"}
    assert not poller.pending_state_events
    assert poller.current_state_snapshot().keys_down == ("KEY_A",)
    assert poller.snapshot().keys_down == ("KEY_A",)
    assert poller.discard_pending_events(timestamp_s=2.2).keys_down == ("KEY_A",)

    # The wheel closes before the number/confirmation key has been released.
    backend.foreground_process = 999
    _keyboard_edge(poller, vk, 1, stamp=2.3)
    _keyboard_edge(poller, 0x41, 0x1E, up=True, stamp=2.4)
    _keyboard_edge(poller, 0x41, 0x1E, stamp=2.5)
    _keyboard_edge(poller, vk, 1, up=True, stamp=2.6)
    assert [(item.capture_reason, item.keys_down) for item in poller.pending_state_events] == [
        ("key_release", ()), ("key_press", ("KEY_A",))]
    assert poller.keys_down == {"KEY_A"} and not poller.suppressed_physical_keys
    # The same number key is a legitimate game input on its next press.
    _keyboard_edge(poller, vk, 1, stamp=2.7)
    assert poller.pending_state_events[-1].keys_down == ("KEY_A", "KEY_OVERLAY")


def test_controller_mouse_hold_hidden_but_existing_game_button_stays_visible(seeded_keyboard_poller):
    poller, backend = seeded_keyboard_poller(excluded={123})

    def click(flags, stamp):
        poller._on_raw_mouse(event_timestamp_s=stamp, dx=0, dy=0, button_flags=flags, button_data=0)

    click(input_state_module._RI_MOUSE_RIGHT_BUTTON_DOWN, 1.)
    backend.point_process = 123  # Hit the overlay before focus transfers.
    click(input_state_module._RI_MOUSE_LEFT_BUTTON_DOWN, 2.)
    assert poller.mouse_buttons_down == {"MOUSE_LEFT", "MOUSE_RIGHT"}
    assert poller.current_state_snapshot().mouse_buttons_down == ("MOUSE_RIGHT",)
    assert poller.discard_pending_events(timestamp_s=2.1).mouse_buttons_down == ("MOUSE_RIGHT",)
    assert poller.snapshot().mouse_buttons_down == ("MOUSE_RIGHT",)
    backend.point_process = 999
    _keyboard_edge(poller, 0x41, 0x1E, stamp=2.2)
    click(input_state_module._RI_MOUSE_LEFT_BUTTON_UP, 2.3)
    assert poller.snapshot().mouse_buttons_down == ("MOUSE_RIGHT",)
    assert not poller.pending_state_events and not poller.suppressed_mouse_buttons
    click(input_state_module._RI_MOUSE_LEFT_BUTTON_DOWN, 2.4)
    assert poller.snapshot().mouse_buttons_down == ("MOUSE_LEFT", "MOUSE_RIGHT")


def test_game_key_released_over_wheel_keeps_its_time_and_game_cursor(seeded_keyboard_poller):
    poller, backend = seeded_keyboard_poller(excluded={123})
    poller.key_by_vk[0x27] = "KEY_RIGHT"
    backend.cursor = (-210, 470)
    _keyboard_edge(poller, 0x27, 0x4D, stamp=1.)
    backend.cursor = (-180, 500)
    assert poller.current_state_snapshot().cursor_x == -180
    backend.foreground_process = 123
    backend.cursor = (912, 438)
    _keyboard_edge(poller, 0x27, 0x4D, stamp=1.04)  # auto-repeat of the same hold
    _keyboard_edge(poller, 0x41, 0x1E, stamp=1.07)  # editor key, not a game action
    _keyboard_edge(poller, 0x27, 0x4D, stamp=1.1, up=True)
    _keyboard_edge(poller, 0x27, 0x4D, stamp=1.12, up=True)  # orphan
    assert poller.keys_down == {"KEY_A"}
    assert poller.current_state_snapshot().keys_down == ()
    assert poller.current_state_snapshot().cursor_x == -180
    backend.foreground_process = 999
    backend.cursor = (321, 456)
    _keyboard_edge(poller, 0x41, 0x1E, stamp=1.14, up=True)
    edges = poller.drain_pending_events_through(1.2)
    assert [(e.timestamp_s, e.capture_reason, e.keys_down, e.cursor_x, e.cursor_y) for e in edges] == [
        (1., "key_press", ("KEY_RIGHT",), -210, 470), (1.1, "key_release", (), -180, 500)]
    assert poller.current_state_snapshot().cursor_x == 321
    assert not poller.suppressed_physical_keys and not poller.physical_keys_down


@pytest.mark.parametrize("hit_before_focus", [False, True])
def test_game_mouse_release_over_wheel_freezes_game_cursor_across_boundaries(
    seeded_keyboard_poller, hit_before_focus,
):
    poller, backend = seeded_keyboard_poller(excluded={123})

    def mouse(flags, t):
        poller._on_raw_mouse(event_timestamp_s=t, dx=3, dy=0, button_flags=flags, button_data=0)

    backend.cursor = (50, 25)
    mouse(input_state_module._RI_MOUSE_LEFT_BUTTON_DOWN, 1.)
    backend.cursor = (60, 30)
    mouse(0, 1.1)  # last real drag point before the wheel
    if hit_before_focus:
        backend.point_process = 123
    else:
        backend.foreground_process = 123
    backend.cursor = (810, 460)
    mouse(0, 1.15)
    mouse(input_state_module._RI_MOUSE_RIGHT_BUTTON_DOWN, 1.16)
    mouse(input_state_module._RI_MOUSE_LEFT_BUTTON_UP, 1.17)
    assert poller.mouse_buttons_down == {"MOUSE_RIGHT"}
    assert poller.current_state_snapshot().mouse_buttons_down == ()
    edges = poller.drain_pending_events_through(1.18)
    assert [(e.timestamp_s, e.capture_reason, e.cursor_x, e.cursor_y) for e in edges] == [
        (1., "mouse_press", 50, 25), (1.1, "mouse_drag", 60, 30), (1.17, "mouse_release", 60, 30)]
    backend.cursor = (800, 450)
    for state in (poller.current_state_snapshot(), poller.snapshot(), poller.discard_pending_events(timestamp_s=1.2)):
        assert (state.cursor_x, state.cursor_y, state.mouse_buttons_down) == (60, 30, ())
    backend.foreground_process = backend.point_process = 999
    mouse(input_state_module._RI_MOUSE_RIGHT_BUTTON_UP, 1.3)
    assert not poller.pending_state_events
    backend.cursor = (90, 45)
    mouse(0, 1.4)
    assert poller.snapshot().cursor_x == 90


def test_game_modifier_released_inside_wheel_does_not_release_its_ui_alias(seeded_keyboard_poller):
    poller, backend = seeded_keyboard_poller({0x10, 0xA0}, excluded={123})
    poller.discard_pending_events(timestamp_s=0.)
    backend.foreground_process = 123
    _keyboard_edge(poller, 0xA1, 0, stamp=.1)
    _keyboard_edge(poller, 0x10, 0x2A, up=True, stamp=.2)
    assert poller.keys_down == {"KEY_SHIFT"}
    assert poller.current_state_snapshot().keys_down == ()
    assert [(e.timestamp_s, e.capture_reason) for e in poller.pending_state_events] == [(.2, "key_release")]
    backend.foreground_process = 999
    _keyboard_edge(poller, 0xA1, 0, up=True, stamp=.3)
    assert not poller.keys_down and not poller.suppressed_physical_keys
    assert len(poller.pending_state_events) == 1


@pytest.mark.parametrize("generic,key,left,right,left_scan,right_scan,right_flags", _MODIFIER_CASES)
def test_ui_modifier_cannot_mask_game_side_transitions(
    seeded_keyboard_poller, generic, key, left, right, left_scan, right_scan, right_flags,
):
    poller, backend = seeded_keyboard_poller(excluded={123})
    backend.foreground_process = 123
    _keyboard_edge(poller, left, 0)
    backend.foreground_process = 999
    _keyboard_edge(poller, right, 0)
    assert poller.current_state_snapshot().keys_down == (key,)
    _keyboard_edge(poller, generic, right_scan, right_flags, up=True)
    assert poller.keys_down == {key} and poller.current_state_snapshot().keys_down == ()
    _keyboard_edge(poller, generic, left_scan, up=True)
    assert [(event.capture_reason, event.keys_down) for event in poller.pending_state_events] == [
        ("key_press", (key,)), ("key_release", ())]


def test_raw_input_poller_discard_pending_events_keeps_only_current_hold_state():
    # 初始化/暂停边界清理旧边缘后，应保留当前按住态并清除旧滚轮余数。
    poller = input_state_module.WindowsRawInputStatePoller.__new__(
        input_state_module.WindowsRawInputStatePoller
    )
    poller.cursor_backend = FakeInputBackend(keys_down=set(), cursor=(45, 67))
    poller.keys_down = {"KEY_A"}
    poller.mouse_buttons_down = {"MOUSE_LEFT"}
    poller.wheel_raw_delta_x = 30
    poller.wheel_raw_delta_y = -60
    poller.pending_state_events = input_state_module.deque(
        [
            input_state_module.RawInputStateEvent(keys_down=(), mouse_buttons_down=()),
            input_state_module.RawInputStateEvent(
                keys_down=("KEY_A",),
                mouse_buttons_down=("MOUSE_LEFT",),
                wheel_delta_y=1,
            ),
        ]
    )
    poller._error = None
    poller._lock = threading.Lock()

    snapshot = poller.discard_pending_events(timestamp_s=3.0)

    assert snapshot == GuiInputSnapshot(
        timestamp_s=3.0,
        cursor_x=45,
        cursor_y=67,
        keys_down=("KEY_A",),
        mouse_buttons_down=("MOUSE_LEFT",),
    )
    assert not poller.pending_state_events
    assert poller.wheel_raw_delta_x == 0
    assert poller.wheel_raw_delta_y == 0


def test_raw_input_poller_keeps_wheel_after_earlier_button_edge():
    # 鼠标按下先发生、滚轮后发生且都早于 snapshot 时，两者仍必须按 FIFO 分属连续快照。
    poller = input_state_module.WindowsRawInputStatePoller.__new__(
        input_state_module.WindowsRawInputStatePoller
    )
    poller.cursor_backend = FakeInputBackend(keys_down=set(), cursor=(17, 29))
    poller.key_by_vk = {}
    poller.keys_down = set()
    poller.mouse_buttons_down = set()
    poller.wheel_raw_delta_x = 0
    poller.wheel_raw_delta_y = 0
    poller.pending_state_events = input_state_module.deque()
    poller.event_count = 0
    poller.keyboard_event_count = 0
    poller.mouse_event_count = 0
    poller._error = None
    poller._lock = threading.Lock()

    poller._on_raw_mouse(
        event_timestamp_s=15.0,
        dx=0,
        dy=0,
        button_flags=input_state_module._RI_MOUSE_LEFT_BUTTON_DOWN,
        button_data=0,
    )
    poller._on_raw_mouse(
        event_timestamp_s=16.0,
        dx=0,
        dy=0,
        button_flags=input_state_module._RI_MOUSE_WHEEL,
        button_data=120,
    )

    pressed = poller.snapshot(timestamp_s=1.0)
    scrolled = poller.snapshot(timestamp_s=2.0)

    assert pressed.mouse_buttons_down == ("MOUSE_LEFT",)
    assert pressed.wheel_delta_y == 0
    assert scrolled.mouse_buttons_down == ("MOUSE_LEFT",)
    assert scrolled.wheel_delta_y == 1


def test_raw_input_poller_excludes_controller_foreground_input_without_orphan_release():
    # 工作台浮层中的按下和释放都只更新真实保持态，不能进入目标应用训练事件队列。
    backend = ForegroundInputBackend(
        keys_down=set(),
        cursor=(20, 30),
        foreground_process_id=123,
    )
    poller = input_state_module.WindowsRawInputStatePoller.__new__(
        input_state_module.WindowsRawInputStatePoller
    )
    poller.cursor_backend = backend
    poller.key_by_vk = {0x41: "KEY_A"}
    poller.keys_down = set()
    poller.physical_keys_down = {}
    poller.mouse_buttons_down = set()
    poller.wheel_raw_delta_x = 0
    poller.wheel_raw_delta_y = 0
    poller.pending_state_events = input_state_module.deque()
    poller.event_count = 0
    poller.keyboard_event_count = 0
    poller.mouse_event_count = 0
    poller._error = None
    poller._lock = threading.Lock()
    poller.excluded_foreground_process_ids = frozenset({123})
    poller.suppressed_physical_keys = set()
    poller.suppressed_mouse_buttons = set()

    # 按下发生在工作台前台，不进入队列。
    poller._on_raw_keyboard(
        event_timestamp_s=17.0,
        vkey=0x41,
        make_code=0x1E,
        flags=0,
        message=input_state_module._WM_KEYDOWN,
    )
    assert poller.keys_down == {"KEY_A"}
    assert not poller.pending_state_events

    # 焦点切回目标应用后才到达 release，也必须跟随同一次被排除按下共同忽略。
    backend.foreground_process = 999
    poller._on_raw_keyboard(
        event_timestamp_s=18.0,
        vkey=0x41,
        make_code=0x1E,
        flags=input_state_module._RI_KEY_BREAK,
        message=input_state_module._WM_KEYUP,
    )
    assert poller.keys_down == set()
    assert not poller.pending_state_events

    # 下一次真正发生在目标应用中的按下恢复正常采集。
    poller._on_raw_keyboard(
        event_timestamp_s=19.0,
        vkey=0x41,
        make_code=0x1E,
        flags=0,
        message=input_state_module._WM_KEYDOWN,
    )
    assert poller.snapshot().keys_down == ("KEY_A",)


def test_raw_input_poller_excludes_first_mouse_click_by_target_window_process():
    # 鼠标按下消息到达时游戏仍可能是前台；命中录制器侧栏的首次点击也必须完整排除。
    backend = ForegroundInputBackend(
        keys_down=set(),
        cursor=(20, 30),
        foreground_process_id=999,
        point_process_id=123,
    )
    poller = input_state_module.WindowsRawInputStatePoller.__new__(
        input_state_module.WindowsRawInputStatePoller
    )
    poller.cursor_backend = backend
    poller.key_by_vk = {}
    poller.keys_down = set()
    poller.physical_keys_down = {}
    poller.mouse_buttons_down = set()
    poller.wheel_raw_delta_x = 0
    poller.wheel_raw_delta_y = 0
    poller.pending_state_events = input_state_module.deque()
    poller.event_count = 0
    poller.keyboard_event_count = 0
    poller.mouse_event_count = 0
    poller._error = None
    poller._lock = threading.Lock()
    poller.excluded_foreground_process_ids = frozenset({123})
    poller.suppressed_physical_keys = set()
    poller.suppressed_mouse_buttons = set()

    poller._on_raw_mouse(
        event_timestamp_s=20.0,
        dx=0,
        dy=0,
        button_flags=input_state_module._RI_MOUSE_LEFT_BUTTON_DOWN,
        button_data=0,
    )
    assert poller.mouse_buttons_down == {"MOUSE_LEFT"}
    assert not poller.pending_state_events

    # UI 在 release 前关闭也不能留下一个孤立的目标应用 release。
    backend.point_process = 999
    poller._on_raw_mouse(
        event_timestamp_s=21.0,
        dx=0,
        dy=0,
        button_flags=input_state_module._RI_MOUSE_LEFT_BUTTON_UP,
        button_data=0,
    )
    assert poller.mouse_buttons_down == set()
    assert not poller.pending_state_events

    # 下一次确实命中目标应用的点击恢复正常采集。
    poller._on_raw_mouse(
        event_timestamp_s=22.0,
        dx=0,
        dy=0,
        button_flags=input_state_module._RI_MOUSE_LEFT_BUTTON_DOWN,
        button_data=0,
    )
    assert poller.snapshot().mouse_buttons_down == ("MOUSE_LEFT",)


def test_raw_input_poller_close_can_retry_after_thread_timeout():
    # 首次 join 超时不能把 poller 标记为 closed，否则稍后无法再次回收仍占用 Win32 资源的线程。
    poller = input_state_module.WindowsRawInputStatePoller.__new__(
        input_state_module.WindowsRawInputStatePoller
    )
    poller._closed = False
    poller._stop_event = threading.Event()
    thread = EventuallyStoppingThread()
    poller._started_threads = [thread]

    try:
        poller.close()
    except RuntimeError as exc:
        assert "did not stop" in str(exc)
    else:
        raise AssertionError("first close must report the simulated thread timeout")

    assert poller._closed is False
    assert poller._stop_event.is_set()

    # 第二次 close 再次 join；线程本轮退出后，closed 状态才可以发布。
    poller.close()
    assert poller._closed is True
    assert thread.join_count == 2


class FakeInputBackend:
    def __init__(self, *, keys_down, cursor):
        self.keys_down = set(keys_down)
        self.cursor = cursor

    def key_is_down(self, vk: int) -> bool:
        return int(vk) in self.keys_down

    def cursor_pos(self) -> tuple[int, int]:
        return self.cursor


class ForegroundInputBackend(FakeInputBackend):
    """为前台进程过滤测试补充可切换的窗口所属 PID。"""

    def __init__(
        self,
        *,
        keys_down,
        cursor,
        foreground_process_id,
        point_process_id=None,
    ):
        super().__init__(keys_down=keys_down, cursor=cursor)
        self.foreground_process = int(foreground_process_id)
        self.point_process = (
            int(foreground_process_id)
            if point_process_id is None
            else int(point_process_id)
        )

    def foreground_process_id(self) -> int:
        return self.foreground_process

    def window_process_id_at_point(self, _x: int, _y: int) -> int:
        return self.point_process


class EventuallyStoppingThread:
    name = "eventually-stopping-raw-input-thread"

    def __init__(self):
        self.join_count = 0

    def join(self, timeout=None):
        self.join_count += 1

    def is_alive(self):
        return self.join_count < 2


class FakeRawInputUser32:
    def __init__(self, payload: bytes):
        self.payload = payload

    def GetRawInputData(self, _lparam, _command, target, size_ptr, _header_size):
        size_ptr._obj.value = len(self.payload)
        if target:
            ctypes.memmove(target, self.payload, len(self.payload))
        return len(self.payload)


class ShortReadRawInputUser32(FakeRawInputUser32):
    def GetRawInputData(self, _lparam, _command, target, size_ptr, _header_size):
        size_ptr._obj.value = len(self.payload)
        if target:
            ctypes.memmove(target, self.payload, len(self.payload) - 1)
            return len(self.payload) - 1
        return 0
