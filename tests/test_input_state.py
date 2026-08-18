import ctypes

import threading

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
        on_keyboard=lambda **event: events.append(("keyboard", event)),
        on_mouse=lambda **event: events.append(("mouse", event)),
    )

    assert events == [
        (
            "keyboard",
            {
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
        on_keyboard=lambda **event: events.append(("keyboard", event)),
        on_mouse=lambda **event: events.append(("mouse", event)),
    )

    assert events == []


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
        dx=0,
        dy=0,
        button_flags=input_state_module._RI_MOUSE_LEFT_BUTTON_DOWN,
        button_data=0,
    )
    poller.cursor_backend.cursor = (31, 41)
    poller._on_raw_mouse(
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


def test_raw_input_poller_coalesces_pending_drag_motion_to_latest_cursor():
    # 拖拽移动包可能远快于截图；尚未消费的连续移动只保留最新端点，但 release 仍单独排队。
    poller = input_state_module.WindowsRawInputStatePoller.__new__(
        input_state_module.WindowsRawInputStatePoller
    )
    poller.cursor_backend = FakeInputBackend(keys_down=set(), cursor=(10, 10))
    poller.key_by_vk = {}
    poller.keys_down = set()
    poller.mouse_buttons_down = {"MOUSE_LEFT"}
    poller.wheel_raw_delta_x = 0
    poller.wheel_raw_delta_y = 0
    poller.pending_state_events = input_state_module.deque()
    poller.event_count = 0
    poller.keyboard_event_count = 0
    poller.mouse_event_count = 0
    poller._error = None
    poller._lock = threading.Lock()

    poller.cursor_backend.cursor = (20, 25)
    poller._on_raw_mouse(dx=10, dy=15, button_flags=0, button_data=0)
    poller.cursor_backend.cursor = (40, 45)
    poller._on_raw_mouse(dx=20, dy=20, button_flags=0, button_data=0)

    assert len(poller.pending_state_events) == 1

    dragged = poller.snapshot()
    assert dragged.capture_reason == "mouse_drag"
    assert dragged.mouse_buttons_down == ("MOUSE_LEFT",)
    assert (dragged.cursor_x, dragged.cursor_y) == (40, 45)


def test_raw_input_snapshot_uses_event_arrival_timestamp(monkeypatch):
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

    monkeypatch.setattr(input_state_module.time, "perf_counter", lambda: 12.345)
    poller._on_raw_mouse(
        dx=0,
        dy=0,
        button_flags=input_state_module._RI_MOUSE_LEFT_BUTTON_DOWN,
        button_data=0,
    )

    assert poller.snapshot().timestamp_s == 12.345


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
        vkey=0x10, make_code=0x2A, flags=0, message=input_state_module._WM_KEYDOWN
    )
    poller._on_raw_keyboard(
        vkey=0x10, make_code=0x36, flags=0, message=input_state_module._WM_KEYDOWN
    )
    poller._on_raw_keyboard(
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
        vkey=0x10,
        make_code=0x2A,
        flags=input_state_module._RI_KEY_BREAK,
        message=input_state_module._WM_KEYUP,
    )

    assert poller.keys_down == set()
    assert poller.snapshot(timestamp_s=1.0).keys_down == ()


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
        dx=0,
        dy=0,
        button_flags=input_state_module._RI_MOUSE_LEFT_BUTTON_DOWN,
        button_data=0,
    )
    poller._on_raw_mouse(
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
        vkey=0x41,
        make_code=0x1E,
        flags=input_state_module._RI_KEY_BREAK,
        message=input_state_module._WM_KEYUP,
    )
    assert poller.keys_down == set()
    assert not poller.pending_state_events

    # 下一次真正发生在目标应用中的按下恢复正常采集。
    poller._on_raw_keyboard(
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
        dx=0,
        dy=0,
        button_flags=input_state_module._RI_MOUSE_LEFT_BUTTON_UP,
        button_data=0,
    )
    assert poller.mouse_buttons_down == set()
    assert not poller.pending_state_events

    # 下一次确实命中目标应用的点击恢复正常采集。
    poller._on_raw_mouse(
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
