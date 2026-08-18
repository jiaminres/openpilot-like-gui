from __future__ import annotations

import ctypes
import ctypes.wintypes
import sys
import threading
import time
from collections import deque
from collections.abc import Collection, Mapping
from dataclasses import dataclass

# Raw Input 鼠标按钮输出使用 MOUSE_* 名称，这里定义稳定排序顺序。
RAW_INPUT_MOUSE_BUTTON_ORDER = (
    "MOUSE_LEFT",
    "MOUSE_RIGHT",
    "MOUSE_MIDDLE",
    "MOUSE_X1",
    "MOUSE_X2",
)

# GetAsyncKeyState 使用的鼠标虚拟键；用于在 Raw Input 注册前恢复已经按住的按钮状态。
RAW_INPUT_MOUSE_BUTTON_VK = {
    "MOUSE_LEFT": 0x01,
    "MOUSE_RIGHT": 0x02,
    "MOUSE_MIDDLE": 0x04,
    "MOUSE_X1": 0x05,
    "MOUSE_X2": 0x06,
}

# 以下常量来自 Win32 消息、Raw Input 和窗口创建 API。
_WM_INPUT = 0x00FF
_WM_KEYDOWN = 0x0100
_WM_KEYUP = 0x0101
_WM_SYSKEYDOWN = 0x0104
_WM_SYSKEYUP = 0x0105
_RID_INPUT = 0x10000003
_RIDEV_INPUTSINK = 0x00000100
_RIDEV_REMOVE = 0x00000001
_RIM_TYPEMOUSE = 0
_RIM_TYPEKEYBOARD = 1
_RI_KEY_BREAK = 0x0001
_RI_KEY_E0 = 0x0002
_RI_KEY_E1 = 0x0004
_RI_MOUSE_LEFT_BUTTON_DOWN = 0x0001
_RI_MOUSE_LEFT_BUTTON_UP = 0x0002
_RI_MOUSE_RIGHT_BUTTON_DOWN = 0x0004
_RI_MOUSE_RIGHT_BUTTON_UP = 0x0008
_RI_MOUSE_MIDDLE_BUTTON_DOWN = 0x0010
_RI_MOUSE_MIDDLE_BUTTON_UP = 0x0020
_RI_MOUSE_BUTTON_4_DOWN = 0x0040
_RI_MOUSE_BUTTON_4_UP = 0x0080
_RI_MOUSE_BUTTON_5_DOWN = 0x0100
_RI_MOUSE_BUTTON_5_UP = 0x0200
_RI_MOUSE_WHEEL = 0x0400
_RI_MOUSE_HWHEEL = 0x0800
# WINDOWS_WHEEL_DELTA 是 Win32 定义的一格标准滚轮增量；它是事件尺度，不是像素距离。
WINDOWS_WHEEL_DELTA = 120
_PM_REMOVE = 0x0001
_WS_OVERLAPPED = 0x00000000
_WS_OVERLAPPEDWINDOW = 0x00CF0000
_SW_SHOWNORMAL = 1

# Raw Input 边缘必须逐项保留，但持续消费跟不上时应明确停止，而不是让 deque 无限增长直至 OOM。
MAX_PENDING_RAW_INPUT_EVENTS = 4096


def consume_windows_wheel_delta(raw_delta: int) -> tuple[int, int]:
    """从累计 Win32 原始滚轮量中取出完整 detent，并返回尚不足一格的有符号余数。"""

    # magnitude_detents 只按绝对值计算完整格数，避免负数 // 运算向负无穷取整。
    magnitude_detents = abs(int(raw_delta)) // WINDOWS_WHEEL_DELTA

    # detents 恢复原始方向；不足 120 的输入不会提前四舍五入成一格。
    detents = magnitude_detents if raw_delta >= 0 else -magnitude_detents

    # remainder 保留给后续 Raw Input 事件，多个高精度小增量最终可以合成完整 detent。
    remainder = int(raw_delta) - detents * WINDOWS_WHEEL_DELTA
    return detents, remainder


def pressed_input_state_from_backend(
    backend: WindowsAsyncInputStateBackend,
    *,
    key_by_vk: Mapping[int, str],
) -> tuple[set[str], set[str]]:
    """读取 Raw Input 注册时已经处于按下状态的 canonical 键盘键和鼠标按钮。"""

    # 一个 canonical 修饰键可能对应多个 VK；set 自动合并重复名称。
    keys_down = {
        str(key_name)
        for virtual_key, key_name in key_by_vk.items()
        if backend.key_is_down(int(virtual_key))
    }

    # 鼠标按钮不属于键盘 keymap，使用固定 Win32 VK 表单独查询。
    mouse_buttons_down = {
        button_name
        for button_name, virtual_key in RAW_INPUT_MOUSE_BUTTON_VK.items()
        if backend.key_is_down(virtual_key)
    }

    # 返回可变 set，消息线程后续直接在相同对象上应用 down/up 边缘。
    return keys_down, mouse_buttons_down


@dataclass(frozen=True, slots=True)
class GuiInputSnapshot:
    # timestamp_s 是采样时间，使用秒为单位的单调时间。
    timestamp_s: float

    # cursor_x/cursor_y 是屏幕坐标系中的鼠标位置。
    cursor_x: int
    cursor_y: int

    # keys_down 是当前保持按下的 GUI 键名集合。
    keys_down: tuple[str, ...] = ()

    # mouse_buttons_down 是当前保持按下的鼠标按钮集合。
    mouse_buttons_down: tuple[str, ...] = ()

    # wheel_delta_x/y 是自上一个 snapshot 起累计完成的整数滚轮格数；不足一格的原始余数留在 poller 内。
    wheel_delta_x: int = 0
    wheel_delta_y: int = 0

    # capture_reason 标记触发本快照的 Raw Input 边缘；普通即时状态查询时为 None。
    capture_reason: str | None = None


@dataclass(frozen=True, slots=True)
class RawInputStateEvent:
    """保存一次不可丢失的键鼠保持态边缘或完整滚轮增量。"""

    # keys_down 是该 Raw Input 边缘发生后完整的键盘保持态。
    keys_down: tuple[str, ...]

    # mouse_buttons_down 是该边缘发生后完整的鼠标按钮保持态。
    mouse_buttons_down: tuple[str, ...]

    # timestamp_s 是 Raw Input 回调观察到该事件的单调时间，不能用稍后的消费时间替代。
    timestamp_s: float = 0.0

    # capture_reason 区分按下、释放、拖拽和滚轮，供录制器写入输入观察元数据。
    capture_reason: str = "input_event"

    # cursor 保存事件发生瞬间的坐标；键盘事件没有专用坐标时为 None。
    cursor: tuple[int, int] | None = None

    # wheel_delta_x/y 保存该事件发生时已经凑满 120 原始单位的整数滚轮格数。
    wheel_delta_x: int = 0
    wheel_delta_y: int = 0


class WindowsAsyncInputStateBackend:
    def __init__(self):
        # GetAsyncKeyState/GetCursorPos 只在 Windows 可用。
        if sys.platform != "win32":
            raise OSError("WindowsAsyncInputStateBackend is only available on Windows")

        # user32 提供键鼠状态查询 API。
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)

        class POINT(ctypes.Structure):
            # POINT 是 Win32 GetCursorPos 输出结构。
            _fields_ = (("x", ctypes.c_long), ("y", ctypes.c_long))

        # 保存 POINT 类型，cursor_pos 每次创建实例接收坐标。
        self.POINT = POINT

        # 显式声明 Win32 签名，避免 ctypes 默认 int 转换在不同 Python 架构下产生不确定行为。
        self.user32.GetAsyncKeyState.argtypes = (ctypes.c_int,)
        self.user32.GetAsyncKeyState.restype = ctypes.c_short
        self.user32.GetCursorPos.argtypes = (ctypes.POINTER(POINT),)
        self.user32.GetCursorPos.restype = ctypes.wintypes.BOOL
        self.user32.WindowFromPoint.argtypes = (POINT,)
        self.user32.WindowFromPoint.restype = ctypes.wintypes.HWND
        self.user32.GetForegroundWindow.argtypes = ()
        self.user32.GetForegroundWindow.restype = ctypes.wintypes.HWND
        self.user32.GetWindowThreadProcessId.argtypes = (
            ctypes.wintypes.HWND,
            ctypes.POINTER(ctypes.wintypes.DWORD),
        )
        self.user32.GetWindowThreadProcessId.restype = ctypes.wintypes.DWORD

    def key_is_down(self, vk: int) -> bool:
        # 最高位 0x8000 表示该 VK 当前处于按下状态。
        return bool(self.user32.GetAsyncKeyState(int(vk)) & 0x8000)

    def cursor_pos(self) -> tuple[int, int]:
        # GetCursorPos 写入 POINT 结构。
        point = self.POINT()
        if not self.user32.GetCursorPos(ctypes.byref(point)):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(point.x), int(point.y)

    def foreground_process_id(self) -> int | None:
        """返回当前前台窗口所属进程；桌面暂时没有前台窗口时返回 None。"""

        # GetForegroundWindow 返回用户正在交互的顶层窗口，而不是 Raw Input hidden window。
        window = self.user32.GetForegroundWindow()
        if not window:
            return None

        # GetWindowThreadProcessId 通过输出参数写回窗口所属 PID。
        process_id = ctypes.wintypes.DWORD(0)
        thread_id = self.user32.GetWindowThreadProcessId(
            window,
            ctypes.byref(process_id),
        )
        if not thread_id or not process_id.value:
            return None
        return int(process_id.value)

    def window_process_id_at_point(self, x: int, y: int) -> int | None:
        """返回屏幕坐标命中的窗口所属 PID；该位置没有窗口时返回 None。"""

        # WindowFromPoint 在焦点真正切换前即可识别鼠标按下命中的录制器浮层。
        window = self.user32.WindowFromPoint(self.POINT(int(x), int(y)))
        if not window:
            return None

        # 子控件和顶层窗口属于同一 GUI 进程，直接查询命中 HWND 即可。
        process_id = ctypes.wintypes.DWORD(0)
        thread_id = self.user32.GetWindowThreadProcessId(
            window,
            ctypes.byref(process_id),
        )
        if not thread_id or not process_id.value:
            return None
        return int(process_id.value)


class WindowsRawInputStatePoller:
    def __init__(
        self,
        *,
        cursor_backend: WindowsAsyncInputStateBackend | None = None,
        key_vk_map: Mapping[str, int] | None = None,
        visible_window: bool = False,
        excluded_foreground_process_ids: Collection[int] | None = None,
    ):
        # Raw Input 消息循环也只支持 Windows。
        if sys.platform != "win32":
            raise OSError("WindowsRawInputStatePoller is only available on Windows")

        # cursor_backend 仍使用 GetCursorPos，Raw Input 本身只提供相对移动和按钮事件。
        self.cursor_backend = cursor_backend or WindowsAsyncInputStateBackend()

        # key_by_vk 是规范化后的 VK -> gui_key 映射。
        self.key_by_vk = _raw_input_key_by_vk(key_vk_map)

        # ------------------------------- 恢复注册前已经按住的输入 -------------------------------
        # Raw Input 只报告注册后的边缘；先查询实时状态，首帧才不会漏掉启动前已经按住的键或按钮。
        initial_keys_down, initial_mouse_buttons_down = (
            pressed_input_state_from_backend(
                self.cursor_backend,
                key_by_vk=self.key_by_vk,
            )
        )

        # keys_down/mouse_buttons_down 后续由 Raw Input 线程在每个 down/up 边缘更新。
        self.keys_down = initial_keys_down
        self.mouse_buttons_down = initial_mouse_buttons_down

        # physical_keys_down 区分左右 Shift/Ctrl/Alt；输出协议仍把它们合并成一个 canonical key。
        self.physical_keys_down: dict[tuple[int, int, int], str] = {}

        # wheel_raw_delta_x/y 只保存尚未凑满一格的 Win32 原始余数；完整 detent 会按时序进入事件队列。
        self.wheel_raw_delta_x = 0
        self.wheel_raw_delta_y = 0

        # pending_state_events 按发生顺序保存键鼠边缘，避免快速按下并释放落在两次 snapshot 之间时被吞掉。
        self.pending_state_events: deque[RawInputStateEvent] = deque()

        # event_count 系列用于调试 Raw Input 是否持续收到键鼠事件。
        self.event_count = 0
        self.keyboard_event_count = 0
        self.mouse_event_count = 0

        # visible_window=True 时显示 Raw Input hidden window，便于调试消息接收。
        self.visible_window = bool(visible_window)

        # excluded_foreground_process_ids 保存录制控制 UI 的进程；操作这些窗口时不生成训练输入边沿。
        excluded_process_ids = set()
        for process_id in excluded_foreground_process_ids or ():
            if isinstance(process_id, bool) or int(process_id) <= 0:
                raise ValueError(
                    "excluded foreground process ids must be positive integers"
                )
            excluded_process_ids.add(int(process_id))
        self.excluded_foreground_process_ids = frozenset(excluded_process_ids)

        # suppressed_* 记住在被排除窗口中开始的按键/鼠标按下，防止焦点切回目标后仅录到孤立 release。
        self.suppressed_physical_keys: set[tuple[int, int, int]] = set()
        self.suppressed_mouse_buttons: set[str] = set()

        # _lock 保护 Raw Input 线程和 snapshot 调用之间的共享状态。
        self._lock = threading.Lock()

        # _event_condition 在新边缘入队时唤醒录制线程，避免无事件期间持续轮询输入状态。
        self._event_condition = threading.Condition(self._lock)

        # _stop_event 通知唯一 Raw Input 消息线程退出。
        self._stop_event = threading.Event()

        # _error 保存消息线程异常，snapshot 时向主线程报告。
        self._error: BaseException | None = None

        # _closed 让 close 幂等，避免构造失败清理和外部 finally 重复 join。
        self._closed = False

        # _ready_event 在同一窗口完成键盘和鼠标注册后置位，构造函数返回时两类输入都已可用。
        self._ready_event = threading.Event()

        # 键盘和鼠标共用一个 Win32 消息队列，跨设备边缘不会被两个 Python 线程的调度顺序重排。
        self._thread = threading.Thread(
            target=self._message_thread,
            kwargs={"devices": ("keyboard", "mouse"), "ready_event": self._ready_event},
            name="windows-raw-input-poller",
            daemon=True,
        )

        # _started_threads 只记录成功启动的线程；构造中途失败时不能 join 尚未启动的 Thread。
        self._started_threads: list[threading.Thread] = []

        # ------------------------------- 启动并校验 Raw Input 线程 -------------------------------
        try:
            # Thread.start 成功后立即登记，后续初始化失败才能可靠 join 已经运行的线程。
            self._thread.start()
            self._started_threads.append(self._thread)

            # 等待同一窗口完成 keyboard/mouse 两个设备类的注册。
            if not self._ready_event.wait(timeout=2.0):
                raise RuntimeError("Windows Raw Input thread did not become ready")

            # 初始化阶段的线程异常在这里同步抛给调用方；读取使用锁与消息线程写入保持一致。
            with self._lock:
                initialization_error = self._error
            if initialization_error is not None:
                raise RuntimeError(
                    "Windows Raw Input initialization failed"
                ) from initialization_error
        except BaseException:
            # 线程启动、窗口创建或任一设备注册失败时，必须回收已经取得的全部 Win32 资源。
            self._stop_threads(raise_if_alive=False)
            raise

    def snapshot(self, *, timestamp_s: float | None = None) -> GuiInputSnapshot:
        # 如果后台线程已经失败，先中止本次采样。
        self._raise_if_failed()

        # Raw Input 鼠标移动是相对量，因此当前绝对坐标仍从 cursor_backend 读取。
        x, y = self.cursor_backend.cursor_pos()
        with self._lock:
            # ------------------------------- 消费最早的键鼠边缘 -------------------------------
            # 有待处理边缘时一次只弹出一个，使快速 click 的 down/up 能落到两个连续录制 snapshot。
            state_event = (
                self.pending_state_events.popleft()
                if self.pending_state_events
                else None
            )

            if state_event is None:
                # 没有边缘积压时输出当前实时保持态。
                keys_down = tuple(sorted(self.keys_down))
                mouse_buttons_down = tuple(
                    sorted(self.mouse_buttons_down, key=_mouse_button_sort_key)
                )
            else:
                # 边缘事件已经保存发生时的完整保持态，不能被后续 release 覆盖。
                keys_down = state_event.keys_down
                mouse_buttons_down = state_event.mouse_buttons_down

                # 鼠标按钮边缘优先使用事件发生瞬间坐标，修正轮询晚到造成的点击/释放位置偏移。
                if state_event.cursor is not None:
                    x, y = state_event.cursor

            # 滚轮量属于产生它的有序事件；没有事件时不能消费后来到达的滚轮并附着到更早边缘。
            wheel_delta_x = 0 if state_event is None else int(state_event.wheel_delta_x)
            wheel_delta_y = 0 if state_event is None else int(state_event.wheel_delta_y)

        # 显式 timestamp_s 只供确定性测试覆盖；生产事件快照使用事件实际到达时间。
        resolved_timestamp_s = (
            float(timestamp_s)
            if timestamp_s is not None
            else time.perf_counter()
            if state_event is None
            else float(state_event.timestamp_s)
        )

        # 返回当前输入快照。
        return GuiInputSnapshot(
            timestamp_s=resolved_timestamp_s,
            cursor_x=int(x),
            cursor_y=int(y),
            keys_down=keys_down,
            mouse_buttons_down=mouse_buttons_down,
            wheel_delta_x=wheel_delta_x,
            wheel_delta_y=wheel_delta_y,
            capture_reason=None if state_event is None else state_event.capture_reason,
        )

    def wait_for_event(self, timeout_s: float) -> bool:
        """等待 Raw Input 边缘入队；返回 False 只表示本次控制轮询窗口内没有事件。"""

        # timeout_s 允许为 0 以执行非阻塞检查，但不能为负。
        timeout = float(timeout_s)
        if timeout < 0:
            raise ValueError("timeout_s cannot be negative")

        # Condition 与事件队列使用同一把锁，检查和等待之间不会丢失 notify。
        with self._event_condition:
            if self._error is not None:
                raise RuntimeError("Windows Raw Input poller failed") from self._error

            if self.pending_state_events:
                return True

            self._event_condition.wait(timeout=timeout)

            if self._error is not None:
                raise RuntimeError("Windows Raw Input poller failed") from self._error

            return bool(self.pending_state_events)

    def discard_pending_events(
        self, *, timestamp_s: float | None = None
    ) -> GuiInputSnapshot:
        """丢弃调用前积压的边缘，并返回此刻真实保持态。"""

        # 后台消息线程失败时不能用清队列掩盖根因。
        self._raise_if_failed()

        # Raw Input 只提供相对移动；当前绝对坐标仍从 cursor backend 查询。
        x, y = self.cursor_backend.cursor_pos()

        # ------------------------------- 建立新的录制边界 -------------------------------
        with self._lock:
            # 调用前的键鼠边缘属于初始化或暂停区间，不能泄漏到后续训练时间轴。
            self.pending_state_events.clear()

            # 不足一格的高精度滚轮余数同样发生在旧区间，必须一起丢弃。
            self.wheel_raw_delta_x = 0
            self.wheel_raw_delta_y = 0

            # keys/buttons 使用消息线程维护的当前保持态，而不是重放已经丢弃的历史边缘。
            keys_down = tuple(sorted(self.keys_down))
            mouse_buttons_down = tuple(
                sorted(self.mouse_buttons_down, key=_mouse_button_sort_key)
            )

        # 新边界快照不携带滚轮 delta；后续新到达事件会重新进入 FIFO。
        return GuiInputSnapshot(
            timestamp_s=time.perf_counter()
            if timestamp_s is None
            else float(timestamp_s),
            cursor_x=int(x),
            cursor_y=int(y),
            keys_down=keys_down,
            mouse_buttons_down=mouse_buttons_down,
        )

    def close(self) -> None:
        # close 可以被构造失败清理和录制器 finally 重复调用。
        if self._closed:
            return

        # 正常关闭要求消息线程在超时内退出，否则明确报告资源未能回收。
        self._stop_threads(raise_if_alive=True)

    def _stop_threads(self, *, raise_if_alive: bool) -> None:
        # 先广播退出事件，消息循环会在下一次轮询结束。
        self._stop_event.set()

        # 同时唤醒可能正在等待输入事件的录制线程。
        event_condition = getattr(self, "_event_condition", None)
        if event_condition is not None:
            with event_condition:
                event_condition.notify_all()

        # 只 join 已经成功 start 的线程，构造中途失败时列表可能不完整。
        for thread in self._started_threads:
            thread.join(timeout=2.0)

        # 仍存活说明 Windows 消息线程没有响应 stop，不能把资源泄漏静默隐藏。
        alive_threads = tuple(
            thread.name for thread in self._started_threads if thread.is_alive()
        )
        if alive_threads:
            if raise_if_alive:
                # 保持 _closed=False，调用方可以在稍后再次 close 并重试 join。
                raise RuntimeError(
                    f"Windows Raw Input threads did not stop: {alive_threads}"
                )
            return

        # 只有全部消息线程确认退出后才发布 closed，不能把仍占用窗口/设备的 poller 标记为已关闭。
        self._closed = True

    def _raise_if_failed(self) -> None:
        # _error 由消息线程写入，读取时使用同一把锁取得一致引用。
        with self._lock:
            error = self._error

        # 后台线程异常延迟到主线程 snapshot 时抛出。
        if error is not None:
            raise RuntimeError("Windows Raw Input poller failed") from error

    def _message_thread(
        self, *, devices: tuple[str, ...], ready_event: threading.Event
    ) -> None:
        try:
            # 唯一消息线程创建一个窗口并同时注册键盘和鼠标设备类。
            _run_raw_input_message_loop(
                stop_event=self._stop_event,
                ready_event=ready_event,
                devices=devices,
                visible_window=self.visible_window,
                on_keyboard=self._on_raw_keyboard,
                on_mouse=self._on_raw_mouse,
            )
        except BaseException as exc:
            # 保存异常并释放 ready_event，避免主线程一直等待。
            with self._event_condition:
                # 只保留首个窗口线程异常，避免后续清理错误覆盖根因。
                if self._error is None:
                    self._error = exc
                self._event_condition.notify_all()
            self._stop_event.set()
            ready_event.set()

    def _on_raw_keyboard(
        self,
        *,
        vkey: int,
        make_code: int = 0,
        flags: int,
        message: int,
    ) -> None:
        # event_timestamp_s 在进入 Python 回调时冻结，后续截图或磁盘延迟不能改变动作间隔。
        event_timestamp_s = time.perf_counter()

        # 根据 Raw Input flags/message 归一化为 down/up。
        event = _raw_keyboard_event_type(flags=flags, message=message)
        if event is None:
            return

        # 左右 Ctrl/Shift/Alt 会被合并为同一个 GUI key。
        key = self.key_by_vk.get(_normalize_raw_keyboard_vk(vkey))
        if key is None:
            return

        # physical_key_id 使用原始 VK、扫描码和 E0/E1 标志区分同一 canonical key 的左右物理按键。
        physical_key_id = _raw_keyboard_physical_key_id(
            vkey=vkey,
            make_code=make_code,
            flags=flags,
        )

        # 工作台浮层处于前台时，键盘输入只更新物理保持态，不进入训练事件队列。
        foreground_excluded = self._foreground_process_is_excluded()

        # 直接构造 __new__ 的底层事件测试也通过这里补齐抑制集合。
        if not hasattr(self, "suppressed_physical_keys"):
            self.suppressed_physical_keys = set()

        # ------------------------------- 更新键盘状态并保存边缘 -------------------------------
        with self._lock:
            # 在排除窗口中按下的物理键，其后续 release 即使发生在焦点切换瞬间也必须一起忽略。
            if event == "down" and foreground_excluded:
                self.suppressed_physical_keys.add(physical_key_id)
            suppress_edge = (
                foreground_excluded or physical_key_id in self.suppressed_physical_keys
            )

            # changed 只在真实保持态变化时为 True；系统自动重复 keydown 不应制造重复训练边缘。
            changed = False

            if event == "down":
                # 自动重复 keydown 使用相同 physical_key_id，不应重复制造训练边缘。
                if physical_key_id not in self.physical_keys_down:
                    self.physical_keys_down[physical_key_id] = key

                # 同一 canonical key 的另一侧修饰键已经按下时，输出保持态没有变化。
                if key not in self.keys_down:
                    self.keys_down.add(key)
                    changed = True
            else:
                # 未观察到对应 keydown 的孤立 keyup 不改变当前保持态。
                self.physical_keys_down.pop(physical_key_id, None)

                # physical map 覆盖注册后观察到的左右修饰键；异步状态补充启动前已按住但没有 down 边缘的键。
                key_still_held = any(
                    held_key == key for held_key in self.physical_keys_down.values()
                ) or self.cursor_backend.key_is_down(_normalize_raw_keyboard_vk(vkey))

                # 最后一个物理键释放后输出 canonical release；孤立 keyup 也可清除初始化播种的保持态。
                if not key_still_held and key in self.keys_down:
                    self.keys_down.remove(key)
                    changed = True

                # release 完成后移除抑制标记；下次真实目标应用按下仍可正常进入队列。
                self.suppressed_physical_keys.discard(physical_key_id)

            # 保存事件发生后的完整保持态，后续 snapshot 按 FIFO 顺序消费。
            if changed and not suppress_edge:
                self._append_pending_state_event(
                    self._current_state_event(
                        timestamp_s=event_timestamp_s,
                        capture_reason="key_press"
                        if event == "down"
                        else "key_release",
                    )
                )

            # 调试计数保留原始消息数量，包括系统自动重复消息。
            self.event_count += 1
            self.keyboard_event_count += 1

    def _on_raw_mouse(
        self, *, dx: int, dy: int, button_flags: int, button_data: int
    ) -> None:
        # 同一 Raw Input 包内的按钮、滚轮和移动共享一个事件时间。
        event_timestamp_s = time.perf_counter()

        # button_flags 同时携带按钮事件和滚轮事件。
        button_events = _raw_mouse_button_events(button_flags)

        # 保留 Windows 原始滚轮量，不能逐事件除以 120，否则高精度设备的小增量会被提前舍弃。
        wheel_raw_delta_y = int(button_data) if button_flags & _RI_MOUSE_WHEEL else 0
        wheel_raw_delta_x = int(button_data) if button_flags & _RI_MOUSE_HWHEEL else 0

        # 直接调用事件回调的测试对象没有经过 __init__，按需补齐鼠标抑制集合。
        if not hasattr(self, "suppressed_mouse_buttons"):
            self.suppressed_mouse_buttons = set()

        # 按钮、滚轮和按住移动都需要事件位置；普通悬停移动不触发查询或截图。
        capture_cursor: tuple[int, int] | None = None
        drag_candidate = (
            bool(dx or dy) and bool(self.mouse_buttons_down) and not button_events
        )
        if button_events or wheel_raw_delta_x or wheel_raw_delta_y or drag_candidate:
            try:
                # 每个 Raw Input 包只查询一次坐标，同包内全部事件共享同一物理时刻。
                capture_cursor = self.cursor_backend.cursor_pos()
            except Exception:
                # 坐标读取失败时不影响按钮或滚轮状态更新；拖拽事件则因缺少端点而跳过。
                capture_cursor = None

        # 前台 PID 覆盖键盘与持续交互；命中窗口 PID 额外消除首次点击侧栏时的焦点切换竞态。
        input_excluded = self._mouse_input_is_excluded(capture_cursor)

        # ------------------------------- 更新鼠标状态并保存边缘 -------------------------------
        with self._lock:
            for button, event in button_events:
                # 在浮层中开始的点击，其 release 也属于同一次 UI 操作。
                if event == "down" and input_excluded:
                    self.suppressed_mouse_buttons.add(button)
                suppress_edge = (
                    input_excluded or button in self.suppressed_mouse_buttons
                )

                # 每个真实按钮边缘单独入队；同一 Raw Input 包同时含多个 flag 时仍保持执行顺序。
                if event == "down":
                    if button in self.mouse_buttons_down:
                        continue
                    self.mouse_buttons_down.add(button)
                else:
                    if button not in self.mouse_buttons_down:
                        continue
                    self.mouse_buttons_down.remove(button)

                    # release 后允许该按钮下一次在目标应用中正常触发。
                    self.suppressed_mouse_buttons.discard(button)

                # 每个按钮边缘都携带事件时坐标，后续 FIFO 消费不会使用更晚的实时坐标覆盖它。
                if not suppress_edge:
                    self._append_pending_state_event(
                        self._current_state_event(
                            timestamp_s=event_timestamp_s,
                            capture_reason="mouse_press"
                            if event == "down"
                            else "mouse_release",
                            cursor=capture_cursor,
                        )
                    )

            # ------------------------------- 保存按住移动事件 -------------------------------
            # 拖拽过程中至少保留一个按钮仍按下的移动状态，训练端才能区分 drag 与单纯 release 端点。
            if (
                not input_excluded
                and not self.suppressed_mouse_buttons
                and drag_candidate
                and capture_cursor is not None
                and self.mouse_buttons_down
            ):
                self._append_pending_state_event(
                    self._current_state_event(
                        timestamp_s=event_timestamp_s,
                        capture_reason="mouse_drag",
                        cursor=capture_cursor,
                    )
                )

            # ------------------------------- 累计并排队滚轮事件 -------------------------------
            # 先把本包原始量加入有符号余数；不足 120 的部分继续等待后续 Raw Input 包。
            if input_excluded:
                # UI 滚轮不能和焦点切回后的目标应用滚轮余数合并。
                self.wheel_raw_delta_x = 0
                self.wheel_raw_delta_y = 0
                wheel_raw_delta_x = 0
                wheel_raw_delta_y = 0
            else:
                self.wheel_raw_delta_x += wheel_raw_delta_x
                self.wheel_raw_delta_y += wheel_raw_delta_y

            # 只把完整 detent 提取成事件，余数保留在 poller 内。
            wheel_delta_x, self.wheel_raw_delta_x = consume_windows_wheel_delta(
                self.wheel_raw_delta_x
            )
            wheel_delta_y, self.wheel_raw_delta_y = consume_windows_wheel_delta(
                self.wheel_raw_delta_y
            )

            # 完整滚轮量按真实到达位置进入 FIFO，不能在 snapshot 时从全局累计量越过更早输入边缘。
            if wheel_delta_x or wheel_delta_y:
                self._append_pending_state_event(
                    self._current_state_event(
                        timestamp_s=event_timestamp_s,
                        capture_reason="wheel",
                        cursor=capture_cursor,
                        wheel_delta_x=wheel_delta_x,
                        wheel_delta_y=wheel_delta_y,
                    )
                )

            # event_count/mouse_event_count 统计 Raw Input 包数量，而不是按钮边缘数量。
            self.event_count += 1
            self.mouse_event_count += 1

    def _foreground_process_is_excluded(self) -> bool:
        """判断当前输入是否发往录制控制 UI，而非目标应用。"""

        # 未配置父进程 PID 的独立 CLI 录制不增加每个 Raw Input 包的前台窗口查询。
        excluded_process_ids = getattr(
            self,
            "excluded_foreground_process_ids",
            frozenset(),
        )
        if not excluded_process_ids:
            return False

        try:
            process_id = self.cursor_backend.foreground_process_id()
        except (AttributeError, OSError):
            # 自定义测试 backend 或短暂 Win32 查询失败时保持原录制行为，不能吞掉目标输入。
            return False
        return process_id in excluded_process_ids

    def _mouse_input_is_excluded(
        self,
        cursor: tuple[int, int] | None,
    ) -> bool:
        """判断鼠标事件是否作用于录制控制 UI，而非目标应用。"""

        # 已经位于录制器前台时直接排除；键盘和后续鼠标包共享这条稳定判断。
        if self._foreground_process_is_excluded():
            return True

        # 没有事件坐标或没有配置控制进程时，不增加窗口命中查询。
        excluded_process_ids = getattr(
            self,
            "excluded_foreground_process_ids",
            frozenset(),
        )
        if cursor is None or not excluded_process_ids:
            return False

        try:
            # 首次点击侧栏时前台窗口仍可能是游戏；WindowFromPoint 能在焦点切换前识别真实目标控件。
            process_id = self.cursor_backend.window_process_id_at_point(
                int(cursor[0]),
                int(cursor[1]),
            )
        except (AttributeError, OSError):
            # 测试 backend 或短暂 Win32 查询失败时沿用前台判断，不误吞目标应用输入。
            return False
        return process_id in excluded_process_ids

    def _current_state_event(
        self,
        *,
        timestamp_s: float,
        capture_reason: str,
        cursor: tuple[int, int] | None = None,
        wheel_delta_x: int = 0,
        wheel_delta_y: int = 0,
    ) -> RawInputStateEvent:
        # 调用方已经持有 _lock；这里把可变 set 冻结成稳定排序 tuple。
        return RawInputStateEvent(
            keys_down=tuple(sorted(self.keys_down)),
            mouse_buttons_down=tuple(
                sorted(self.mouse_buttons_down, key=_mouse_button_sort_key)
            ),
            timestamp_s=float(timestamp_s),
            capture_reason=str(capture_reason),
            cursor=cursor,
            wheel_delta_x=int(wheel_delta_x),
            wheel_delta_y=int(wheel_delta_y),
        )

    def _append_pending_state_event(self, event: RawInputStateEvent) -> None:
        # 连续拖拽移动尚未被消费时只保留最新端点；按钮/键盘/滚轮边缘绝不合并。
        if (
            event.capture_reason == "mouse_drag"
            and self.pending_state_events
            and self.pending_state_events[-1].capture_reason == "mouse_drag"
            and self.pending_state_events[-1].keys_down == event.keys_down
            and self.pending_state_events[-1].mouse_buttons_down
            == event.mouse_buttons_down
        ):
            self.pending_state_events[-1] = event
            event_condition = getattr(self, "_event_condition", None)
            if event_condition is not None:
                event_condition.notify_all()
            return

        # 调用方已经持有 _lock；达到上限说明截图/磁盘流水线长期追不上输入边缘。
        if len(self.pending_state_events) >= MAX_PENDING_RAW_INPUT_EVENTS:
            # ctypes 窗口回调不能可靠向 C 边界外抛 Python 异常，因此保存错误并通知消息循环退出。
            if self._error is None:
                self._error = RuntimeError(
                    "Raw Input event backlog exceeded "
                    f"{MAX_PENDING_RAW_INPUT_EVENTS}; recording pipeline cannot keep up"
                )
            self._stop_event.set()
            event_condition = getattr(self, "_event_condition", None)
            if event_condition is not None:
                event_condition.notify_all()
            return

        # 队列未满时按真实到达顺序追加，snapshot 后续一次消费一个边缘。
        self.pending_state_events.append(event)

        # 录制线程可能正等待下一输入边缘；入队后立即唤醒。
        event_condition = getattr(self, "_event_condition", None)
        if event_condition is not None:
            event_condition.notify_all()


class _RAWINPUTDEVICE(ctypes.Structure):
    # RAWINPUTDEVICE 对应 Win32 RegisterRawInputDevices 的设备注册结构。
    _fields_ = (
        ("usUsagePage", ctypes.wintypes.USHORT),
        ("usUsage", ctypes.wintypes.USHORT),
        ("dwFlags", ctypes.wintypes.DWORD),
        ("hwndTarget", ctypes.wintypes.HWND),
    )


class _RAWINPUTHEADER(ctypes.Structure):
    # RAWINPUTHEADER 是每个 Raw Input 数据包的通用头。
    _fields_ = (
        ("dwType", ctypes.wintypes.DWORD),
        ("dwSize", ctypes.wintypes.DWORD),
        ("hDevice", ctypes.wintypes.HANDLE),
        ("wParam", ctypes.wintypes.WPARAM),
    )


class _RAWKEYBOARD(ctypes.Structure):
    # RAWKEYBOARD 是键盘 Raw Input payload。
    _fields_ = (
        ("MakeCode", ctypes.wintypes.USHORT),
        ("Flags", ctypes.wintypes.USHORT),
        ("Reserved", ctypes.wintypes.USHORT),
        ("VKey", ctypes.wintypes.USHORT),
        ("Message", ctypes.wintypes.UINT),
        ("ExtraInformation", ctypes.wintypes.ULONG),
    )


class _RAWMOUSEBUTTONS(ctypes.Structure):
    # RAWMOUSE 中的按钮 flags/data 组合字段。
    _fields_ = (
        ("usButtonFlags", ctypes.wintypes.USHORT),
        ("usButtonData", ctypes.wintypes.USHORT),
    )


class _RAWMOUSEUNION(ctypes.Union):
    # Windows RAWMOUSE 把按钮数据放在 union 中，这里暴露按字段访问的视图。
    _fields_ = (
        ("ulButtons", ctypes.wintypes.ULONG),
        ("button_data", _RAWMOUSEBUTTONS),
    )


class _RAWMOUSE(ctypes.Structure):
    # RAWMOUSE 是鼠标 Raw Input payload，包含相对移动和按钮/滚轮信息。
    _fields_ = (
        ("usFlags", ctypes.wintypes.USHORT),
        ("buttons", _RAWMOUSEUNION),
        ("ulRawButtons", ctypes.wintypes.ULONG),
        ("lLastX", ctypes.c_long),
        ("lLastY", ctypes.c_long),
        ("ulExtraInformation", ctypes.wintypes.ULONG),
    )


class _RAWINPUTDATA(ctypes.Union):
    # RAWINPUTDATA 根据 header.dwType 解释为 mouse 或 keyboard。
    _fields_ = (("mouse", _RAWMOUSE), ("keyboard", _RAWKEYBOARD))


class _RAWINPUT(ctypes.Structure):
    # RAWINPUT 是 header + union payload 的完整 Raw Input 包。
    _fields_ = (("header", _RAWINPUTHEADER), ("data", _RAWINPUTDATA))


class _MSG(ctypes.Structure):
    # MSG 是 Win32 消息循环使用的消息结构。
    _fields_ = (
        ("hwnd", ctypes.wintypes.HWND),
        ("message", ctypes.wintypes.UINT),
        ("wParam", ctypes.wintypes.WPARAM),
        ("lParam", ctypes.wintypes.LPARAM),
        ("time", ctypes.wintypes.DWORD),
        ("pt", ctypes.wintypes.POINT),
    )


def _run_raw_input_message_loop(
    *,
    stop_event: threading.Event,
    ready_event: threading.Event,
    devices: tuple[str, ...],
    visible_window: bool,
    on_keyboard,
    on_mouse,
) -> None:
    # user32 负责窗口、消息和 Raw Input API；kernel32 用于获取当前模块句柄。
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    # WndProc 返回 LRESULT，ctypes.c_ssize_t 与指针宽度一致。
    lresult = ctypes.c_ssize_t

    # wndproc_type 定义窗口过程回调签名。
    wndproc_type = ctypes.WINFUNCTYPE(
        lresult,
        ctypes.wintypes.HWND,
        ctypes.wintypes.UINT,
        ctypes.wintypes.WPARAM,
        ctypes.wintypes.LPARAM,
    )

    # 不同 Python/Windows 版本的 wintypes 可能缺少部分别名，缺失时回退到 HANDLE。
    hinstance_type = getattr(ctypes.wintypes, "HINSTANCE", ctypes.wintypes.HANDLE)
    hmodule_type = getattr(ctypes.wintypes, "HMODULE", ctypes.wintypes.HANDLE)
    hicon_type = getattr(ctypes.wintypes, "HICON", ctypes.wintypes.HANDLE)
    hcursor_type = getattr(ctypes.wintypes, "HCURSOR", ctypes.wintypes.HANDLE)
    hbrush_type = getattr(ctypes.wintypes, "HBRUSH", ctypes.wintypes.HANDLE)
    hmenu_type = getattr(ctypes.wintypes, "HMENU", ctypes.wintypes.HANDLE)

    class WNDCLASSW(ctypes.Structure):
        # WNDCLASSW 是注册 hidden window class 的结构。
        _fields_ = (
            ("style", ctypes.wintypes.UINT),
            ("lpfnWndProc", wndproc_type),
            ("cbClsExtra", ctypes.c_int),
            ("cbWndExtra", ctypes.c_int),
            ("hInstance", hinstance_type),
            ("hIcon", hicon_type),
            ("hCursor", hcursor_type),
            ("hbrBackground", hbrush_type),
            ("lpszMenuName", ctypes.wintypes.LPCWSTR),
            ("lpszClassName", ctypes.wintypes.LPCWSTR),
        )

    # 下面显式声明 Win32 函数签名，避免 ctypes 默认 int 截断句柄。
    user32.RegisterClassW.argtypes = (ctypes.POINTER(WNDCLASSW),)
    user32.RegisterClassW.restype = ctypes.wintypes.ATOM
    user32.CreateWindowExW.argtypes = (
        ctypes.wintypes.DWORD,
        ctypes.wintypes.LPCWSTR,
        ctypes.wintypes.LPCWSTR,
        ctypes.wintypes.DWORD,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.wintypes.HWND,
        hmenu_type,
        hinstance_type,
        ctypes.wintypes.LPVOID,
    )
    user32.CreateWindowExW.restype = ctypes.wintypes.HWND
    user32.DefWindowProcW.argtypes = (
        ctypes.wintypes.HWND,
        ctypes.wintypes.UINT,
        ctypes.wintypes.WPARAM,
        ctypes.wintypes.LPARAM,
    )
    user32.DefWindowProcW.restype = lresult
    user32.RegisterRawInputDevices.argtypes = (
        ctypes.POINTER(_RAWINPUTDEVICE),
        ctypes.wintypes.UINT,
        ctypes.wintypes.UINT,
    )
    user32.RegisterRawInputDevices.restype = ctypes.wintypes.BOOL
    user32.GetRawInputData.argtypes = (
        ctypes.wintypes.HANDLE,
        ctypes.wintypes.UINT,
        ctypes.wintypes.LPVOID,
        ctypes.POINTER(ctypes.wintypes.UINT),
        ctypes.wintypes.UINT,
    )
    user32.GetRawInputData.restype = ctypes.wintypes.UINT
    user32.PeekMessageW.argtypes = (
        ctypes.POINTER(_MSG),
        ctypes.wintypes.HWND,
        ctypes.wintypes.UINT,
        ctypes.wintypes.UINT,
        ctypes.wintypes.UINT,
    )
    user32.PeekMessageW.restype = ctypes.wintypes.BOOL
    user32.TranslateMessage.argtypes = (ctypes.POINTER(_MSG),)
    user32.DispatchMessageW.argtypes = (ctypes.POINTER(_MSG),)
    user32.ShowWindow.argtypes = (ctypes.wintypes.HWND, ctypes.c_int)
    user32.UpdateWindow.argtypes = (ctypes.wintypes.HWND,)
    user32.DestroyWindow.argtypes = (ctypes.wintypes.HWND,)
    user32.DestroyWindow.restype = ctypes.wintypes.BOOL
    user32.UnregisterClassW.argtypes = (ctypes.wintypes.LPCWSTR, hinstance_type)
    user32.UnregisterClassW.restype = ctypes.wintypes.BOOL
    kernel32.GetModuleHandleW.argtypes = (ctypes.wintypes.LPCWSTR,)
    kernel32.GetModuleHandleW.restype = hmodule_type

    # ctypes 不会把 Python callback 异常可靠传播出 WndProc；先保存在消息线程局部状态中。
    callback_error: BaseException | None = None

    def wndproc(hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        nonlocal callback_error

        # WM_INPUT 到达时读取 Raw Input 数据并分发给键盘/鼠标回调。
        if msg == _WM_INPUT:
            try:
                _dispatch_raw_input(
                    user32, lparam, on_keyboard=on_keyboard, on_mouse=on_mouse
                )
            except BaseException as exc:
                # WndProc 必须正常返回给 Windows；消息循环随后在普通 Python 栈中重新抛出该异常。
                if callback_error is None:
                    callback_error = exc
                stop_event.set()

            # WM_INPUT 处理完仍交给 DefWindowProcW；前台 Raw Input 消息需要它完成系统侧清理。
            return int(user32.DefWindowProcW(hwnd, msg, wparam, lparam))
        # 其它消息交给系统默认窗口过程。
        return int(user32.DefWindowProcW(hwnd, msg, wparam, lparam))

    # 必须保存 wndproc_ref 引用，否则 Python 回调可能被 GC。
    wndproc_ref = wndproc_type(wndproc)

    # hinstance 是当前进程模块句柄，用于注册窗口类。
    hinstance = kernel32.GetModuleHandleW(None)

    # class_name 同时包含线程 ID 和纳秒计数；同进程快速关闭并重建 poller 时不会复用尚待注销的类名。
    class_name = (
        f"GuiPilotRawInputPoller{threading.get_ident()}_{time.perf_counter_ns()}"
    )

    # 注册窗口类，只设置窗口过程和 class name。
    wndclass = WNDCLASSW()
    wndclass.lpfnWndProc = wndproc_ref
    wndclass.hInstance = hinstance
    wndclass.lpszClassName = class_name
    if not user32.RegisterClassW(ctypes.byref(wndclass)):
        raise ctypes.WinError(ctypes.get_last_error())

    # hwnd/devices_registered 记录分阶段资源获取结果，任何阶段失败都只释放已经成功创建的资源。
    hwnd = None
    devices_registered = False

    try:
        # ------------------------------- 创建消息窗口并注册设备 -------------------------------
        # Raw Input 的 INPUTSINK 需要一个窗口句柄，即使生产路径不显示该窗口。
        hwnd = user32.CreateWindowExW(
            0,
            class_name,
            "GUI Pilot Raw Input Poller",
            _WS_OVERLAPPEDWINDOW if visible_window else _WS_OVERLAPPED,
            80,
            80,
            420 if visible_window else 1,
            140 if visible_window else 1,
            None,
            None,
            hinstance,
            None,
        )
        if not hwnd:
            raise ctypes.WinError(ctypes.get_last_error())

        # visible_window 仅用于调试 Raw Input 消息接收。
        if visible_window:
            user32.ShowWindow(hwnd, _SW_SHOWNORMAL)
            user32.UpdateWindow(hwnd)

        # 设备注册成功后再标记 ready，调用方此时可以安全开始 snapshot。
        _register_raw_input_devices(user32, hwnd, devices=devices)
        devices_registered = True
        ready_event.set()

        # ------------------------------- 运行 Windows 消息循环 -------------------------------
        # 消息循环持续 pump WM_INPUT，直到 stop_event 被设置。
        msg = _MSG()
        while not stop_event.is_set():
            while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, _PM_REMOVE):
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))

                # 在 ctypes callback 返回后从普通 Python 调用栈报告错误，_message_thread 会把它发布给 snapshot。
                if callback_error is not None:
                    raise RuntimeError(
                        "Raw Input window callback failed"
                    ) from callback_error

            # stop_event 可能由 callback 设置，而当前消息恰好是队列最后一条；仍需在退出循环前报告根因。
            if callback_error is not None:
                raise RuntimeError(
                    "Raw Input window callback failed"
                ) from callback_error

            # 轻微 sleep 避免空转占满 CPU。
            time.sleep(0.001)
    finally:
        # ------------------------------- 逆序释放 Win32 资源 -------------------------------
        # 只有设备真正注册成功后才注销，避免初始化失败路径覆盖原始错误。
        if devices_registered:
            _unregister_raw_input_devices(user32, devices=devices)

        # CreateWindowExW 成功后必须销毁 hidden/debug window。
        if hwnd:
            user32.DestroyWindow(hwnd)

        # 每次消息线程都注册唯一窗口类，退出时必须同步注销，避免进程内类表持续增长。
        user32.UnregisterClassW(class_name, hinstance)


def _register_raw_input_devices(user32, hwnd: int, *, devices: tuple[str, ...]) -> None:
    # requested 保存需要注册到当前 hwnd 的 Raw Input 设备。
    requested = []
    if "mouse" in devices:
        # usage page 0x01 / usage 0x02 表示鼠标。
        requested.append(_RAWINPUTDEVICE(0x01, 0x02, _RIDEV_INPUTSINK, hwnd))
    if "keyboard" in devices:
        # usage page 0x01 / usage 0x06 表示键盘。
        requested.append(_RAWINPUTDEVICE(0x01, 0x06, _RIDEV_INPUTSINK, hwnd))
    if not requested:
        raise ValueError("at least one Raw Input device must be registered")

    # Win32 API 需要连续数组传入。
    array_type = _RAWINPUTDEVICE * len(requested)
    rids = array_type(*requested)
    ok = user32.RegisterRawInputDevices(
        rids, len(requested), ctypes.sizeof(_RAWINPUTDEVICE)
    )
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error())


def _unregister_raw_input_devices(user32, *, devices: tuple[str, ...]) -> None:
    # RIDEV_REMOVE 注销 Raw Input 设备，hwndTarget 必须为 None。
    requested = []
    if "mouse" in devices:
        requested.append(_RAWINPUTDEVICE(0x01, 0x02, _RIDEV_REMOVE, None))
    if "keyboard" in devices:
        requested.append(_RAWINPUTDEVICE(0x01, 0x06, _RIDEV_REMOVE, None))
    if requested:
        # 注销失败时不抛出，避免 close/finally 阶段掩盖原始异常。
        array_type = _RAWINPUTDEVICE * len(requested)
        rids = array_type(*requested)
        user32.RegisterRawInputDevices(
            rids, len(requested), ctypes.sizeof(_RAWINPUTDEVICE)
        )


def _dispatch_raw_input(user32, lparam: int, *, on_keyboard, on_mouse) -> None:
    # 第一次 GetRawInputData 只查询本次 Raw Input 包大小。
    size = ctypes.wintypes.UINT(0)
    header_size = ctypes.sizeof(_RAWINPUTHEADER)
    result = user32.GetRawInputData(
        lparam, _RID_INPUT, None, ctypes.byref(size), header_size
    )
    if result == ctypes.wintypes.UINT(-1).value or size.value <= 0:
        return

    # 按查询到的 size 分配字节 buffer，再读取完整 payload。
    buffer = (ctypes.c_byte * size.value)()
    result = user32.GetRawInputData(
        lparam, _RID_INPUT, ctypes.byref(buffer), ctypes.byref(size), header_size
    )
    if result == ctypes.wintypes.UINT(-1).value or int(result) != int(size.value):
        return

    # 先解析 header，根据 dwType 决定 payload 结构。
    header = _RAWINPUTHEADER.from_buffer_copy(buffer)
    data_offset = ctypes.sizeof(_RAWINPUTHEADER)
    if header.dwType == _RIM_TYPEKEYBOARD:
        # 防御性检查，避免短包导致 from_buffer_copy 越界。
        if size.value < data_offset + ctypes.sizeof(_RAWKEYBOARD):
            return
        keyboard = _RAWKEYBOARD.from_buffer_copy(buffer, data_offset)
        on_keyboard(
            vkey=int(keyboard.VKey),
            make_code=int(keyboard.MakeCode),
            flags=int(keyboard.Flags),
            message=int(keyboard.Message),
        )
    elif header.dwType == _RIM_TYPEMOUSE:
        # 防御性检查，避免短包导致 from_buffer_copy 越界。
        if size.value < data_offset + ctypes.sizeof(_RAWMOUSE):
            return
        mouse = _RAWMOUSE.from_buffer_copy(buffer, data_offset)
        # usButtonData 是 unsigned short，滚轮需要按 signed short 解释。
        on_mouse(
            dx=int(mouse.lLastX),
            dy=int(mouse.lLastY),
            button_flags=int(mouse.buttons.button_data.usButtonFlags),
            button_data=ctypes.c_short(
                int(mouse.buttons.button_data.usButtonData)
            ).value,
        )


def _raw_keyboard_event_type(*, flags: int, message: int) -> str | None:
    # break flag 或 keyup 消息统一为 up。
    if flags & _RI_KEY_BREAK or message in (_WM_KEYUP, _WM_SYSKEYUP):
        return "up"
    # keydown/syskeydown 消息统一为 down。
    if message in (_WM_KEYDOWN, _WM_SYSKEYDOWN):
        return "down"
    # 其它键盘消息不参与保持态。
    return None


def _raw_input_key_by_vk(key_vk_map: Mapping[str, int] | None) -> dict[int, str]:
    # 默认从录制 keymap 读取完整按键映射，避免 capture 与 executor 使用不同命名。
    if key_vk_map is None:
        from guipilot.capture.session_recording import default_recording_keymap

        key_vk_map = {
            key: int(payload["vk"])
            for key, payload in default_recording_keymap()["keys"].items()
        }

    # output 使用 setdefault，遇到左右修饰键合并时保留第一个 GUI key 名称。
    output: dict[int, str] = {}
    for key, vk in key_vk_map.items():
        output.setdefault(_normalize_raw_keyboard_vk(int(vk)), str(key))
    return output


def _normalize_raw_keyboard_vk(vkey: int) -> int:
    # Raw Input 会区分左右 Shift/Ctrl/Alt；训练数据先合并成通用修饰键。
    left_right_aliases = {
        0xA0: 0x10,
        0xA1: 0x10,
        0xA2: 0x11,
        0xA3: 0x11,
        0xA4: 0x12,
        0xA5: 0x12,
    }
    # 非左右修饰键保持原始 VK。
    return left_right_aliases.get(int(vkey), int(vkey))


def _raw_keyboard_physical_key_id(
    *,
    vkey: int,
    make_code: int,
    flags: int,
) -> tuple[int, int, int]:
    """返回可区分左右修饰键、但对自动重复保持稳定的 Raw Input 物理键标识。"""

    # VKey 区分显式 VK_L*/VK_R*，扫描码可区分都报告为 VK_SHIFT 的左右 Shift。
    raw_vkey = int(vkey)
    scan_code = int(make_code)

    # Ctrl/Alt 等扩展键通过 E0/E1 区分左右侧；BREAK 标志不属于物理身份。
    extended_flags = int(flags) & (_RI_KEY_E0 | _RI_KEY_E1)
    return raw_vkey, scan_code, extended_flags


def _raw_mouse_button_events(button_flags: int) -> tuple[tuple[str, str], ...]:
    # events 输出 (按钮名, down/up) 列表。
    events: list[tuple[str, str]] = []

    # definitions 把 Raw Input bit flag 映射为项目内部鼠标按钮事件。
    definitions = (
        (_RI_MOUSE_LEFT_BUTTON_DOWN, "MOUSE_LEFT", "down"),
        (_RI_MOUSE_LEFT_BUTTON_UP, "MOUSE_LEFT", "up"),
        (_RI_MOUSE_RIGHT_BUTTON_DOWN, "MOUSE_RIGHT", "down"),
        (_RI_MOUSE_RIGHT_BUTTON_UP, "MOUSE_RIGHT", "up"),
        (_RI_MOUSE_MIDDLE_BUTTON_DOWN, "MOUSE_MIDDLE", "down"),
        (_RI_MOUSE_MIDDLE_BUTTON_UP, "MOUSE_MIDDLE", "up"),
        (_RI_MOUSE_BUTTON_4_DOWN, "MOUSE_X1", "down"),
        (_RI_MOUSE_BUTTON_4_UP, "MOUSE_X1", "up"),
        (_RI_MOUSE_BUTTON_5_DOWN, "MOUSE_X2", "down"),
        (_RI_MOUSE_BUTTON_5_UP, "MOUSE_X2", "up"),
    )

    # 一个 Raw Input 包可能同时包含多个按钮 flag。
    for flag, button, event in definitions:
        if button_flags & flag:
            events.append((button, event))
    return tuple(events)


def _mouse_button_sort_key(value: str) -> int:
    try:
        # 已知按钮按 RAW_INPUT_MOUSE_BUTTON_ORDER 排序。
        return RAW_INPUT_MOUSE_BUTTON_ORDER.index(value)
    except ValueError:
        # 未知按钮放到最后，保持排序函数总是可用。
        return len(RAW_INPUT_MOUSE_BUTTON_ORDER)
