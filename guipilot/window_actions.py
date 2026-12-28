"""Native Qwen action pairs. No model/runtime imports and no input dispatch.

One pair is two *IDs*, not a whitespace-delimited word. The first ID has
a leading space. Only a complete, positive-duration group can be scheduled.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
from typing import Iterator

from guipilot.subtask_text import (
    ACTION_LINE, THINK_CLOSE, THINK_CLOSE_ID, THINK_OPEN, THINK_OPEN_ID, split_subtask, subtask_prefix,
)

WINDOW_END_ID = 248046
_WINDOW_END = "<|im_end|>"
MIN_DURATION_MS = 1
TIMING_TOLERANCE_MS = 12
ACTION_PAIR_COUNT = 7193 + (82 * 2 + 1) * 16

# Compact fixed Qwen3.8 vocabulary snapshot. Validate every pair with the
# actual native tokenizer at model load; never add or remap a token.
# (recording name, press spelling, press ID, release ID) in legacy index order.
_CONTROLS = (
    ("A", "A", 357, 264), ("B", "B", 417, 292), ("C", "C", 351, 272),
    ("D", "D", 414, 293), ("E", "E", 458, 378), ("F", "F", 426, 281),
    ("G", "G", 469, 338), ("H", "H", 462, 304), ("I", "I", 353, 585),
    ("J", "J", 604, 492), ("K", "K", 710, 580), ("L", "L", 436, 324),
    ("M", "M", 380, 295), ("N", "N", 443, 307), ("O", "O", 496, 296),
    ("P", "P", 387, 280), ("Q", "Q", 1167, 2715), ("R", "R", 423, 427),
    ("S", "S", 326, 274), ("T", "T", 345, 259), ("U", "U", 533, 560),
    ("V", "V", 629, 343), ("W", "W", 457, 288), ("X", "X", 1543, 830),
    ("Y", "Y", 783, 374), ("Z", "Z", 1799, 1110), ("0", "Zero", 17761, 6942),
    ("1", "One", 3648, 799), ("2", "Two", 8771, 1330), ("3", "Three", 14095, 2250),
    ("4", "Four", 12937, 2943), ("5", "Five", 20285, 4097), ("6", "Six", 18117, 4590),
    ("7", "Seven", 28970, 7840), ("8", "Eight", 34656, 7810), ("9", "Nine", 35836, 11292),
    ("F1", "FA", 14573, 2148), ("F2", "FB", 30872, 24659), ("F3", "FC", 15541, 24749),
    ("F4", "FD", 34147, 12058), ("F5", "FE", 27025, 1115), ("F6", "FF", 28964, 24726),
    ("F7", "FG", 46687, 28825), ("F8", "FH", 78399, 34881), ("F9", "FI", 48832, 8863),
    ("F10", "FX", 27959, 32116), ("F11", "FK", 81337, 60570), ("F12", "FL", 12406, 1274),
    ("CTRL", "Ctrl", 35786, 23001), ("ALT", "Alt", 22941, 4644), ("SHIFT", "Shift", 25662, 6206),
    ("ENTER", "Enter", 10925, 3599), ("ESC", "Esc", 15090, 3707), ("TAB", "Tab", 14698, 5474),
    ("SPACE", "Space", 11156, 3433), ("BACKSPACE", "Back", 6627, 1142), ("UP", "Up", 3038, 685),
    ("DOWN", "Down", 6087, 1441), ("LEFT", "Left", 13333, 2047), ("RIGHT", "Right", 9785, 1245),
    ("DELETE", "Del", 7086, 1538), ("INSERT", "Ins", 9437, 1583), ("HOME", "Home", 5211, 2046),
    ("END", "End", 3839, 809), ("PAGE_UP", "Prior", 30367, 4711), ("PAGE_DOWN", "Next", 9019, 1727),
    ("CAPSLOCK", "Caps", 41932, 18009), ("NUMPAD_0", "NA", 20036, 4176), ("NUMPAD_1", "NB", 33822, 16159),
    ("NUMPAD_2", "NC", 19448, 24330), ("NUMPAD_3", "ND", 37168, 15124), ("NUMPAD_4", "NE", 7608, 808),
    ("NUMPAD_5", "NF", 43242, 40734), ("NUMPAD_6", "NG", 19408, 7531), ("NUMPAD_7", "NH", 33676, 19687),
    ("NUMPAD_8", "NI", 40127, 12421), ("NUMPAD_9", "NJ", 25865, 34891), ("left", "ML", 19014, 15278),
    ("right", "MR", 27412, 16807), ("middle", "MM", 21001, 9186), ("x1", "MX", 26690, 14198),
    ("x2", "MY", 17682, 821),
)
_KEYS = tuple(row[0] for row in _CONTROLS[:77])
_BUTTONS = tuple(row[0] for row in _CONTROLS[77:])


def executor_key_name(name: str) -> str:
    """Map the stable pair codec order to the Windows/dry-run control namespace."""
    return f"gui_key_{_KEYS.index(name):03d}"


def display_key_name(key: str) -> str:
    if key.startswith("gui_key_") and key[8:].isdigit() and int(key[8:]) < len(_KEYS):
        return _KEYS[int(key[8:])]
    return key


_AXES = ("x", "y", "dx", "dy")
_GRID = (
    # x quotient 0..31
    (
        ("HA", 39951), ("HB", 38386), ("HC", 44301), ("HD", 11821), ("HE", 11349), ("HF", 48855),
        ("HG", 67047), ("HH", 23973), ("HI", 32305), ("HK", 40817), ("HL", 50720), ("HM", 43899),
        ("HN", 201916), ("HO", 29263), ("HP", 11852), ("HQ", 43746), ("HR", 21607), ("HS", 32308),
        ("HT", 5093), ("HU", 211587), ("HV", 46609), ("HW", 25818), ("HY", 61117), ("Ha", 13697),
        ("Hd", 62720), ("He", 1216), ("Hi", 20375), ("Hj", 225280), ("Ho", 16765), ("Hp", 84805),
        ("Hr", 179586), ("Hu", 21122),
    ),
    # y quotient 0..31
    (
        ("VA", 20263), ("VB", 61295), ("VC", 42057), ("VD", 240947), ("VE", 58837), ("VF", 70415),
        ("VG", 55878), ("VH", 94641), ("VI", 28699), ("VK", 20899), ("VL", 58191), ("VM", 17261),
        ("VN", 94144), ("VO", 42206), ("VP", 34817), ("VR", 18588), ("VS", 29649), ("VT", 31858),
        ("VW", 50432), ("VX", 75499), ("Va", 25763), ("Ve", 21884), ("Vf", 241071), ("Vi", 11073),
        ("Vk", 31573), ("Vl", 239460), ("Vo", 27169), ("Vr", 208380), ("Vs", 41562), ("Vu", 54707),
        ("Vy", 91720), ("Vz", 231421),
    ),
    # dx quotient 0..31
    (
        ("DA", 23768), ("DB", 5767), ("DC", 10603), ("DD", 29891), ("DE", 3276), ("DF", 41942),
        ("DG", 48588), ("DH", 31701), ("DI", 16048), ("DJ", 20731), ("DK", 53385), ("DL", 31882),
        ("DM", 19579), ("DN", 58611), ("DO", 9043), ("DP", 30715), ("DR", 13899), ("DS", 19953),
        ("DT", 24221), ("DU", 45485), ("DV", 49520), ("DW", 36503), ("DX", 29801), ("DY", 92544),
        ("Da", 13827), ("Db", 11647), ("De", 1526), ("Dh", 41801), ("Di", 7521), ("Dj", 49343),
        ("Dl", 235503), ("Do", 3054),
    ),
    # dy quotient 0..31
    (
        ("RA", 27526), ("RB", 27068), ("RC", 20933), ("RD", 36737), ("RE", 3476), ("RF", 21380),
        ("RG", 48693), ("RH", 54269), ("RI", 45913), ("RJ", 73694), ("RK", 64869), ("RL", 45912),
        ("RM", 29808), ("RN", 44289), ("RO", 11474), ("RP", 40088), ("RR", 41963), ("RS", 22505),
        ("RT", 10320), ("RU", 66496), ("RV", 31397), ("RW", 44665), ("RX", 27255), ("Ra", 17931),
        ("Rc", 78654), ("Rd", 26577), ("Re", 997), ("Rh", 17432), ("Ri", 49988), ("Ro", 11491),
        ("Rp", 65809), ("Rs", 18635),
    ),
)
_HOLD = 22041
_WHEEL = (("WH", 8234), ("wh", 412), ("Scroll", 21694), ("scroll", 8786))
_DT = {i*25: (str(i), 15+i) for i in range(10)}
_DT.update({8: ("微", 96420), 16: ("瞬", 98369), 33: ("帧", 103143), 67: ("快", 96239),
            300: ("延", 97009), 500: ("半", 96569), 750: ("长", 95940), 1000: ("秒", 98723)})
# Preserve the original pair vocabulary. A final 1..7ms release is explicit;
# common multi-second holds need just the initial control and one duration.
_DT.update({1: ("壹", 102974), 2: ("贰", 108282), 3: ("叁", 108331), 4: ("肆", 99117),
            5: ("伍", 97862), 6: ("陆", 97733), 7: ("柒", 108283),
            2000: ("二", 96053), 3000: ("三", 95986), 4000: ("四", 96301), 5000: ("五", 96311),
            6000: ("六", 96752), 7000: ("七", 96822), 8000: ("八", 96702), 9000: ("九", 96838),
            10000: ("十", 96075)})
_MS = {token: ms for ms, (_, token) in _DT.items()}
_VALUES = tuple(range(15, 25)) + tuple(row[2] for row in _CONTROLS[:23])
_EDGES = {}
_TEXT = {WINDOW_END_ID: _WINDOW_END, _HOLD: " Hold", **{v: s for s, v in _DT.values()}}
for _name, _symbol, _down, _up in _CONTROLS:
    _kind = "key" if _name in _KEYS else "button"
    _EDGES[_kind + "_down", _name] = _down
    _EDGES[_kind + "_up", _name] = _up
    _TEXT[_down], _TEXT[_up] = " " + _symbol, " " + _symbol.lower()
_EDGE_HEADS = {v: k for k, v in _EDGES.items()}
_AXIS_HEADS = {token: (i, j) for i, axis in enumerate(_GRID) for j, (_, token) in enumerate(axis)}
_WHEEL_HEADS = {token: i for i, (_, token) in enumerate(_WHEEL)}
for _table in (*_GRID, _WHEEL):
    _TEXT.update({token: " " + word for word, token in _table})
_HEADS = set(_EDGE_HEADS) | set(_AXIS_HEADS) | set(_WHEEL_HEADS) | {_HOLD}


def is_action_head(token: int) -> bool:
    """Only the first generated ID can select the native action grammar."""
    return token in _HEADS


def iter_action_pairs() -> Iterator[tuple[str, tuple[int, int]]]:
    """All native pairs. Group and state constraints apply separately."""
    for head in sorted(_HEADS):
        if head in _AXIS_HEADS:
            values = _VALUES[:32]
        elif head in _WHEEL_HEADS:
            values = _VALUES[1:]
        else:
            values = _MS
        for value in values:
            if head != _HOLD or value != _DT[0][1]:
                yield _TEXT[head] + _TEXT[value], (head, value)


def validate_window_tokenizer(tokenizer) -> int:
    """Check leading spaces, byte round trips and BPE boundaries in context."""
    def ids(text):
        encoded = tokenizer.encode(text, add_special_tokens=False)
        return tuple(getattr(encoded, "ids", encoded))

    for token, spelling in _TEXT.items():
        if ids(spelling) != (token,) or tokenizer.decode([token], skip_special_tokens=False) != spelling:
            raise ValueError(f"native Qwen token mismatch: {spelling!r} expected {token}")
    count = 0
    for text, pair in iter_action_pairs():
        if (ids(text) != pair or
                ids(" A5" + text + " a5" + _WINDOW_END) != (357, 20, *pair, 264, 20, WINDOW_END_ID)):
            raise ValueError(f"native Qwen action pair mismatch: {text!r} expected {pair}")
        count += 1
    if count != ACTION_PAIR_COUNT:
        raise ValueError(f"incomplete Qwen pair table: {count}")
    return count


def recording_action_reference() -> str:
    """A window-independent reference for recording, generated from the codec."""
    def names(start, stop):
        return " ".join(code for _, code, *_ in _CONTROLS[start:stop])
    axes = "\n".join(axis + "：" + " ".join(word for word, _ in table)
                     for axis, table in zip(_AXES, _GRID, strict=True))
    times = "、".join(f"{code}={ms}" for ms, (code, _) in sorted(_DT.items()) if ms)
    return (
        "每个短码为两个词元：带一个前导空格的动作名，再接参数。动作行只写短码，不写解释或分隔符。\n"
        f"按下用原拼写，松开用全小写。字母键 A–Z；主键盘 0–9 依次 {names(26,36)}；"
        f"F1–F12 依次 {names(36,48)}；小键盘 0–9 依次 {names(67,77)}。\n"
        f"其他键：{names(48,67)}。Back 为退格，Prior/Next 为上页/下页，Caps 为大写锁定。\n"
        f"时长码（毫秒）：{times}。按键和按钮的时长 0 只连接同刻的按下或松开，不能用 Hold0。超过十秒可接 Hold 续时。\n"
        "每次移动用两个短码。绝对坐标 x、y 直接取值，相对位移 dx、dy 先加 512；一条回复只用一种坐标模式。"
        "每轴除以 32，商从 0 起选取下表对应动作名，余数作参数。0–9 直接写数字，10–31 写带前导空格的 A–V。\n"
        + axes + "\n"
        "水平滚轮向右/左用 WH/wh，垂直向上/下用 Scroll/scroll，幅度沿用上述参数，32 写带前导空格的 W。\n"
        "坐标和滚轮的参数不是时间。“ DR5 RR0 Hold1”向右移 5 格、纵向不动，等待 25 毫秒；"
        "“ Scroll3 Hold2”向上滚 3 格，等待 50 毫秒。"
        "例：“ HR0 VS0 ML3 ml7”移动到 (512,512)，按左键 75 毫秒，再松开并等待 175 毫秒。"
    )


def window_system_prompt() -> str:
    axes = "\n".join(axis + "：" + " ".join(word for word, _ in table)
                     for axis, table in zip(_AXES, _GRID))
    return (
        "根据任务、历史、当前画面、按住状态和排队动作，预测排队结束后的下一组操作。"
        "首组无排队动作，直接输出。移动和拖动都属于操作，保持时长可跨合并间隔。"
        "通常直接输出新动作；子任务首组可在预填之后给出可选的原生 think 推导块和一行意图正文，"
        "换行后直接写动作流，最后只写一个回复结束符。推导末行列出本组完整新增短码，只作说明，不执行。未提及的键保持不变。\n"
        "每单元两个词元：带一个前导空格的动作名，再接参数。按下用首字母大写，松开用全小写；"
        "只写变化，不重复按住。字母键 A 至 Z，数字键 Zero One Two Three Four Five Six Seven Eight Nine，"
        "F1至F12依次 FA FB FC FD FE FF FG FH FI FX FK FL，小键盘0至9依次 NA NB NC ND NE NF NG NH NI NJ。"
        "其他键 Ctrl Alt Shift Enter Esc Tab Space Back(退格) Up Down Left Right Del Ins Home End "
        "Prior(上页) Next(下页) Caps(大写锁定)。鼠标左、右、中、侧1、侧2依次 ML MR MM MX MY。\n"
        "键或按钮后是时长，先操作再保持； Hold仅等待。数字1至9分别为25毫秒的1至9倍，"
        "壹贰叁肆伍陆柒依次1至7毫秒，微8、瞬16、帧33、快67、延300、半500、长750毫秒。"
        "秒二三四五六七八九十依次为1至10秒。0只用于同刻多键，最后一个给正时长，如“ Ctrl0 A3 a2 ctrl5”。"
        "末次动作也须写明保持到下一次变化的时长，结束符不补时。长按不反复按下，如“ A三”按A三秒，"
        "松开另写“ a1”。超过十秒用 Hold续时，如“ A十 Hold五”按A十五秒。\n"
        "移动须先横后纵，同组只用绝对x/y(0至1023)或相对dx/dy(−512至511，先加512)。"
        "每轴桶号除以32，商按下表从0选动作名，余数作参数。参数0至9写数字，10至31写带前导空格的A至V。\n"
        + axes + "\n"
        "水平正/负滚轮 WH/wh，垂直正/负 Scroll/scroll，参数为1至32的幅度，32写带前导空格的W。"
        "同刻先移动再滚轮，最后接按键、按钮或 Hold给出时长；位移与滚轮只执行一次。"
        "例如“ HR0 VS0 ML3 ml7”移到(512,512)按左键75毫秒后松开。"
    )


def _integer(value, field):
    if type(value) is not int:
        raise ValueError(f"{field} must be an integer")
    return value


def _window_length(ms):
    if not 1 <= _integer(ms, "window_ms") <= 8191 * 10000:
        raise ValueError("action duration must be positive and fit within 8191 ten-second pairs")
    return ms


def _control(name, *, button):
    if isinstance(name, str):
        normalized = name.upper().removeprefix("MOUSE_").lower() if button else name.upper().removeprefix("KEY_")
        if normalized in (_BUTTONS if button else _KEYS):
            return normalized
    raise ValueError(f"unsupported control: {name!r}")


def _names(names, *, button):
    if not isinstance(names, (tuple, list, set, frozenset)):
        raise ValueError("expected a set/list of pressed controls")
    controls = {_control(name, button=button) for name in names}
    return tuple(name for name in (_BUTTONS if button else _KEYS) if name in controls)


@dataclass(frozen=True, slots=True)
class WindowState:
    keys_down: tuple[str, ...] = ()
    mouse_buttons_down: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "keys_down", _names(self.keys_down, button=False))
        object.__setattr__(self, "mouse_buttons_down", _names(self.mouse_buttons_down, button=True))

    @classmethod
    def from_input(cls, state):
        if isinstance(state, cls):
            return state
        if state is None:
            return cls()
        if not isinstance(state, Mapping):
            raise ValueError("expected initial pressed state")
        return cls(state.get("keys_down", ()), state.get("mouse_buttons_down", ()))


@dataclass(frozen=True, slots=True)
class WindowEvent:
    offset_ms: int
    kind: str
    value: str | tuple[int, int]

    def __post_init__(self):
        if _integer(self.offset_ms, "offset_ms") < 0:
            raise ValueError("negative event offset")
        if self.kind in ("key_down", "key_up", "button_down", "button_up"):
            object.__setattr__(self, "value", _control(self.value, button=self.kind.startswith("button")))
            return
        if self.kind not in ("absolute", "relative", "wheel") or not isinstance(self.value, tuple) or len(self.value) != 2:
            raise ValueError("expected a pointer/wheel (x,y) pair")
        lower, upper = {"absolute": (0, 1023), "relative": (-512, 511), "wheel": (-32, 32)}[self.kind]
        if any(not lower <= _integer(v, self.kind) <= upper for v in self.value):
            raise ValueError(f"{self.kind} outside {lower}..{upper}")
        if self.kind == "wheel" and self.value == (0, 0):
            raise ValueError("empty wheel impulse")


@dataclass(frozen=True, slots=True)
class WindowGroup:
    offset_ms: int
    duration_ms: int
    events: tuple[WindowEvent, ...]
    state: WindowState


@dataclass(frozen=True, slots=True)
class WindowTarget:
    token_ids: tuple[int, ...]
    coordinate_mask: tuple[bool, ...]
    text: str
    groups: tuple[WindowGroup, ...]

    @property
    def coordinate_positions(self) -> tuple[int, ...]:
        return tuple(i for i, flag in enumerate(self.coordinate_mask) if flag)

    @property
    def duration_ms(self) -> int:
        return sum(group.duration_ms for group in self.groups)


def cursor_bins(state):
    cursor = state.get("cursor")
    if cursor is None:
        return None
    if not isinstance(cursor, Mapping):
        raise ValueError("cursor must be a mapping")

    def axis(name, ref):
        size = _integer(cursor.get(ref, 1500), ref)
        if size <= 0:
            raise ValueError("cursor reference size must be positive")
        value = _integer(cursor.get(name), name)
        return round(min(size, max(0, value)) * 1023 / size)

    return axis("x", "reference_width"), axis("y", "reference_height")


def _chunks(x, y, lower, upper):
    while x or y:
        dx, dy = min(upper, max(lower, x)), min(upper, max(lower, y))
        yield dx, dy
        x, y = x - dx, y - dy


def events_from_state_change(previous: Mapping, current: Mapping, *, offset_ms: int,
                             action_space: str = "absolute_pointer") -> tuple[WindowEvent, ...]:
    """Convert recording snapshots to edges and one-shot impulses, not state replays."""
    if action_space not in ("absolute_pointer", "relative_mouse"):
        raise ValueError(f"unsupported action space: {action_space!r}")
    if not isinstance(previous, Mapping) or not isinstance(current, Mapping):
        raise ValueError("recorded states must be mappings")
    if _integer(offset_ms, "offset_ms") < 0:
        raise ValueError("negative event offset")
    before, after = WindowState.from_input(previous), WindowState.from_input(current)
    start, end = cursor_bins(previous), cursor_bins(current)
    result = []
    if end is not None and start != end:
        if action_space == "absolute_pointer":
            result.append(WindowEvent(offset_ms, "absolute", end))
        else:
            if start is None:
                raise ValueError("relative_mouse needs the previous cursor")
            for move in _chunks(end[0]-start[0], end[1]-start[1], -512, 511):
                result.append(WindowEvent(offset_ms, "relative", move))
    wheel = current.get("wheel_delta", {})
    if not isinstance(wheel, Mapping):
        raise ValueError("wheel_delta must be a mapping")
    dx, dy = (_integer(wheel.get(axis, 0), axis) for axis in ("dx", "dy"))
    for impulse in _chunks(dx, dy, -32, 32):
        result.append(WindowEvent(offset_ms, "wheel", impulse))
    for kind, old, new in (("key", before.keys_down, after.keys_down),
                           ("button", before.mouse_buttons_down, after.mouse_buttons_down)):
        result.extend(WindowEvent(offset_ms, kind + "_up", name) for name in old if name not in new)
        result.extend(WindowEvent(offset_ms, kind + "_down", name) for name in new if name not in old)
    return tuple(result)


class WindowActionDecoder:
    """Fail-closed parser. A partial event does not mutate the committed state.

    The caller owns deadlines, focus and safety policy. Do not dispatch any
    part of a group before feed() returns it. Discard this instance on error.
    """

    def __init__(self, *, window_ms: int | None = None, initial_state=None, skip_redundant_edges=False):
        # Compatibility hint only. Grouping belongs to the sampler. A real
        # drag can continue past that threshold, and EOS never supplies time.
        if window_ms is not None:
            _window_length(window_ms)
        self.state = WindowState.from_input(initial_state)
        # 仅在线解码容忍已满足的键鼠状态。录制、标注和训练仍严格检查每个边缘。
        self.skip_redundant_edges = skip_redundant_edges
        self.skipped_edges = 0
        self.elapsed_ms = 0
        self.ended = False
        self._failed = False
        self._head = None
        self._axis = None
        self._pointer_mode = None
        self._move = None
        self._wheel = [0, 0]
        self._edges = {}
        self._groups = []

    def feed(self, token_id: int) -> WindowGroup | None:
        if self._failed:
            raise ValueError("window decoder already failed")
        try:
            return self._consume(_integer(token_id, "token_id"))
        except ValueError:
            self._failed = True
            raise

    def _consume(self, token):
        if self.ended:
            raise ValueError("unexpected token after window end")
        if token == WINDOW_END_ID:
            if self._head is not None or self._axis is not None or self._move or any(self._wheel) or self._edges:
                raise ValueError("end inside an incomplete action group")
            if not self._groups:
                raise ValueError("missing explicit action duration")
            self.ended = True
            return None
        if self._head is None:
            if token not in _HEADS:
                raise ValueError(f"invalid action head: {token}")
            self._head = token
            return None
        head, self._head = self._head, None
        if head in _AXIS_HEADS:
            axis, coarse = _AXIS_HEADS[head]
            if self._edges or self._move or any(self._wheel) or token not in _VALUES[:32]:
                raise ValueError("misplaced coordinate or invalid fine code")
            mode = "relative" if axis >= 2 else "absolute"
            if self._pointer_mode is not None and mode != self._pointer_mode:
                raise ValueError("mixed absolute and relative coordinates")
            self._pointer_mode = mode
            value = coarse*32 + _VALUES.index(token) - (512 if axis >= 2 else 0)
            if axis % 2 == 0 and self._axis is None:
                self._axis = value
            elif axis % 2 == 1 and self._axis is not None:
                self._move = WindowEvent(self.elapsed_ms, mode, (self._axis, value))
                self._axis = None
            else:
                raise ValueError("coordinates must be horizontal then vertical")
            return None
        if self._axis is not None:
            raise ValueError("missing vertical coordinate")
        if head in _WHEEL_HEADS:
            index = _WHEEL_HEADS[head]
            axis, negative = divmod(index, 2)
            if self._edges or self._wheel[axis] or token not in _VALUES[1:]:
                raise ValueError("duplicate, misplaced or invalid wheel impulse")
            self._wheel[axis] = _VALUES.index(token) * (-1 if negative else 1)
            return None
        if token not in _MS:
            raise ValueError("invalid duration code")
        duration = _MS[token]
        if head == _HOLD:
            if not duration or self._edges:
                raise ValueError("Hold0 or unfinished simultaneous edges")
        else:
            kind, name = _EDGE_HEADS[head]
            held = self.state.keys_down if kind.startswith("key") else self.state.mouse_buttons_down
            pending = self._edges.get(name)
            if pending is not None and pending.kind != kind:
                # 同一时刻既按又松没有确定的时长，不能猜测为一次点击。
                raise ValueError(f"conflicting simultaneous edges: {name}")
            redundant = pending is not None or (name in held) == kind.endswith("_down")
            if redundant and not self.skip_redundant_edges:
                raise ValueError(f"duplicate or invalid edge: {kind} {name}")
            if redundant:
                # 只忽略这条边缘，不丢掉同组定位、其他按键或末尾时长。
                # 例如左键已松开时 ml三 等价于 Hold三，不能抢跑下一条。
                self.skipped_edges += 1
            else:
                self._edges[name] = WindowEvent(self.elapsed_ms, kind, name)
            if not duration:
                return None
        return self._commit(duration)

    def _commit(self, duration):
        events = [] if self._move is None else [self._move]
        if any(self._wheel):
            events.append(WindowEvent(self.elapsed_ms, "wheel", tuple(self._wheel)))
        keys, buttons = set(self.state.keys_down), set(self.state.mouse_buttons_down)
        for event in self._edges.values():
            controls = keys if event.kind.startswith("key") else buttons
            if event.kind.endswith("_down"):
                controls.add(event.value)
            else:
                controls.remove(event.value)
            events.append(event)
        self.state = WindowState(tuple(keys), tuple(buttons))
        group = WindowGroup(self.elapsed_ms, duration, tuple(events), self.state)
        self._groups.append(group)
        self.elapsed_ms += duration
        self._move = None
        self._wheel = [0, 0]
        self._edges.clear()
        return group

    def finish(self) -> tuple[WindowGroup, ...]:
        if self._failed or not self.ended:
            self._failed = True
            raise ValueError("missing or invalid window end")
        return tuple(self._groups)


class WindowReplyDecoder:
    """Only direct actions or the action line after a note or intent drive input.

    Action IDs also occur inside normal prose and worked examples. Never
    search a string for a plausible pair or dispatch a prefix of a note.
    """

    def __init__(self, tokenizer, *, initial_state=None, skip_redundant_edges=False,
                 allow_thinking=True):
        self.tokenizer = tokenizer
        self.actions = WindowActionDecoder(initial_state=initial_state, skip_redundant_edges=skip_redundant_edges)
        self.intention_ids: tuple[int, ...] = ()
        self.intention_text: str | None = None
        self._text_ids: list[int] = []
        self.in_actions = False
        self.allow_thinking = allow_thinking
        self._inside_note = False

    def _begin_actions(self):
        if not self._text_ids:
            self.in_actions = True
            return
        text = self.tokenizer.decode(self._text_ids, skip_special_tokens=False)
        if not text.endswith(ACTION_LINE):
            return
        if text.startswith(THINK_OPEN) and THINK_CLOSE not in text:
            return  # A line of short codes inside a worked example is still text.
        if not self.allow_thinking and THINK_OPEN in text:
            raise ValueError("当前已关闭推导")
        # Require one public line or a complete, nonempty note followed
        # immediately by the action newline. No blank line or trailing prose.
        body = text.removesuffix(ACTION_LINE)
        if not body or body != body.rstrip() or (body.lstrip().startswith("<") and not body.startswith(THINK_OPEN)):
            return
        note, intent = split_subtask(body)
        if note and not intent:
            # 推导末尾的示例不执行；没有正文时不产生聊天消息或历史换行。
            self.in_actions = True
            return
        if len(intent.splitlines()) != 1 or len(intent) > 8192:
            return
        # Questions and example introductions are prose. Do not execute
        # a line of example codes while a chat response is streaming.
        if intent.endswith(("：", ":", "?", "？")) or "```" in intent:
            return
        self.intention_text = intent
        self.intention_ids = tuple(self.tokenizer.encode(subtask_prefix(intent), add_special_tokens=False))
        self.in_actions = True

    def feed(self, token_id: int) -> WindowGroup | None:
        token = _integer(token_id, "token_id")
        if not self.in_actions and token == THINK_OPEN_ID:
            if not self.allow_thinking or self._text_ids:
                raise ValueError("推导只能在允许时出现一次，且必须位于回复开头")
            self._inside_note = True
        elif not self.in_actions and token == THINK_CLOSE_ID:
            if not self._inside_note:
                raise ValueError("推导结束标签缺少对应起点")
            self._inside_note = False
        # The demonstration may contain hundreds of real action IDs. Do
        # not re-decode the growing prefix for each one inside native tags.
        if not self.in_actions and not self._inside_note and token in _HEADS:
            self._begin_actions()
        if self.in_actions:
            return self.actions.feed(token)
        if token == WINDOW_END_ID:
            raise ValueError("missing actions or incomplete subtask text")
        self._text_ids.append(token)
        return None

    def finish(self) -> tuple[WindowGroup, ...]:
        if not self.in_actions:
            raise ValueError("missing action line")
        return self.actions.finish()


def decode_window_actions(ids: Iterable[int], *, window_ms: int | None = None, initial_state=None) -> tuple[WindowGroup, ...]:
    decoder = WindowActionDecoder(window_ms=window_ms, initial_state=initial_state)
    for token in ids:
        decoder.feed(token)
    return decoder.finish()


def _event_batches(events, window_ms):
    """Retain all impulses. Multiple points or taps at one timestamp need separate ticks."""
    last_offset = -1
    for offset, same_time in groupby(events, key=lambda event: event.offset_ms):
        if offset < last_offset or not 0 <= offset < window_ms:
            raise ValueError("events must be ordered inside [0, window_ms)")
        last_offset = offset
        pending = []
        for event in same_time:
            if event.kind in ("absolute", "relative"):
                split = bool(pending)
            elif event.kind == "wheel":
                split = any(e.kind not in ("absolute", "relative") for e in pending)
            else:
                split = any(e.value == event.value for e in pending)
            if split:
                yield offset, pending
                pending = []
            pending.append(event)
        if pending:
            yield offset, pending


def _space_mouse_batches(batches, window_ms):
    """Separate coincident pointer impulses, without crossing a key or the window end."""
    # The first batch normally keeps its tick, e.g. down/up at 85 -> 85,86.
    # Reserve ticks backwards first so a tap at 319 in a 320 ms prefix fits
    # at 318,319 instead. A chord containing a keyboard edge is immovable.
    scheduled = list(batches)
    latest = window_ms
    for i in range(len(batches) - 1, -1, -1):
        offset, batch = batches[i]
        latest -= MIN_DURATION_MS
        if any(event.kind in ("key_down", "key_up") for event in batch):
            if offset > latest:
                return None
            latest = offset
        scheduled[i] = min(offset, latest), batch
    if latest < 0:
        return None
    earliest = 0
    for i, (offset, batch) in enumerate(scheduled):
        tick = max(earliest, offset)
        scheduled[i] = tick, batch
        earliest = tick + MIN_DURATION_MS
    return scheduled


@lru_cache(maxsize=1)
def _duration_options():
    # Shortest exact spelling of the sub-second remainder only.
    options = {0: ()}
    buckets = sorted((ms for ms in _DT if 0 < ms <= 1000), reverse=True)
    for total in range(1, 1001):
        candidates = [(ms, *options[total-ms]) for ms in buckets if total-ms in options]
        if candidates:
            options[total] = min(candidates, key=len)
    return options


@lru_cache(maxsize=4096)
def _fit_gap(goal, limit, leading):
    # Fit absolute timestamps, not independent gaps. One extra Hold costs
    # two generated tokens; prefer a single 25 ms grid tick when it is
    # within about half a tick. Exact native durations still win above.
    # Always reserve a positive tick for each remaining group.
    goal = max(0 if leading else MIN_DURATION_MS, min(goal, limit))
    if goal in _DT:
        return (goal,) if goal else ()
    rounded = ((goal + 500) // 1000) * 1000
    if 0 < rounded <= limit and abs(rounded - goal) <= TIMING_TOLERANCE_MS:
        goal = rounded
    tens, tail = divmod(goal, 10000)
    seconds, tail = divmod(tail, 1000)
    whole = (10000,) * tens + ((seconds*1000,) if seconds else ())
    if not tail:
        return whole
    options = _duration_options()

    def cost(ms):
        error = abs(ms - tail)
        return error + 13 * max(0, len(options[ms])-1), error, ms

    # Never round a positive edge interval to zero. Intermediate durations
    # reserve room for all remaining events; only the final hold can round up.
    lo = max(1, tail - TIMING_TOLERANCE_MS)
    hi = min(1000, tail + TIMING_TOLERANCE_MS, limit - (goal - tail))
    best = min(range(lo, hi+1), key=cost)
    return whole + options[best]


def _encode_batch(events, duration):
    edges = []
    for event in events:
        if event.kind in ("absolute", "relative"):
            relative = event.kind == "relative"
            for i, value in enumerate(event.value):
                coarse, fine = divmod(value + (512 if relative else 0), 32)
                yield _GRID[i + (2 if relative else 0)][coarse][1], _VALUES[fine]
        elif event.kind == "wheel":
            for axis, value in enumerate(event.value):
                if value:
                    yield _WHEEL[axis*2 + int(value < 0)][1], _VALUES[abs(value)]
        else:
            edges.append(_EDGES[event.kind, event.value])
    for head in edges[:-1]:
        yield head, _DT[0][1]
    yield edges[-1] if edges else _HOLD, _DT[duration][1]


def _exact_durations(ms: int) -> tuple[int, ...]:
    """Spell a known interval without moving a scheduled edge."""
    tens, tail = divmod(ms, 10000)
    seconds, tail = divmod(tail, 1000)
    return (10000,) * tens + ((seconds * 1000,) if seconds else ()) + _duration_options()[tail]


def encode_window_actions(events: Iterable[WindowEvent], *, window_ms: int, initial_state=None,
                          exact_end: bool = False, exact_offsets: bool = False) -> WindowTarget:
    """Encode one event group, including the last hold up to the next real edge.

    Here window_ms is the measured sample duration, not the merge threshold.
    It is training-side input only. The decoder sees no recording timestamps.
    """
    window_ms = _window_length(window_ms)
    batches = list(_event_batches(events, window_ms))
    if len(batches) * MIN_DURATION_MS > window_ms:
        raise ValueError("too many action points for window; refusing to drop events")
    if any(a[0] == b[0] for a, b in zip(batches, batches[1:])):
        spaced = _space_mouse_batches(batches, window_ms)
        if spaced is not None:
            batches = spaced
            # Keep the one-millisecond separation in the target, archived
            # history and known prefix alike. Never edit source timestamps.
            exact_offsets = True
    pairs = []
    elapsed = 0

    def emit(batch, durations):
        nonlocal elapsed
        for i, duration in enumerate(durations):
            pairs.extend(_encode_batch(batch if not i else (), duration))
            elapsed += duration

    def gap(goal, limit, leading):
        if exact_offsets:
            if goal < (0 if leading else MIN_DURATION_MS) or goal > limit:
                raise ValueError("已知前缀包含无法以毫秒分离的操作，不能挪动或丢弃边沿")
            return _exact_durations(goal)
        return _fit_gap(goal, limit, leading)

    if batches:
        budget = window_ms - MIN_DURATION_MS * len(batches)
        emit((), gap(batches[0][0], budget, True))
        for i, (_, batch) in enumerate(batches[:-1]):
            remaining = len(batches) - i - 1
            budget = window_ms - elapsed - MIN_DURATION_MS * remaining
            goal = batches[i+1][0] - elapsed
            emit(batch, gap(goal, budget, False))
    remaining_ms = window_ms - elapsed
    if exact_end or exact_offsets:
        # An observation cut is not a prediction. Never round the history
        # past that cut, even when a shorter spelling is available.
        durations = _exact_durations(remaining_ms)
    else:
        durations = _fit_gap(remaining_ms, remaining_ms + TIMING_TOLERANCE_MS, False)
    emit(batches[-1][1] if batches else (), durations)
    ids = tuple(token for pair in pairs for token in pair) + (WINDOW_END_ID,)
    mask = tuple(head in _AXIS_HEADS for head, _ in pairs for _i in range(2)) + (False,)
    groups = decode_window_actions(ids, initial_state=initial_state)
    return WindowTarget(ids, mask, "".join(_TEXT[token] for token in ids[:-1]), groups)


def describe_action_pair(head: int, value: int) -> dict:
    """Lookup a pair, independent of stream state. Position decides the meaning."""
    _integer(head, "head")
    _integer(value, "value")
    if head in _AXIS_HEADS and value in _VALUES[:32]:
        axis, coarse = _AXIS_HEADS[head]
        bin_id = coarse*32 + _VALUES.index(value)
        meaning = dict(axis=_AXES[axis], bin=bin_id, value=bin_id - (512 if axis >= 2 else 0))
    elif head in _WHEEL_HEADS and value in _VALUES[1:]:
        axis, negative = divmod(_WHEEL_HEADS[head], 2)
        meaning = dict(axis=("wheel_x", "wheel_y")[axis], value=_VALUES.index(value)*(-1 if negative else 1))
    elif head in _EDGE_HEADS and value in _MS:
        kind, name = _EDGE_HEADS[head]
        meaning = dict(kind=kind, name=name, duration_ms=_MS[value])
    elif head == _HOLD and value in _MS and _MS[value]:
        meaning = dict(kind="hold", duration_ms=_MS[value])
    else:
        raise ValueError(f"invalid action pair: {head} {value}")
    return dict(text=_TEXT[head] + _TEXT[value], ids=(head, value), **meaning)


def _lookup_cli():
    import argparse
    import json

    parser = argparse.ArgumentParser(description="查询原生双词元动作，不执行任何输入。")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pair", help="动作文本，首字符必须是空格")
    source.add_argument("--ids", nargs=2, type=int, metavar=("HEAD", "VALUE"))
    source.add_argument("--all", action="store_true", help="输出完整 JSONL 码表")
    args = parser.parse_args()
    if args.all:
        pairs = (pair for _, pair in iter_action_pairs())
    elif args.ids:
        pairs = (args.ids,)
    else:
        pair = next((pair for text, pair in iter_action_pairs() if text == args.pair), None)
        if pair is None:
            parser.error("未匹配动作对，请检查开头的 ASCII 空格、大小写和参数")
        pairs = (pair,)
    for head, value in pairs:
        try:
            print(json.dumps(describe_action_pair(head, value), ensure_ascii=False))
        except ValueError as error:
            parser.error(str(error))


if __name__ == "__main__":
    _lookup_cli()
