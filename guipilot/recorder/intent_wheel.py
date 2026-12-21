"""Shared rendering and hit testing for the recording wheel and its sandbox preview."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import tkinter.font as tkfont

from PIL import Image, ImageDraw, ImageTk

from .live_annotation_hotkey import radial_sector_index
from .theme import FONT, glyph

SHELL = "#10152D"
ACCENTS = ("#60F1D1", "#BBA6FF", "#7FC5FF", "#FFD192", "#81E3F6", "#BBCDF7", "#F2A7DE")
WASHES = ("#164559", "#43316C", "#203E6A", "#4D3552", "#1E3C55", "#2D3554", "#512E58")


@dataclass(frozen=True, slots=True)
class RadialAction:
    label: str
    action: str
    user_instruction: str = ""
    enabled: bool = True
    active: bool = False


def wheel_size(viewport, screen, scaling):
    # Keep readable labels on narrow viewports, but never place controls off-screen.
    preferred = round(384 * max(1., min(1.25, scaling / 1.5)))
    limit = min(screen[2] - screen[0], screen[3] - screen[1])
    return min(preferred, max(320, min(viewport[2:]) - 12), limit) // 2 * 2


def place(bounds, screen, point, width, height):
    """Use the monitor edges when the selected capture area is smaller than the wheel."""
    x, y, w, h = bounds
    left, top, right, bottom = screen

    def axis(value, size, start, extent, lo, hi):
        if min(start + extent, hi) - max(start, lo) >= size:
            lo, hi = max(start, lo), min(start + extent, hi)
        return max(lo, min(hi - size, value - size // 2))

    return axis(point[0], width, x, w, left, right), axis(point[1], height, y, h, top, bottom)


def pick(x, y, diameter, count):
    radius = diameter // 2
    distance = math.hypot(x - radius, y - radius)
    if distance > diameter * .487:
        return -1
    return radial_sector_index(x, y, center_x=radius, center_y=radius, sector_count=count,
                               dead_zone_radius=round(diameter * .223))


def _mix(a, b, frac):
    return tuple(round(x * (1-frac) + y * frac)
                 for x, y in zip(bytes.fromhex(a[1:]), bytes.fromhex(b[1:])))


def _point(n, i, count):
    angle = math.radians(360 * i / count - 90)
    return (round(n * (.5 + .349 * math.cos(angle))), round(n * (.5 + .349 * math.sin(angle))))


@lru_cache(maxsize=18)
def artwork(diameter, selected, enabled, active, silent=False):
    """Cache only the painted surface. Session text and Tk photos are never global."""
    scale = 3
    n = diameter * scale
    image = Image.new("RGBA", (n, n))
    pen = ImageDraw.Draw(image)

    def circle(radius):
        a = round(n * (.5 - radius))
        return a, a, n-a-1, n-a-1

    pen.ellipse(circle(.494), fill=SHELL, outline="#384464", width=scale)
    count = len(enabled)
    half_sector = 180 / count
    for i in range(count):
        accent = ACCENTS[i]
        focus = selected == i and enabled[i]
        angle = i * 360 / count - 90
        start, end = angle - half_sector + .62, angle + half_sector - .62
        base = WASHES[i] if enabled[i] else "#232B40"
        pen.pieslice(circle(.477), start, end, fill=base)
        # A narrow rim identifies a sector even against a game with a busy background.
        pen.arc(circle(.486), start+.7, end-.7, fill=accent if enabled[i] else "#505974",
                width=(5 if focus else 2)*scale)
        for band in range(45):
            radius = .477 - .0058 * band
            tone = (_mix(accent, "#FFFFFF", .04 + .32 * band / 44) if focus else
                    _mix(base, SHELL, .03 + .53 * band / 44))
            pen.arc(circle(radius), start, end, fill=tone, width=math.ceil(n * .0065))
        cx, cy = _point(n, i, count)
        cy -= round(n * .033)
        color = SHELL if focus else accent if enabled[i] else "#A0AAC2"
        size = round(n * .066)
        r = size // 2
        box = (cx-r, cy-r, cx+r, cy+r)
        if i < 4 or i == 6:
            pen.rounded_rectangle(box, radius=round(size*.30), fill=color)
        else:
            icon = glyph("review" if i == 4 else "folder", color, size)
            image.alpha_composite(icon, (cx-r, cy-r))
        if i == active or (i == 6 and silent):
            bx, by = cx + r, cy - r
            br = max(3, round(n*.015))
            pen.ellipse((bx-br, by-br, bx+br, by+br), fill="#46E7AE", outline=SHELL, width=scale)
            pen.line([(bx-br//2, by), (bx-1, by+br//3), (bx+br//2, by-br//3)],
                     fill=SHELL, width=scale, joint="curve")

    pen.ellipse(circle(.225), fill=SHELL)
    highlight = ACCENTS[selected] if selected is not None and enabled[selected] else "#7D8DD0"
    pen.ellipse(circle(.211), fill="#171E3B", outline=_mix(highlight, SHELL, .38), width=scale)
    if selected is not None:
        mid = selected * 360 / count - 90
        pen.arc(circle(.216), mid-18, mid+18, fill=highlight, width=scale*3)
    else:
        icon = glyph("brand", "#FFFFFF", int(n * .075))
        image.alpha_composite(icon, ((n-icon.width)//2, round(.37*n)))
    result = image.resize((diameter, diameter), Image.Resampling.LANCZOS)
    result.putalpha(result.getchannel("A").point(lambda c: 255 if c >= 120 else 0))
    return result


def fit(text, font, width, lines=1):
    """Wrap by measured pixels, including mixed CJK/Latin strings."""
    remaining = " ".join(text.split())
    chunks = []
    for line in range(lines):
        if font.measure(remaining) <= width:
            chunks.append(remaining)
            break
        suffix = "…" if line == lines - 1 else ""
        lo, hi = 0, len(remaining)
        while hi-lo > 1:
            mid = (lo + hi)//2
            if font.measure(remaining[:mid] + suffix) <= width:
                lo = mid
            else:
                hi = mid
        if not suffix:
            boundary = max((remaining.rfind(c, 0, lo) + 1 for c in "，。；、：,; "), default=0)
            if boundary >= lo * .55:
                lo = boundary
        chunks.append(remaining[:lo].rstrip() + suffix)
        remaining = remaining[lo:].lstrip()
    return "\n".join(chunks)


def draw_wheel(canvas, actions, selected, diameter):
    n = diameter
    enabled = tuple(a.enabled for a in actions)
    active = next((i for i, a in enumerate(actions) if a.active and a.action != "context_only"), None)
    silent = any(a.action == "context_only" and a.active for a in actions)
    photo = ImageTk.PhotoImage(artwork(n, selected, enabled, active, silent), master=canvas)
    canvas.delete("all")
    canvas.create_image(0, 0, anchor="nw", image=photo)
    fonts = {}
    canvas.wheel_fonts = fonts

    def write(x, y, text, px, color, width=None, lines=1, bold=True):
        size = max(10, round(px*n/384))
        key = (size, bold)
        if key not in fonts:
            fonts[key] = tkfont.Font(root=canvas, family=FONT, size=-size, weight="bold" if bold else "normal")
        font = fonts[key]
        caption = text if width is None else fit(text, font, round(n*width), lines)
        canvas.create_text(x, y, text=caption, fill=color, font=font, justify="center")

    for i, action in enumerate(actions):
        x, y = _point(n, i, len(actions))
        focus = i == selected and action.enabled
        if i < 4 or action.action == "context_only":
            digit = "5" if action.action == "context_only" else str(i+1)
            write(x, y-round(.033*n), digit, 16, ACCENTS[i] if focus else SHELL)
        write(x, y+round(.037*n), action.label, 15,
              SHELL if focus else "#F7F8FF" if action.enabled else "#A3AFC6", .195)

    cx = n//2
    if selected is None:
        title = ("待切换" if active is not None else "静默中" if silent else "未选择")
        write(cx, .498*n, title, 19, "#F2A7DE" if silent else "#FFFFFF")
        write(cx, .566*n, "↑ ↓ 选择 · 回车确认", 13, "#9CB5EA")
        write(cx, .622*n, "Esc 生效" if active is not None else "Esc 原样返回", 12, "#A3ACC9", bold=False)
    else:
        action = actions[selected]
        lead = {"preset": "切换任务",
                "custom": "自定义任务", "unlabeled": "切换任务段",
                "context_only": "静默中" if silent else "开启静默",
                "empty": "设置快捷任务"}[action.action]
        detail = {"empty": f"填写槽位 {selected+1}", "custom": "输入任务内容",
                  "context_only": "再次确认恢复监督" if silent else "只留上下文\n不作训练目标",
                  "unlabeled": "新开一段，稍后补名"}.get(action.action, action.user_instruction)
        if action.active and action.action != "context_only":
            lead = "已选 · 再按取消"
            detail = action.user_instruction or "未命名段"
        write(cx, .366*n, lead, 13, ACCENTS[selected])
        write(cx, .5*n, detail, 15, "#FFFFFF", None if action.action == "context_only" else .345, 3)
        hint = ("Esc 生效" if active is not None else "Esc 退出") + (" · 静默" if silent else "")
        write(cx, .633*n, hint, 12, "#BDC9E3", bold=False)
    return photo
