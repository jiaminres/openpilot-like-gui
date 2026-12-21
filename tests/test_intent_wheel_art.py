"""Production wheel rendering and geometry, without opening a Tk window."""
import math

import pytest

from guipilot.recorder import intent_wheel as wheel


def _polar(diameter, degrees, radius):
    angle = math.radians(degrees)
    center = diameter // 2
    return round(center + radius * math.sin(angle)), round(center - radius * math.cos(angle))


@pytest.mark.parametrize("diameter", [320, 384, 480])
def test_dead_zone_outer_limit_and_clockwise_sectors(diameter):
    center = diameter // 2
    dead = round(diameter * .223)
    assert wheel.pick(center, center, diameter, 6) is None
    assert wheel.pick(center, center - dead, diameter, 6) is None
    assert wheel.pick(center, center - dead - 1, diameter, 6) == 0
    assert wheel.pick(0, 0, diameter, 6) == -1
    for i in range(6):
        angle = i * 60
        for offset in (-29, 0, 29):
            assert wheel.pick(*_polar(diameter, angle + offset, .35 * diameter), diameter, 6) == i
        assert wheel.pick(*_polar(diameter, angle, .50 * diameter), diameter, 6) == -1
    for i in range(7):
        for offset in (-24, 0, 24):
            assert wheel.pick(*_polar(diameter, i * 360/7 + offset, .35 * diameter), diameter, 7) == i


def test_placement_stays_in_viewport_when_it_fits_and_on_monitor_otherwise():
    monitor = (-1920, -100, 0, 980)
    large = (-1600, 20, 1100, 850)
    assert wheel.wheel_size(large, monitor, 1.5) == 384
    assert wheel.wheel_size(large, monitor, 4) == 480
    assert wheel.place(large, monitor, (-1900, -90), 384, 384) == (-1600, 20)
    assert wheel.place(large, monitor, (-510, 860), 384, 384) == (-884, 486)
    assert wheel.place(large, monitor, (-1050, 400), 420, 200) == (-1260, 300)
    tiny = (-120, -100, 120, 80)
    size = wheel.wheel_size(tiny, monitor, 2)
    assert size == 320
    assert wheel.place(tiny, monitor, (-10, -95), size, size) == (-320, -100)
    small_monitor = (-301, -150, 0, 143)
    small = wheel.wheel_size(tiny, small_monitor, 2)
    assert small % 2 == 0 and 0 < small <= 293


class _Font:
    """Variable advances ensure a character-count cutoff cannot pass."""

    def __init__(self, **_):
        pass

    def measure(self, text):
        return sum({"i": 2, "W": 10, "…": 5, " ": 3}.get(c, 12) for c in text)


def test_caption_wraps_measured_pixels_not_codepoint_count():
    font = _Font()
    assert wheel.fit("  跑图\n  Wi  ", font, 39) == "跑图 Wi"
    assert wheel.fit("iii进门", font, 23) == "iii进…"
    assert wheel.fit("WWW进门", font, 23) == "W…"
    assert wheel.fit("跑图iii进门", font, 24, lines=2) == "跑图\niii进…"
    assert wheel.fit("跑图iii进", font, 24, lines=2) == "跑图\niii进"


class _Canvas:
    def delete(self, key):
        assert key == "all"
        self.labels = []

    def create_image(self, x, y, *, image, anchor):
        assert (x, y, anchor) == (0, 0, "nw")
        self.photo = image

    def create_text(self, x, y, *, text, **_):
        self.labels.append((x, y, text))


def test_only_artwork_is_cached_and_labels_match_actual_hit_zones(monkeypatch):
    monkeypatch.setattr(wheel.tkfont, "Font", _Font)
    monkeypatch.setattr(wheel.ImageTk, "PhotoImage", lambda image, master: (image, master))
    actions = [wheel.RadialAction(name, "preset", name, active=i == 1)
               for i, name in enumerate(("跑图", "接任务", "整理背包", "拾取"))]
    actions += [wheel.RadialAction("手写任务", "custom"), wheel.RadialAction("未命名段", "unlabeled")]
    first, second = _Canvas(), _Canvas()
    before = wheel.draw_wheel(first, actions, 0, 384)
    assert before is first.photo and before[1] is first
    assert before[0].size == (384, 384) and before[0].mode == "RGBA"
    assert before[0].getpixel((0, 0))[3] == 0
    assert before[0].getpixel((192, 192))[3] == 255
    for index, action in enumerate(actions):
        x, y = next((x, y) for x, y, text in first.labels if text == action.label)
        assert wheel.pick(x, y, 384, len(actions)) == index
    actions[0] = wheel.RadialAction("回城", "preset", "返回城镇")
    after = wheel.draw_wheel(second, actions, 0, 384)
    assert after[0] is before[0] and after[1] is second
    texts = {text for _, _, text in second.labels}
    assert {"回城", "返回城镇"} <= texts and "跑图" not in texts
    assert wheel.draw_wheel(second, actions, 1, 384)[0] is not after[0]
    assert "已选 · 再按取消" in [text for _, _, text in second.labels]
    wheel.draw_wheel(second, actions, 5, 384)
    assert "切换任务段" in [text for _, _, text in second.labels]
    assert any(text.replace("\n", "") == "新开一段，稍后补名" for _, _, text in second.labels)
    actions.append(wheel.RadialAction("恢复监督", "context_only", active=True))
    wheel.draw_wheel(second, actions, 6, 384)
    labels = {text: (x, y) for x, y, text in second.labels}
    assert "静默中" in labels and "再次确认恢复监督" in labels
    assert wheel.pick(*labels["恢复监督"], 384, 7) == 6
    assert wheel.pick(*labels["未命名段"], 384, 7) == 5
