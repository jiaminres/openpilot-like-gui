"""Supervision is attached to the recording clock, never to a merge width.

All intervals are [start_us, end_us) in *capture* time. Intervals do not
change grouping, causal history, or whether an observation is usable.
"""
from __future__ import annotations

from bisect import bisect_right


def validate_ranges(ranges: list) -> None:
    if not isinstance(ranges, list):
        raise ValueError("supervision_ranges_us 必须是列表")
    previous_end = 0
    for item in ranges:
        if (not isinstance(item, dict) or set(item) != {"start_us", "end_us", "mode"}
                or type(item["start_us"]) is not int or type(item["end_us"]) is not int
                or item["mode"] not in ("include", "exclude")
                or not previous_end <= item["start_us"] < item["end_us"]):
            raise ValueError("监督时间范围无效：时间须为非负整数微秒，按顺序排列且不得重叠")
        previous_end = item["end_us"]


class CaptureSupervision:
    """Sorted disjoint intervals; default is the mode captured by the recorder."""

    def __init__(self, session):
        self.ranges = session.get("supervision_ranges_us", [])
        validate_ranges(self.ranges)
        self.starts = tuple(r["start_us"] for r in self.ranges)

    def at(self, timestamp_us: int | None) -> str | None:
        if timestamp_us is None:
            return None
        i = bisect_right(self.starts, timestamp_us) - 1
        if i >= 0 and timestamp_us < self.ranges[i]["end_us"]:
            return self.ranges[i]["mode"]
        return None

    def paint(self, spans, mode: str) -> list[dict]:
        """Sweep both sets once; the explicit selection wins on overlaps."""
        if mode not in ("include", "exclude"):
            raise ValueError("请选择静默或参与监督")
        points = []
        for item in self.ranges:
            points.extend(((item["start_us"], 0, item["mode"]), (item["end_us"], 0, "")))
        for start, end in spans:
            if type(start) is not int or type(end) is not int or not 0 <= start < end:
                raise ValueError("选中的截图时间范围无效")
            points.extend(((start, 1, 1), (end, 1, -1)))
        # End an old interval before starting an adjacent one. No fragment
        # can reach a future append unless its screenshot is also selected.
        result = []
        previous = active = 0
        base = ""
        for at, layer, value in sorted(points):
            current = mode if active else base
            if current and previous < at:
                if result and result[-1]["end_us"] == previous and result[-1]["mode"] == current:
                    result[-1]["end_us"] = at
                else:
                    result.append({"start_us": previous, "end_us": at, "mode": current})
            if layer:
                active += value
            else:
                base = value
            previous = at
        return result
