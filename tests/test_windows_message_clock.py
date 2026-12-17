"""Deterministic message-time mapping without a GUI, input, or capture."""
import pytest

from guipilot.capture.windows_message_clock import WindowsMessageClock


class BootClock:
    """Independent precise boot, coarse tick and performance-counter phases."""

    def __init__(self, ms):
        self.ms = ms
        self.offset_ns = 123_456_700
        self.perf_reads = 0

    def perf(self):
        self.perf_reads += 1
        return self.ms * 1_000_000 + self.offset_ns

    def converter(self):
        return WindowsMessageClock(
            interrupt_time_100ns=lambda: self.ms * 10_000,
            uptime_ms=lambda: (self.ms // 16) * 16,
            perf_counter_ns=self.perf,
        )


def test_delayed_message_uses_original_stamp_and_precise_anchor_not_coarse_tick():
    boot = BootClock(1_007)
    clock = boot.converter()
    boot.ms = 120_112
    calibration_reads = boot.perf_reads
    start = clock.to_perf_counter_s(976)
    assert start == pytest.approx(.976 + .1234567, abs=1e-10)
    assert clock.to_perf_counter_s(976) == start  # Preserve ties exactly.
    assert clock.to_perf_counter_s(992)-start == pytest.approx(.016)
    assert boot.perf_reads == calibration_reads


def test_wrap_with_delayed_signed_and_unsigned_messages_and_long_running_pump():
    wrap = 1 << 32
    boot = BootClock(wrap-10)
    clock = boot.converter()
    boot.ms = wrap + 32
    old = clock.to_perf_counter_s(wrap-2)
    assert clock.to_perf_counter_s(-2) == old
    assert clock.to_perf_counter_s(0)-old == pytest.approx(.002, abs=1e-9)
    boot.ms += 2*wrap  # Choice of era is not pinned to when the pump started.
    assert clock.to_perf_counter_s(0) == pytest.approx(3*wrap/1000+.1234567, abs=2e-9, rel=0)


def test_best_bracket_ignores_scheduler_pause():
    # For the single tightest bracket, the midpoint is 101,001,000 ns.
    coords = iter([100_000_000, 109_000_000, 101_000_000, 101_002_000] + [101_000_000, 101_010_000]*6)
    clock = WindowsMessageClock(interrupt_time_100ns=lambda: 1_000_000,
                                uptime_ms=lambda: 96, perf_counter_ns=lambda: next(coords))
    assert clock.to_perf_counter_s(96) == pytest.approx(.097001, abs=1e-12)


def test_mismatched_or_unbounded_anchors_are_not_used():
    with pytest.raises(RuntimeError, match="align"):
        WindowsMessageClock(interrupt_time_100ns=lambda: 1_000_000_000,
                            uptime_ms=lambda: 100, perf_counter_ns=lambda: 20000)
    coords = iter([100_000_000, 150_000_000]*8)
    with pytest.raises(RuntimeError, match="align"):
        WindowsMessageClock(interrupt_time_100ns=lambda: 1_000_000,
                            uptime_ms=lambda: 100, perf_counter_ns=lambda: next(coords))


@pytest.mark.parametrize("bad", [True, 1.0, None, -(1<<31)-1, 1<<32])
def test_refuses_invalid_msg_values(bad):
    with pytest.raises(ValueError, match="DWORD"):
        BootClock(1234).converter().to_perf_counter_s(bad)


def test_rejects_unrepresentable_age_and_before_boot():
    boot = BootClock(32)
    clock = boot.converter()
    with pytest.raises(ValueError, match="era"):
        clock.to_perf_counter_s(-15)  # Would precede boot.
    with pytest.raises(ValueError, match="era"):
        clock.to_perf_counter_s(73)  # Would be in the future.
    boot.ms = (1 << 32) + 32
    with pytest.raises(ValueError, match="era"):
        clock.to_perf_counter_s(32+(1<<31))
