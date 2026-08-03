from types import SimpleNamespace

from guipilot.recorder import recording_page


class _DeferredRoot:
    def __init__(self) -> None:
        self.delay_ms: int | None = None
        self.callback = None

    def after(self, delay_ms: int, callback):
        self.delay_ms = int(delay_ms)
        self.callback = callback
        return "after#desktop-transition"


class _Status:
    def __init__(self) -> None:
        self.value = ""

    def set(self, value: str) -> None:
        self.value = value


def test_open_selector_does_not_capture_desktop_preview(monkeypatch):
    created_selectors = []
    app = SimpleNamespace(
        desktop_selector_transition_after_id="after#open",
        desktop_selector=None,
        desktop_monitor_rectangles=((0, 0, 1920, 1080),),
        _desktop_region_selector_finished=lambda _rectangle: None,
        _restore_after_desktop_region_selector=lambda: None,
        status=_Status(),
        _capture_record_desktop_snapshot=lambda _bounds: (_ for _ in ()).throw(
            AssertionError("desktop preview must be captured after selector close")
        ),
    )

    monkeypatch.setattr(
        recording_page,
        "flush_windows_desktop_composition",
        lambda: True,
    )
    monkeypatch.setattr(
        recording_page,
        "visible_window_snap_rectangles",
        lambda _bounds, *, excluded_process_id: (),
    )
    monkeypatch.setattr(
        recording_page,
        "DesktopRegionSelector",
        lambda *args, **kwargs: created_selectors.append((args, kwargs)) or object(),
    )

    recording_page.RecordingPageMixin._open_desktop_region_selector_after_hide(
        app,
        (0, 0, 1920, 1080),
        (100, 100, 900, 700),
    )

    assert app.desktop_selector_transition_after_id is None
    assert app.desktop_selector is not None
    assert len(created_selectors) == 1


def test_confirmed_selector_captures_before_restoring_main_window(monkeypatch):
    events: list[str] = []
    root = _DeferredRoot()
    status = _Status()
    app = SimpleNamespace(
        root=root,
        status=status,
        desktop_selector=object(),
        desktop_selector_transition_after_id=None,
        desktop_viewport_rect=None,
        _capture_record_desktop_snapshot=lambda _bounds: (
            events.append("capture") or True
        ),
        _restore_after_desktop_region_selector=lambda: events.append("restore"),
        render_record_viewport=lambda: events.append("render"),
    )
    app._capture_desktop_after_selector_close = (
        lambda desktop_bounds, selected_rectangle: (
            recording_page.RecordingPageMixin._capture_desktop_after_selector_close(
                app,
                desktop_bounds,
                selected_rectangle,
            )
        )
    )

    monkeypatch.setattr(
        recording_page,
        "virtual_screen_bounds",
        lambda _root: (0, 0, 1920, 1080),
    )
    monkeypatch.setattr(
        recording_page,
        "flush_windows_desktop_composition",
        lambda: events.append("flush") or True,
    )

    recording_page.RecordingPageMixin._desktop_region_selector_finished(
        app,
        (100, 120, 900, 720),
    )

    assert app.desktop_selector is None
    assert app.desktop_viewport_rect == (100, 120, 900, 720)
    assert app.desktop_selector_transition_after_id == "after#desktop-transition"
    assert root.delay_ms == recording_page.DESKTOP_COMPOSITION_SETTLE_DELAY_MS
    assert events == []

    root.callback()

    assert app.desktop_selector_transition_after_id is None
    assert events == ["flush", "capture", "restore", "render"]
    assert "尺寸：800 × 600" in status.value
