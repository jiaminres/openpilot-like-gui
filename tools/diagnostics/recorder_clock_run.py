"""One bounded, isolated run of the actual recorder against the clock target."""
import argparse
import ctypes as c
from ctypes import wintypes as w
import json
from pathlib import Path
import sys
import threading
import time
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from guipilot.capture import input_state as raw
from guipilot.recorder import record_session as rec
from guipilot.recorder.processes import write_recorder_control_command
from tools.diagnostics.recorder_raw_clock_probe import install_probe


class _GuardedSource:
    """Guard the outermost frame call, including any internal backend fallback."""

    def __init__(self, source, visible):
        self._source = source
        self._visible = visible

    def frame(self):
        if not self._visible():
            raise RuntimeError('Test viewport moved or covered, stopping')
        pixels = self._source.frame()
        if not self._visible():
            raise RuntimeError('Test viewport changed during grab')
        return pixels

    def __getattr__(self, name):
        # Preserve the source's close/pause lifecycle and backend diagnostics.
        return getattr(self._source, name)


def _guard_factory(factory, bbox, visible):
    def create(*, region):
        if region is None or region.bbox != bbox or not visible():
            raise RuntimeError('Test viewport does not match the visible target')
        return _GuardedSource(factory(region=region), visible)
    return create


def clock_pairs():
    k = c.windll.kernelbase
    qit = k.QueryInterruptTimePrecise
    qit.argtypes = [c.POINTER(c.c_ulonglong)]
    qit.restype = None
    coarse = c.windll.kernel32.GetTickCount64
    coarse.restype = c.c_ulonglong
    rows = []
    for _ in range(48):
        v = c.c_ulonglong()
        a = time.perf_counter()
        qit(c.byref(v))
        b = time.perf_counter()
        rows.append(dict(qpc_s=(a+b)/2,interrupt_ms=v.value/10000,
                         bracket_us=(b-a)*1e6,tick_ms=coarse(),unix_ns=time.time_ns()))
        time.sleep(.001)
    return rows


def main():
    args = argparse.ArgumentParser()
    args.add_argument('--out', type=Path, required=True)
    args.add_argument('--seconds', type=float, default=360)
    args.add_argument('--fps', type=int, choices=(60, 120), default=int(rec.DEFAULT_CONTINUOUS_CAPTURE_FPS))
    args.add_argument('--target', type=Path, help="Directory of the running test board")
    opt = args.parse_args()
    root = opt.out.resolve(strict=True)
    ready = json.loads(((opt.target or root)/'ready.json').read_text(encoding='utf-8-sig'))
    hwnd = int(ready['hwnd'])
    box = ready['bbox']
    left, top, width, height = (int(box[k]) for k in ('left','top','width','height'))
    if not (0 < width <= 800 and 0 < height <= 600 and 10<=opt.seconds<=1200):
        raise ValueError('Unsafe target size or duration')
    if (root/'recording').exists() or (root/'raw-report.json').exists():
        raise ValueError('Choose a fresh test directory')
    u = c.windll.user32
    u.GetForegroundWindow.restype = w.HWND
    u.GetAncestor.restype = w.HWND
    u.GetAncestor.argtypes = [w.HWND,w.UINT]
    u.WindowFromPoint.argtypes = [w.POINT]
    u.WindowFromPoint.restype = w.HWND
    def visible():
        points=((left,top),(left+width-1,top),(left,top+height-1),
                (left+width-1,top+height-1),(left+width//2,top+height//2))
        return all(u.GetAncestor(u.WindowFromPoint(w.POINT(x,y)),2)==hwnd for x,y in points)
    # Restrict persisted input and images to the designated local test surface.
    rec.configure_windows_dpi_awareness()
    if not visible():
        raise RuntimeError('Test viewport is not wholly on the target')
    create = _guard_factory(rec.create_recording_source,
                            (left, top, left + width, top + height), visible)
    poll = raw.WindowsRawInputStatePoller
    mouse, key = poll._on_raw_mouse, poll._on_raw_keyboard
    def gated_mouse(self, **event):
        if event['button_flags'] & 3 and u.GetForegroundWindow()==hwnd:
            mouse(self, event_timestamp_s=event['event_timestamp_s'], dx=0, dy=0,
                  button_flags=event['button_flags'] & 3, button_data=0)
    def gated_key(self, **event):
        if event['vkey'] == 65 and u.GetForegroundWindow() == hwnd:
            key(self, **event)
    parsed = rec.build_arg_parser().parse_args([
        '--output-dir',str(root/'recording'),'--system-prompt','Isolated local clock experiment.',
        '--title','Recorder clock comparison','--viewport-left',str(left),'--viewport-top',str(top),
        '--viewport-width',str(width),'--viewport-height',str(height),
        '--continuous-capture-fps',str(opt.fps),
        '--control-file',str(root/'ctl'),'--control-generation','clock'])
    done = threading.Event()
    def bounded_finish():
        end = time.monotonic()+opt.seconds
        while not done.wait(.1):
            if time.monotonic()>=end or (root/'stop-recorder').exists():
                write_recorder_control_command(root/'ctl','finish',control_generation='clock')
                return
    events=[]
    cal=clock_pairs()
    watcher=threading.Thread(target=bounded_finish,daemon=True)
    undo=install_probe(hwnd, events)
    try:
        with (patch.object(rec, "create_recording_source", create),
              patch.object(poll, "_on_raw_mouse", gated_mouse),
              patch.object(poll, "_on_raw_keyboard", gated_key)):
            watcher.start()
            result=rec.run_recording_session(parsed)
        (root/'recorder-summary.json').write_text(json.dumps(result,ensure_ascii=False),encoding='utf-8')
    finally:
        done.set()
        if watcher.is_alive():
            watcher.join(1)
        undo()
        (root/'raw-report.json').write_text(json.dumps({'events':events,'clock_before':cal,
            'clock_after':clock_pairs()},ensure_ascii=False),encoding='utf-8')
    print('Recorder closed; probe observations:',len(events),flush=True)


if __name__ == '__main__':
    main()
