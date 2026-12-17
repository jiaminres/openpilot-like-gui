"""Interactive UI fixture: no capture, registered hotkeys, input injection or session writes."""
from __future__ import annotations

import argparse
import tkinter as tk

from guipilot.capture import configure_windows_dpi_awareness
from guipilot.recorder import live_annotation as live


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--empty", action="store_true")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    configure_windows_dpi_awareness()
    root = tk.Tk()
    root.withdraw()
    demo = live.LiveRecordingOverlay.preview(root, empty=args.empty)
    root.after(max(5, min(args.timeout, 240))*1000, demo._close_radial)
    root.wait_window(demo.radial_window)
    root.destroy()


if __name__ == "__main__":
    main()
