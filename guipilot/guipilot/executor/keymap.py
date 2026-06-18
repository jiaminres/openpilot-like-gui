from __future__ import annotations


def build_gui_key_windows_vk_map() -> dict[str, int]:
  mapping: dict[str, int] = {}
  for index, letter in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
    mapping[f"gui_key_{index:03d}"] = ord(letter)
  for offset, digit in enumerate("0123456789", start=26):
    mapping[f"gui_key_{offset:03d}"] = ord(digit)
  for offset, vk in enumerate(range(0x70, 0x7C), start=36):
    mapping[f"gui_key_{offset:03d}"] = vk

  named = {
    48: 0x11,  # CTRL
    49: 0x12,  # ALT
    50: 0x10,  # SHIFT
    51: 0x0D,  # ENTER
    52: 0x1B,  # ESC
    53: 0x09,  # TAB
    54: 0x20,  # SPACE
    55: 0x08,  # BACKSPACE
    56: 0x26,  # UP
    57: 0x28,  # DOWN
    58: 0x25,  # LEFT
    59: 0x27,  # RIGHT
    60: 0x2E,  # DELETE
    61: 0x2D,  # INSERT
    62: 0x24,  # HOME
    63: 0x23,  # END
    64: 0x21,  # PAGE UP
    65: 0x22,  # PAGE DOWN
    66: 0x14,  # CAPS LOCK
  }
  for index, vk in named.items():
    mapping[f"gui_key_{index:03d}"] = vk
  for offset, vk in enumerate(range(0x60, 0x6A), start=67):
    mapping[f"gui_key_{offset:03d}"] = vk
  return mapping


GUI_KEY_WINDOWS_VK = build_gui_key_windows_vk_map()

WINDOWS_MOUSE_BUTTONS = {
  "left": "left",
  "right": "right",
  "middle": "middle",
  "x1": "x1",
  "x2": "x2",
}
