from __future__ import annotations


def build_gui_key_windows_vk_map() -> dict[str, int]:
  # mapping 将项目内部 gui_key_xxx 映射到 Windows Virtual-Key code。
  mapping: dict[str, int] = {}

  # gui_key_000..025 对应 A..Z。
  for index, letter in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
    mapping[f"gui_key_{index:03d}"] = ord(letter)

  # gui_key_026..035 对应数字 0..9。
  for offset, digit in enumerate("0123456789", start=26):
    mapping[f"gui_key_{offset:03d}"] = ord(digit)

  # gui_key_036..047 对应 F1..F12，Windows VK 范围是 0x70..0x7B。
  for offset, vk in enumerate(range(0x70, 0x7C), start=36):
    mapping[f"gui_key_{offset:03d}"] = vk

  # named 覆盖常用控制键和导航键。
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

  # 将命名键写入同一套 gui_key_xxx 命名空间。
  for index, vk in named.items():
    mapping[f"gui_key_{index:03d}"] = vk

  # gui_key_067..076 对应小键盘数字 0..9。
  for offset, vk in enumerate(range(0x60, 0x6A), start=67):
    mapping[f"gui_key_{offset:03d}"] = vk
  return mapping


# GUI_KEY_WINDOWS_VK 是执行器和输入轮询共享的默认键盘映射。
GUI_KEY_WINDOWS_VK = build_gui_key_windows_vk_map()

# WINDOWS_MOUSE_BUTTONS 保留外部名称到内部名称的稳定映射。
WINDOWS_MOUSE_BUTTONS = {
  "left": "left",
  "right": "right",
  "middle": "middle",
  "x1": "x1",
  "x2": "x2",
}
