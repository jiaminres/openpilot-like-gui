from __future__ import annotations

from pathlib import Path
import math

from PIL import Image, ImageDraw, ImageFont


OUT = Path(__file__).resolve().parent

W, H = 2000, 1080
BG = "#f3f6fa"
PANEL = "#ffffff"
BORDER = "#cdd7e6"
TEXT = "#0f172a"
MUTED = "#64748b"
BLUE = "#2378d4"
GREEN = "#2f9461"
PURPLE = "#8055b2"
ORANGE = "#d57a2a"
RED = "#d95b63"
TEAL = "#0b8a8f"
SOFT_RED = "#fff0f1"
SOFT_GREEN = "#eaf8ef"
SOFT_YELLOW = "#fff7e8"
LINE = "#d9e2ef"

FONT_PATHS = [
  Path("C:/Windows/Fonts/msyh.ttc"),
  Path("C:/Windows/Fonts/simhei.ttf"),
  Path("C:/Windows/Fonts/arial.ttf"),
]
FONT_PATH = next((path for path in FONT_PATHS if path.exists()), None)


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
  if FONT_PATH is not None:
    return ImageFont.truetype(str(FONT_PATH), size=size, index=0)
  return ImageFont.load_default()


F12 = font(12)
F13 = font(13)
F14 = font(14)
F15 = font(15)
F16 = font(16)
F18 = font(18)
F20 = font(20)
F22 = font(22)
F26 = font(26)
F30 = font(30)
F36 = font(36)


def rr(
  draw: ImageDraw.ImageDraw,
  box: tuple[int, int, int, int],
  radius: int = 8,
  fill: str = PANEL,
  outline: str | None = BORDER,
  width: int = 1,
) -> None:
  draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def label(
  draw: ImageDraw.ImageDraw,
  xy: tuple[int, int],
  value: str,
  fill: str = TEXT,
  face: ImageFont.ImageFont = F16,
  anchor: str | None = None,
) -> None:
  draw.text(xy, value, fill=fill, font=face, anchor=anchor)


def button(
  draw: ImageDraw.ImageDraw,
  box: tuple[int, int, int, int],
  value: str,
  fill: str = BLUE,
  outline: str | None = None,
  fg: str = "white",
  face: ImageFont.ImageFont = F16,
) -> None:
  rr(draw, box, 8, fill, outline or fill, 1)
  x1, y1, x2, y2 = box
  label(draw, ((x1 + x2) // 2, (y1 + y2) // 2), value, fg, face, "mm")


def field(
  draw: ImageDraw.ImageDraw,
  box: tuple[int, int, int, int],
  name: str,
  value: str = "",
  face: ImageFont.ImageFont = F14,
) -> None:
  x1, y1, _, _ = box
  label(draw, (x1, y1 - 24), name, MUTED, F14)
  rr(draw, box, 7, "#ffffff", BORDER, 1)
  if value:
    label(draw, (x1 + 14, y1 + 12), value, TEXT, face)


def small_metric(
  draw: ImageDraw.ImageDraw,
  box: tuple[int, int, int, int],
  name: str,
  value: str,
  accent: str = BLUE,
) -> None:
  rr(draw, box, 8, PANEL, BORDER, 1)
  x1, y1, _, y2 = box
  label(draw, (x1 + 16, y1 + 14), name, MUTED, F14)
  label(draw, (x1 + 16, y1 + 42), value, TEXT, F22)
  draw.rectangle((x1, y1, x1 + 5, y2), fill=accent)


def header(draw: ImageDraw.ImageDraw, active: str = "训练") -> None:
  draw.rectangle((0, 0, W, 58), fill=PANEL, outline=BORDER)
  label(draw, (24, 18), "GUI Recorder Studio", TEXT, F20)
  tabs = ["录制", "标注", "回放", "训练", "设置"]
  x = 255
  for tab in tabs:
    fill = TEXT if tab == active else MUTED
    label(draw, (x, 20), tab, fill, F16)
    if tab == active:
      draw.rectangle((x - 8, 55, x + 40, 58), fill=BLUE)
    x += 76


def draw_session_timeline(
  draw: ImageDraw.ImageDraw,
  box: tuple[int, int, int, int],
  title: str = "训练数据序列",
  progress: float = 0.46,
  show_gallery: bool = True,
) -> None:
  sessions = [
    ("Session 1", 0.24, BLUE),
    ("Session 2", 0.42, GREEN),
    ("Session 3", 0.34, PURPLE),
  ]
  x1, y1, x2, _ = box
  rr(draw, box, 8, PANEL, BORDER, 1)
  label(draw, (x1 + 18, y1 + 16), title, TEXT, F20)
  label(draw, (x2 - 18, y1 + 20), "一轮 epoch = 跑完全部选中 session", MUTED, F14, "ra")
  bar_x1, bar_y1, bar_x2 = x1 + 28, y1 + 64, x2 - 28
  bar_h = 14
  cur = bar_x1
  total_w = bar_x2 - bar_x1
  marks: list[int] = []
  for name, frac, color in sessions:
    width = int(total_w * frac)
    rr(draw, (cur, bar_y1, cur + width, bar_y1 + bar_h), 6, color, color, 1)
    label(draw, (cur + 8, bar_y1 + 26), name, MUTED, F13)
    marks.append(cur + width)
    cur += width
  draw.line((bar_x1, bar_y1 + 38, bar_x2, bar_y1 + 38), fill=LINE, width=1)
  for mark in marks[:-1]:
    draw.line((mark, bar_y1 - 8, mark, bar_y1 + 48), fill="#1f2937", width=2)
  handle_x = int(bar_x1 + total_w * progress)
  draw.ellipse((handle_x - 9, bar_y1 - 4, handle_x + 9, bar_y1 + 18), fill="#ffffff", outline=BLUE, width=3)
  label(draw, (handle_x, bar_y1 + 58), "当前", BLUE, F13, "mm")
  label(draw, (bar_x1, bar_y1 + 82), "已完成 epoch: 2 / 5    当前 epoch: 17.5 / 50.0 分钟", TEXT, F16)
  if show_gallery:
    gallery_x = bar_x1
    gallery_y = bar_y1 + 115
    card_w = min(126, max(80, int((bar_x2 - bar_x1 - 60) / 6)))
    fills = ["#cfe3f6", "#d9efe2", "#ead9f4", "#f4dad9", "#d5eef0", "#eee4d8"]
    for index in range(6):
      rr(draw, (gallery_x, gallery_y, gallery_x + card_w, gallery_y + 62), 8, fills[index], fills[index], 1)
      rr(
        draw,
        (gallery_x + 14, gallery_y + 14, gallery_x + card_w - 14, gallery_y + 44),
        5,
        "#86b2da" if index % 2 == 0 else "#8fc7a5",
        None,
        0,
      )
      label(draw, (gallery_x + 8, gallery_y + 76), f"{index * 10}m", MUTED, F12)
      gallery_x += card_w + 12


def draw_loss_curve(
  draw: ImageDraw.ImageDraw,
  box: tuple[int, int, int, int],
  title: str = "Loss 曲线",
  table: bool = False,
) -> None:
  x1, y1, x2, y2 = box
  rr(draw, box, 8, PANEL, BORDER, 1)
  label(draw, (x1 + 18, y1 + 16), title, TEXT, F20)
  label(draw, (x2 - 18, y1 + 20), "按 metric step 记录，进度看 epoch 时间线", MUTED, F14, "ra")
  py2_base = y2 - 52 if not table else y1 + 250
  px1, py1, px2, py2 = x1 + 46, y1 + 62, x2 - 30, py2_base
  for index in range(5):
    y = py1 + index * (py2 - py1) // 4
    draw.line((px1, y, px2, y), fill=LINE, width=1)
  for index in range(7):
    x = px1 + index * (px2 - px1) // 6
    draw.line((x, py1, x, py2), fill="#edf2f8", width=1)
  points = []
  for index in range(34):
    t = index / 33
    loss = 1.65 - 0.8 * t + 0.08 * math.sin(index * 0.8) + 0.04 * math.cos(index * 1.7)
    x = px1 + int(t * (px2 - px1))
    y = py2 - int((1.8 - loss) / 1.0 * (py2 - py1))
    points.append((x, y))
  draw.line(points, fill=BLUE, width=4)
  for point in points[::6]:
    draw.ellipse((point[0] - 4, point[1] - 4, point[0] + 4, point[1] + 4), fill="#ffffff", outline=BLUE, width=2)
  label(draw, (px1, py2 + 16), "step 0", MUTED, F12)
  label(draw, (px2, py2 + 16), "latest", MUTED, F12, "ra")
  label(draw, (px1 - 12, py1), "1.8", MUTED, F12, "ra")
  label(draw, (px1 - 12, py2 - 4), "0.8", MUTED, F12, "ra")
  if table:
    table_y = y1 + 282
    row_h = 34
    columns = [("Step", 0.12), ("Epoch", 0.13), ("位置", 0.22), ("Window", 0.18), ("Loss", 0.16), ("Session", 0.19)]
    widths = [int((x2 - x1 - 48) * frac) for _, frac in columns]
    draw.rectangle((x1 + 24, table_y, x2 - 24, table_y + row_h), fill="#f8fafc", outline=BORDER)
    cx = x1 + 24
    for (name, _), width in zip(columns, widths):
      label(draw, (cx + 8, table_y + 9), name, MUTED, F13)
      cx += width
    for row in range(4):
      y = table_y + row_h * (row + 1)
      draw.rectangle((x1 + 24, y, x2 - 24, y + row_h), fill="#ffffff", outline="#e5edf6")
      values = [
        str(1840 + row * 12),
        "3",
        f"{17 + row}.5m / 50m",
        "18-23",
        f"{0.91 - row * 0.03:.2f}",
        f"session_{2 if row < 3 else 3}",
      ]
      cx = x1 + 24
      for value, width in zip(values, widths):
        label(draw, (cx + 8, y + 9), value, TEXT, F13)
        cx += width


def draw_status_panel(
  draw: ImageDraw.ImageDraw,
  box: tuple[int, int, int, int],
  title: str = "运行状态",
  controls: bool = True,
) -> None:
  x1, y1, x2, _ = box
  rr(draw, box, 8, PANEL, BORDER, 1)
  label(draw, (x1 + 20, y1 + 18), title, TEXT, F22)
  y = y1 + 58
  rows = [
    ("当前窗口", "layers 18-23"),
    ("窗口内 step", "42 / 100"),
    ("当前 session", "session_2"),
    ("epoch 位置", "17.5 / 50.0 分钟"),
    ("最近 checkpoint", "epoch_002_full"),
  ]
  for name, value in rows:
    rr(draw, (x1 + 20, y, x2 - 20, y + 42), 6, "#f8fafc", "#e4ebf5")
    label(draw, (x1 + 34, y + 13), name, MUTED, F14)
    label(draw, (x2 - 34, y + 13), value, TEXT, F14, "ra")
    y += 52
  label(draw, (x1 + 20, y + 4), "显存 / 内存", TEXT, F18)
  y += 38
  for name, value, color in [("GPU 当前", "21.8 / 32 GB", BLUE), ("GPU 峰值", "25.7 GB", PURPLE), ("CPU 估计", "129.86 GB", GREEN)]:
    label(draw, (x1 + 22, y), name, MUTED, F13)
    label(draw, (x2 - 22, y), value, TEXT, F13, "ra")
    rr(draw, (x1 + 22, y + 24, x2 - 22, y + 34), 5, "#edf2f7", "#edf2f7")
    frac = 0.68 if "当前" in name else 0.80 if "峰值" in name else 0.76
    rr(draw, (x1 + 22, y + 24, int((x1 + 22) + (x2 - x1 - 44) * frac), y + 34), 5, color, color)
    y += 58
  if controls:
    label(draw, (x1 + 20, y + 6), "控制", TEXT, F18)
    y += 42
    button(draw, (x1 + 20, y, x1 + 150, y + 44), "Start")
    button(draw, (x1 + 164, y, x1 + 294, y + 44), "Resume", fill="#ffffff", outline=BORDER, fg=TEXT)
    button(draw, (x1 + 308, y, x2 - 20, y + 44), "Stop", fill=SOFT_RED, outline="#f2b6bd", fg="#be123c")
    y += 64
  label(draw, (x1 + 20, y + 4), "Checkpoint", TEXT, F18)
  y += 40
  rr(draw, (x1 + 20, y, x2 - 20, y + 78), 8, SOFT_GREEN, "#c7ecd4")
  label(draw, (x1 + 36, y + 14), "artifact_type", MUTED, F13)
  label(draw, (x1 + 36, y + 42), "full_epoch_checkpoint", TEXT, F16)


def draw_left_settings(
  draw: ImageDraw.ImageDraw,
  box: tuple[int, int, int, int],
  title: str = "训练配置",
  compact: bool = False,
) -> None:
  x1, y1, x2, y2 = box
  rr(draw, box, 8, PANEL, BORDER, 1)
  label(draw, (x1 + 24, y1 + 28), title, TEXT, F22)
  y = y1 + 76
  field(draw, (x1 + 24, y, x2 - 24, y + 38), "Sessions", "3 个 session / 50 分钟")
  y += 72
  button(draw, (x1 + 24, y, x1 + 150, y + 38), "添加", fill="#ffffff", outline=BORDER, fg=TEXT, face=F14)
  button(draw, (x1 + 164, y, x2 - 24, y + 38), "移除", fill="#ffffff", outline=BORDER, fg=TEXT, face=F14)
  y += 82
  field(draw, (x1 + 24, y, x2 - 24, y + 38), "Base model", "Qwen3.6-35B-A3B")
  y += 72
  field(draw, (x1 + 24, y, x2 - 24, y + 38), "Output / Resume", "outputs/train/dnf-vla")
  y += 72
  field(draw, (x1 + 24, y, x1 + 126, y + 38), "Epochs", "5")
  field(draw, (x1 + 148, y, x2 - 24, y + 38), "Context tokens", "32768")
  y += 72
  field(draw, (x1 + 24, y, x1 + 126, y + 38), "Window layers", "6")
  field(draw, (x1 + 148, y, x2 - 24, y + 38), "Window steps", "100")
  y += 78
  if not compact:
    rr(draw, (x1 + 24, y, x2 - 24, y + 44), 8, "#f8fafc", BORDER)
    label(draw, (x1 + 40, y + 13), "高级显存参数", MUTED, F14)
    label(draw, (x2 - 42, y + 13), "折叠", MUTED, F14, "ra")
  button(draw, (x1 + 24, y2 - 72, x2 - 24, y2 - 24), "开始训练")


def base_canvas() -> tuple[Image.Image, ImageDraw.ImageDraw]:
  image = Image.new("RGB", (W, H), BG)
  draw = ImageDraw.Draw(image)
  header(draw, "训练")
  return image, draw


def draft_a() -> Image.Image:
  image, draw = base_canvas()
  label(draw, (34, 76), "A 均衡布局", TEXT, F30)
  draw_left_settings(draw, (28, 118, 360, 1038))
  rr(draw, (388, 118, 1312, 260), 8, PANEL, BORDER)
  small_metric(draw, (410, 140, 620, 238), "训练数据", "50 分钟 / 3 sessions", BLUE)
  small_metric(draw, (644, 140, 854, 238), "Epoch", "2 / 5", GREEN)
  small_metric(draw, (878, 140, 1088, 238), "当前位置", "17.5 / 50.0m", PURPLE)
  small_metric(draw, (1112, 140, 1290, 238), "Loss", "0.91", ORANGE)
  draw_session_timeline(draw, (388, 282, 1312, 542), "Epoch 时间线", 0.35, show_gallery=False)
  draw_loss_curve(draw, (388, 562, 1312, 1038), "Loss 曲线")
  draw_status_panel(draw, (1340, 118, 1972, 1038), "运行状态")
  return image


def draft_b() -> Image.Image:
  image, draw = base_canvas()
  label(draw, (34, 76), "B Loss 优先", TEXT, F30)
  draw_left_settings(draw, (28, 118, 330, 1038), compact=True)
  draw_loss_curve(draw, (358, 118, 1328, 774), "Loss 曲线 + 明细表", table=True)
  draw_session_timeline(draw, (358, 796, 1328, 1038), "Epoch / Session 时间线", 0.35, show_gallery=False)
  draw_status_panel(draw, (1356, 118, 1972, 1038), "状态与产物")
  return image


def draft_c() -> Image.Image:
  image, draw = base_canvas()
  label(draw, (34, 76), "C 时间线优先", TEXT, F30)
  draw_left_settings(draw, (28, 118, 330, 1038), compact=True)
  draw_session_timeline(draw, (358, 118, 1972, 400), "完整训练序列 / 多 session 拼接", 0.35, show_gallery=True)
  rr(draw, (358, 424, 1972, 600), 8, PANEL, BORDER)
  label(draw, (380, 444), "长上下文吞食状态", TEXT, F20)
  x = 392
  y = 500
  pieces = [
    ("任务", BLUE),
    ("历史帧", TEAL),
    ("意图", GREEN),
    ("Action", ORANGE),
    ("历史帧", TEAL),
    ("意图", GREEN),
    ("Action", ORANGE),
    ("当前帧", PURPLE),
    ("当前监督", RED),
  ]
  for name, color in pieces:
    rr(draw, (x, y, x + 130, y + 48), 8, color, color)
    label(draw, (x + 65, y + 24), name, "white", F15, "mm")
    x += 146
    if x < 1780:
      draw.line((x - 16, y + 24, x - 4, y + 24), fill=MUTED, width=2)
  label(draw, (380, 566), "历史文本与历史帧交错保留；当前帧走 Qwen native visual；旧帧替换为 openpilot_like 压缩表示", MUTED, F14)
  draw_loss_curve(draw, (358, 624, 1194, 1038), "Loss 曲线")
  draw_status_panel(draw, (1222, 624, 1972, 1038), "窗口 / 内存状态", controls=False)
  return image


def draft_d() -> Image.Image:
  image, draw = base_canvas()
  label(draw, (34, 76), "D 宽检查器", TEXT, F30)
  draw_left_settings(draw, (28, 118, 316, 1038), compact=True)
  draw_session_timeline(draw, (344, 118, 1230, 438), "Epoch 时间线", 0.35, show_gallery=False)
  draw_loss_curve(draw, (344, 462, 1230, 1038), "Loss 曲线 + 表", table=True)
  draw_status_panel(draw, (1258, 118, 1972, 652), "宽运行检查器")
  rr(draw, (1258, 676, 1972, 1038), 8, PANEL, BORDER)
  label(draw, (1280, 696), "Checkpoint 与训练记录", TEXT, F22)
  rows = [
    ("epoch_001_full", "完整权重", "已删除旧版本"),
    ("epoch_002_full", "完整权重", "当前最新"),
    ("final_export", "等待 target_epochs 达成", "-"),
  ]
  y = 744
  for name, kind, note in rows:
    rr(draw, (1280, y, 1950, y + 58), 8, "#f8fafc", "#e4ebf5")
    label(draw, (1300, y + 12), name, TEXT, F16)
    label(draw, (1505, y + 12), kind, MUTED, F14)
    label(draw, (1930, y + 12), note, MUTED, F14, "ra")
    y += 72
  rr(draw, (1280, 974, 1950, 1014), 8, SOFT_YELLOW, "#f5d99d")
  label(draw, (1300, 985), "Stop 立即停止；未完成 epoch 效果允许丢失", TEXT, F14)
  return image


def main() -> None:
  OUT.mkdir(parents=True, exist_ok=True)
  drafts = [
    ("training_A_balanced_status.png", draft_a()),
    ("training_B_loss_first.png", draft_b()),
    ("training_C_timeline_first.png", draft_c()),
    ("training_D_wide_inspector.png", draft_d()),
  ]
  for name, image in drafts:
    image.save(OUT / name)

  sheet = Image.new("RGB", (2000, 1240), BG)
  draw = ImageDraw.Draw(sheet)
  label(draw, (36, 34), "训练页 GUI 草稿总览", TEXT, F36)
  label(draw, (36, 80), "延续 recorder/annotation 草图风格：顶部导航、左侧参数栏、浅色面板、蓝色主操作、底部/中心时间线。", MUTED, F18)
  thumb_w, thumb_h = 940, 508
  positions = [(36, 126), (1024, 126), (36, 698), (1024, 698)]
  names = ["A 均衡布局", "B Loss 优先", "C 时间线优先", "D 宽检查器"]
  for (filename, image), (x, y), name in zip(drafts, positions, names):
    label(draw, (x, y - 36), name, TEXT, F26)
    thumb = image.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
    rr(draw, (x - 2, y - 2, x + thumb_w + 2, y + thumb_h + 2), 10, PANEL, BORDER)
    sheet.paste(thumb, (x, y))
  sheet.save(OUT / "training_contact_sheet.png")

  for path in [OUT / name for name, _ in drafts] + [OUT / "training_contact_sheet.png"]:
    print(path.as_posix())


if __name__ == "__main__":
  main()
