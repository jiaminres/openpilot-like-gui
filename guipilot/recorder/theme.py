"""Desktop workbench colours, shared type and small vector-like nav glyphs."""
from __future__ import annotations

from functools import lru_cache
from PIL import Image, ImageDraw

CANVAS = "#E9EDFA"
SURFACE = "#FFFFFF"
BORDER = "#D6DDF1"
INK = "#1C2344"
TEXT = "#374566"
MUTED = "#606F92"
SUBTLE = "#F4F6FE"
ACCENT = "#4E50D9"
ACCENT_HOVER = "#393BB4"
TINT = "#ECEBFF"
TEAL = "#067C79"
FIELD_EDGE = "#C9D2EA"
FONT = "Microsoft YaHei UI"


@lru_cache(maxsize=32)
def glyph(name: str, color: str, size: int = 18) -> Image.Image:
    """Return a transparent, antialiased glyph. Tk images remain local to their root."""
    scale = 4
    image = Image.new("RGBA", (size * scale, size * scale))
    pen = ImageDraw.Draw(image)
    unit = size * scale / 24
    weight = max(1, round(unit * 2))

    def coords(*points):
        return tuple(round(n * unit) for n in points)

    def path(*points):
        pen.line(coords(*points), fill=color, width=weight, joint="curve")

    if name == "brand":
        # Prismatic folded wing, legible both in the title bar and at 42px.
        pen.polygon(coords(1,8,23,2,8,12),fill="#85F2FF")
        pen.polygon(coords(8,12,23,2,12,23),fill="#7873FF")
        pen.polygon(coords(8,12,23,2,10,15),fill="#E6F4FF")
        pen.polygon(coords(8,12,10,15,5,20),fill="#51C9FF")
        pen.polygon(coords(10,15,12,23,5,20),fill="#CB99FF")
    elif name == "record":
        pen.ellipse(coords(2, 2, 22, 22), outline=color, width=weight)
        pen.ellipse(coords(8, 8, 16, 16), fill=color)
    elif name == "review":
        path(4, 14, 15, 3, 21, 9, 10, 20, 3, 21, 4, 14, 10, 20)
        path(12, 6, 18, 12)
    elif name in ("training", "chart"):
        path(3, 3, 3, 20, 22, 20)
        path(6, 15, 11, 10, 14, 13, 21, 5)
    elif name == "execution":
        path(5, 3, 21, 12, 5, 21, 5, 3, 7, 4)
    elif name == "monitor":
        pen.rounded_rectangle(coords(2, 3, 22, 17), radius=round(unit*2), outline=color, width=weight)
        path(12, 17, 12, 21)
        path(7, 21, 17, 21)
    elif name == "log":
        pen.rounded_rectangle(coords(2, 4, 22, 20), radius=round(unit*3), outline=color, width=weight)
        path(6, 9, 9, 12, 6, 15)
        path(12, 15, 18, 15)
    elif name in ("settings", "sliders"):
        for y, cx in ((5, 8), (12, 16), (19, 10)):
            path(2, y, cx-2, y)
            path(cx+2, y, 22, y)
            pen.ellipse(coords(cx-2.6, y-2.6, cx+2.6, y+2.6), outline=color, width=weight)
    elif name == "layers":
        path(2,8,12,3,22,8,12,13,2,8)
        path(2,12,12,17,22,12)
        path(2,16,12,21,22,16)
    elif name == "resources":
        pen.rounded_rectangle(coords(5,5,19,19),radius=round(unit*2),outline=color,width=weight)
        pen.rectangle(coords(9,9,15,15),fill=color)
        for p in (8,12,16):
            path(p,2,p,5)
            path(p,19,p,22)
            path(2,p,5,p)
            path(19,p,22,p)
    elif name == "keyboard":
        pen.rounded_rectangle(coords(1,5,23,19),radius=round(unit*2),outline=color,width=weight)
        for y in (9,12):
            for x in (5,9,13,17):
                path(x,y,x+2,y)
        path(7,15,17,15)
    elif name == "gallery":
        pen.rounded_rectangle(coords(2,4,22,20),radius=round(unit*2),outline=color,width=weight)
        pen.ellipse(coords(6,7,10,11),fill=color)
        path(3,18,9,13,12,16,17,10,22,16)
    elif name == "crop":
        path(4,1,4,20,23,20)
        path(1,4,20,4,20,23)
        path(9,15,15,9)
    elif name == "folder":
        path(2,19,2,5,9,5,11,8,22,8,22,19,2,19)
        path(2,11,22,11)
    else:
        raise ValueError(f"unknown workbench glyph: {name}")
    return image.resize((size, size), Image.Resampling.LANCZOS)
