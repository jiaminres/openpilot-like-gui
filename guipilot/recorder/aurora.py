"""The workbench's spectrum artwork. Only generates decoration, never alters source frames."""
from __future__ import annotations

from functools import lru_cache
from random import Random
import tkinter as tk

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFilter, ImageTk

from .theme import FONT, INK, SURFACE, glyph

MIDNIGHT = "#111735"
PAGE_COLORS = {
    # navigation lights and command gradients
    "record": ("#FF9BBD", "#C82C67", "#A3359D"),
    "review": ("#54E0D1", "#047675", "#117C91"),
    "training": ("#BCABFF", "#5C48CB", "#8141C2"),
    "execution": ("#74CBFF", "#1963BC", "#147A97"),
}


def pill(width, height, start, end, *, radius=9, edge=None, thickness=1):
    """Antialiased gradient surface. Alpha is preserved until placed on its parent."""
    scale = 3
    w, h = width*scale, height*scale
    grad = Image.new("RGB", (2, 1))
    grad.putdata([ImageColor.getrgb(start), ImageColor.getrgb(end)])
    surface = grad.resize((w, h), Image.Resampling.BILINEAR)
    mask = Image.new("L", (w, h))
    ImageDraw.Draw(mask).rounded_rectangle((1, 1, w-2, h-2), radius*scale, fill=255)
    if edge:
        ImageDraw.Draw(surface).rounded_rectangle((1, 1, w-2, h-2), radius*scale, outline=edge,
                                                  width=thickness*scale)
    surface.putalpha(mask)
    return surface.resize((width, height), Image.Resampling.LANCZOS)


@lru_cache(maxsize=16)
def _panel_tile(radius, fill, bg):
    # Only the corners and the 1-pixel edge samples need supersampling.
    r = radius + 5
    size = (2*r+1)*3
    base = Image.new("RGB", (size, size), bg)
    shade = Image.new("L", base.size)
    ImageDraw.Draw(shade).rounded_rectangle((7, 11, size-7, size-3), radius*3, fill=85)
    base.paste("#6974AC", (0, 0, size, size), shade.filter(ImageFilter.GaussianBlur(4)))
    ImageDraw.Draw(base).rounded_rectangle((5, 3, size-6, size-11), radius*3,
                                          fill=fill, outline="#FFFFFF", width=2)
    return base.resize((2*r+1, 2*r+1), Image.Resampling.LANCZOS)


def panel_edges(canvas, width, height, fill, bg, radius):
    """A soft rim and shallow shadow without resampling a full window while resizing."""
    tile = _panel_tile(radius, fill, bg)
    d = tile.width // 2
    if width <= 2*d or height <= 2*d:
        return
    canvas.create_rectangle(d, d, width-d, height-d, fill=fill, outline="", tags="rounded_bg")
    sizes = ((0, d, 0, d), (d, d+1, d, width-d), (d+1, 2*d+1, width-d, width))
    rows = ((0, d, 0, d), (d, d+1, d, height-d), (d+1, 2*d+1, height-d, height))
    photos = []
    for x, xx, x0, x1 in sizes:
        for y, yy, y0, y1 in rows:
            if x == y == d:
                continue
            part = tile.crop((x, y, xx, yy)).resize((x1-x0, y1-y0), Image.Resampling.NEAREST)
            photo = ImageTk.PhotoImage(part, master=canvas)
            canvas.create_image(x0, y0, image=photo, anchor="nw", tags="rounded_bg")
            photos.append(photo)
    canvas._edge_photos = photos


_INKS = {
    "record": ("#DD4167", "#FFE7EF"), "review": ("#067B7A", "#D7F6ED"),
    "training": ("#6342CF", "#EEE5FF"), "execution": ("#0B6CBA", "#DEEEFF"),
    "chart": ("#7849C9", "#EFE5FF"), "resources": ("#078276", "#D7F7EF"),
    "log": ("#4362C0", "#E5ECFF"), "settings": ("#5344CF", "#EBE9FF"),
    "sliders": ("#137D8B", "#D9F5FA"), "layers": ("#B45B14", "#FFEDD7"),
    "gallery": ("#7F45C6", "#F1E7FF"), "keyboard": ("#0A737B", "#D9F6EF"),
    "monitor": ("#3763C6", "#E2EBFF"), "crop": ("#4854C6", "#E6EDFF"),
}
_PALETTES = {
    # Dusk, horizon, light, shadow, reflection, rim.
    "record": ("#10153E", "#3049C0", "#34DAF3", "#5432AD", "#EF75C8", "#9564FF"),
    "review": ("#092039", "#13436D", "#26E7C9", "#104478", "#5F92FA", "#3B65DB"),
    "training": ("#332570", "#6E40C7", "#6F96FF", "#4E28A4", "#D890FF", "#6551F1"),
    "execution": ("#0D284A", "#165794", "#14CFC5", "#1D447F", "#53A9FA", "#2276B9"),
    "header": ("#111735", "#222C66", "#3BACDC", "#302A81", "#D790FB", "#7064F5"),
}


def set_panel_heading(parent, title, kind, *, size=12):
    """Unpacked heading with a colour-coded icon; layout belongs to the caller."""
    bg = str(parent.cget("background")) or SURFACE
    ink, tint = _INKS[kind]
    frame = tk.Frame(parent, background=bg)
    side = max(28, min(38, parent.winfo_pixels(f"{size+9}p")))
    badge = Image.new("RGBA", (side*3, side*3))
    ImageDraw.Draw(badge).rounded_rectangle((0, 0, side*3-1, side*3-1), radius=side, fill=tint)
    badge = badge.resize((side, side), Image.Resampling.LANCZOS)
    icon = glyph(kind, ink, round(.64*side))
    badge.alpha_composite(icon, ((side-icon.width)//2, (side-icon.height)//2))
    frame.icon = ImageTk.PhotoImage(badge, master=frame)
    tk.Label(frame, image=frame.icon, borderwidth=0, background=bg).pack(side="left", padx=(0, 8))
    tk.Label(frame, text=title, background=bg, foreground=INK, font=(FONT, size, "bold"),
             borderwidth=0).pack(side="left")
    return frame


def _rgb(value):
    return np.array(ImageColor.getrgb(value), dtype=np.float32)


@lru_cache(maxsize=8)
def _paint(width: int, height: int, variant: str):
    """Signed distances to curved folds form translucent sheets of coloured light."""
    night, horizon, light, shadow, bloom, rim = map(_rgb, _PALETTES[variant])
    x = np.linspace(0, 1, width, dtype=np.float32)[None, :]
    y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    if variant == "header":
        x = (x - .54) / .46
    shade = np.clip(.55*x + .28*y, 0, 1)
    rgb = night + (horizon-night) * shade[..., None]

    def layer(color, coverage):
        nonlocal rgb
        rgb += (color-rgb)*np.clip(coverage, 0, 1)[..., None]

    def haze(cx, cy, rx, ry):
        return np.exp(-(((x-cx)/rx)**2 + ((y-cy)/ry)**2))

    layer(rim, .66*haze(.74, .17, .34, .58))
    layer(light, .50*haze(.07, .48, .30, .46))
    layer(bloom, .53*haze(1, .72, .33, .37))
    # Fine striations follow the sheet rather than the axes of the canvas.
    def fold(curve, depth, width, hue, opacity, sign):
        u = sign*(y-curve)/width
        veil = np.clip(.5 + u*height*.16, 0, 1)
        inside = np.maximum(0, u)
        layer(depth, opacity*veil*np.exp(-.66*inside))
        layer(hue, opacity*np.exp(-np.abs(u)*3.7)*(.36+.44*veil))
        layer(hue, opacity*.32*np.exp(-((inside-.35)/.34)**2)*veil)
        layer(np.array((227, 248, 255)), opacity*.41*np.exp(-np.abs(u)*39))
        if height >= 140:
            shine = np.maximum(0, np.cos(inside*86 / (1 + .35*inside)))**5
            layer(hue, opacity*.18*shine*veil*np.exp(-1.7*inside))

    fold(.23+.22*np.cos(x*5.2+1.1)+.20*x, shadow, .34, rim, .66, -1)
    fold(.50+.24*np.sin(5.2*x-.98)+.05*x, horizon, .30, light, .86, 1)
    fold(.68-.26*np.cos(x*5.8+.7)-.16*x, shadow, .23, bloom, .90, 1)
    fold(.61+.20*np.sin(6.7*x-1.1)-.23*x, rim, .29, light, .78, 1)
    fold(.84+.16*np.sin(7.7*x-.4)-.43*x, night, .45, rim, .96, 1)
    fold(.99-.44*x+.18*np.sin(4.8*x+.45), shadow, .27, bloom, .87, 1)
    layer(light, .50*haze(.15, .71, .22, .24))
    if variant == "record":
        layer(night, .25*haze(.44, .29, .30, .34))
        # A small, warm horizon in the cold spectrum gives the empty
        # monitor a clear silhouette, even before a real region is selected.
        layer(_rgb("#E888BF"), .9*haze(.74, .68, .35, .145))
        layer(_rgb("#FFC08D"), .93*haze(.74, .71, .22, .092))
        layer(_rgb("#84FBE6"), .80*haze(.18, .61, .23, .065))
        layer(_rgb("#FCEED2"), .74*haze(.76, .655, .09, .075))
        layer(_rgb("#C7A8FF"), .58*haze(.86, .30, .25, .1))
        layer(_rgb("#1FCEFF"), .44*haze(.24, .04, .18, .22))
    elif variant == "review":
        layer(night, .73*haze(.50, .48, .42, .66))
    elif variant == "header":
        layer(night, np.clip(1.04 - x*1.75, .03, 1))
    else:
        layer(night, .27 + .66*np.clip(1.10-x*1.6, 0, 1))
    art = Image.fromarray(np.uint8(np.clip(rgb, 0, 255)))
    if variant == "record":
        _twilight(art)
    return art


def _twilight(art):
    """Decorative alpine silhouettes in the empty capture diagram only."""
    w, h = art.size
    rng = Random(231)
    pen = ImageDraw.Draw(art, "RGBA")
    for _ in range(430):
        x, y = rng.randrange(w), rng.randrange(int(h*.63))
        alpha = rng.randrange(35, 155)
        if rng.random() < .075:
            pen.ellipse((x-1, y-1, x+1, y+1), fill=(231, 251, 255, alpha))
        else:
            pen.point((x, y), (255, 255, 255, alpha))
    for x, y, radius in ((.12,.31,4),(.57,.28,3),(.63,.17,4),(.84,.39,3),(.27,.18,3)):
        cx, cy = round(x*w), round(y*h)
        pen.line((cx-radius,cy,cx+radius,cy),fill=(219,243,255,133))
        pen.line((cx,cy-radius,cx,cy+radius),fill=(219,243,255,158))
        pen.ellipse((cx-1,cy-1,cx+1,cy+1),fill=(255,255,255,240))
    cx, cy, rad = round(w*.76), round(h*.653), round(h*.048)
    for r in range(76,rad,-2):
        pen.ellipse((cx-r,cy-r,cx+r,cy+r), fill=(255,201,154,5))
    pen.ellipse((cx-rad,cy-rad,cx+rad,cy+rad), fill=(255,243,218,245))
    # Every ridge is sampled on a normalized profile with smaller ridges
    # between the main slopes. The seed stays fixed as the window resizes.
    for profile, hue in (
        ((.72,.61,.67,.73,.65,.7,.73,.68,.72,.66,.56,.59,.48), (89,71,163,128)),
        ((.57,.66,.63,.71,.75,.72,.76,.735,.75,.71,.64,.67,.60), (56,60,143,164)),
        ((.62,.69,.75,.70,.75,.79,.825,.81,.79,.77,.73,.64,.62), (37,50,117,194)),
        ((.72,.75,.79,.835,.80,.84,.865,.86,.84,.83,.8,.73,.70), (22,39,91,216)),
        ((.75,.805,.84,.88,.92,.91,.9,.92,.905,.87,.84,.83,.8), (14,26,62,230)),
    ):
        axis = np.arange(w)
        line = np.interp(axis, np.linspace(0, w-1, len(profile)), profile) * h
        for spacing, amplitude in ((34, 7), (14, 4), (6, 1.8), (2, 1.2)):
            positions = np.arange(0, w+spacing, spacing)
            line += np.interp(axis, positions, [rng.uniform(-amplitude, amplitude) for _ in positions])
        pen.polygon([(0, h), *enumerate(line.astype(int).tolist()), (w-1, h)], fill=hue)


def silk(width: int, height: int, variant: str = "record") -> Image.Image:
    """Render the static art at a bounded resolution, independently of capture DPI."""
    w, h = max(1, int(width)), max(1, int(height))
    # Fixed masters avoid allocating an unbounded number of new fields on resize.
    master = {"header": (1440, 94), "record": (960, 560), "review": (736, 430),
              "execution": (640, 190), "training": (1000, 156)}[variant]
    return _paint(*master, variant).resize((w, h), Image.Resampling.BICUBIC)


def viewport_art(width, height, monitors, selection):
    """Schematic before a desktop snapshot exists. No desktop image is read here."""
    art = silk(width, height)
    # The scene is deliberately quieter outside of the active capture rectangle.
    mask = Image.new("L", art.size, 222)
    ink = ImageDraw.Draw(mask)
    for bounds in monitors:
        ink.rectangle(bounds, fill=56)
    ink.rectangle(selection, fill=4)
    art.paste("#0D1436", (0, 0, width, height), mask)
    pen = ImageDraw.Draw(art, "RGBA")
    for bounds in monitors:
        pen.rectangle(bounds, outline=(184, 215, 255, 85), width=1)
    x1, y1, x2, y2 = selection
    if x2-x1 >= 175 and y2-y1 >= 98:
        for t in (1/3, 2/3):
            x, y = round(x1+(x2-x1)*t), round(y1+(y2-y1)*t)
            pen.line((x, y1, x, y2), fill=(225,245,255,51))
            pen.line((x1, y, x2, y), fill=(225,245,255,51))
        cx, cy = (x1+x2)//2, (y1+y2)//2
        box = (cx-79, cy-33, cx+79, cy+33)
        pen.rounded_rectangle(box, 13, fill=(13, 22, 59, 146), outline=(241, 250, 255, 90))
    outside = Image.new("L", art.size, 0)
    ImageDraw.Draw(outside).rounded_rectangle((0, 0, width-1, height-1), radius=14, fill=255)
    art.putalpha(outside)
    return art
