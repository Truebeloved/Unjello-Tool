"""Crisp HiDPI vector-rendered classic Win32-style icons (Device Manager / CPU-Z aesthetic).

Renders icons via 4x supersampled PIL drawing and downsamples with Lanczos to exact
physical pixel size (16px at 100% DPI, 24px at 150% DPI, 32px at 200% DPI), eliminating
all pixelation and blur on 2K/3K/4K Windows displays.
"""

from __future__ import annotations

import tkinter as tk
from typing import Dict

from PIL import Image, ImageDraw, ImageTk


def _render_icon(size: int, draw_fn) -> Image.Image:
    """Render an antialiased icon at 4x supersampling on a 64x64 logical canvas."""
    ss = max(64, size * 4)
    img = Image.new("RGBA", (ss, ss), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    s = ss / 64.0
    draw_fn(draw, s)
    return img.resize((size, size), Image.Resampling.LANCZOS)


def _draw_computer(d: ImageDraw.ImageDraw, s: float) -> None:
    d.rounded_rectangle([6 * s, 8 * s, 58 * s, 42 * s], radius=3 * s, fill="#3574B8", outline="#1D4068", width=max(1, int(3 * s)))
    d.rectangle([11 * s, 13 * s, 53 * s, 37 * s], fill="#8BC4F5")
    d.polygon([(11 * s, 13 * s), (36 * s, 13 * s), (22 * s, 37 * s), (11 * s, 37 * s)], fill="#BBE0FF")
    d.rectangle([26 * s, 42 * s, 38 * s, 50 * s], fill="#8E969E", outline="#3A3F45", width=max(1, int(2 * s)))
    d.rounded_rectangle([14 * s, 50 * s, 50 * s, 57 * s], radius=2 * s, fill="#C9D0D8", outline="#3A3F45", width=max(1, int(2.5 * s)))


def _draw_gpu(d: ImageDraw.ImageDraw, s: float) -> None:
    # Gold PCIe pins at bottom & top contacts
    for x in (14, 22, 30, 38, 46):
        d.rectangle([x * s, 4 * s, (x + 4) * s, 11 * s], fill="#C79828")
        d.rectangle([x * s, 53 * s, (x + 4) * s, 60 * s], fill="#C79828")
    # Classic PCB green chip body
    d.rounded_rectangle([8 * s, 10 * s, 56 * s, 54 * s], radius=4 * s, fill="#2E8B57", outline="#194D30", width=max(1, int(3 * s)))
    d.rounded_rectangle([16 * s, 18 * s, 48 * s, 46 * s], radius=2 * s, fill="#3D444C", outline="#1B1E22", width=max(1, int(2.5 * s)))
    d.rectangle([23 * s, 25 * s, 41 * s, 39 * s], fill="#80D8A6")


def _draw_video(d: ImageDraw.ImageDraw, s: float) -> None:
    d.rounded_rectangle([6 * s, 8 * s, 58 * s, 56 * s], radius=3 * s, fill="#2B5B8C", outline="#1A3654", width=max(1, int(3 * s)))
    # Sprocket holes left & right
    for y in (13, 25, 37, 47):
        d.rectangle([9 * s, y * s, 14 * s, (y + 5) * s], fill="#F5F7FA")
        d.rectangle([50 * s, y * s, 55 * s, (y + 5) * s], fill="#F5F7FA")
    # Two clean film frames
    d.rectangle([18 * s, 13 * s, 46 * s, 30 * s], fill="#7CC0F7", outline="#1A3654", width=max(1, int(2 * s)))
    d.rectangle([18 * s, 34 * s, 46 * s, 51 * s], fill="#5CA8EB", outline="#1A3654", width=max(1, int(2 * s)))


def _draw_photo(d: ImageDraw.ImageDraw, s: float) -> None:
    d.rounded_rectangle([20 * s, 8 * s, 44 * s, 18 * s], radius=3 * s, fill="#6C757D", outline="#2E343A", width=max(1, int(2.5 * s)))
    d.rounded_rectangle([6 * s, 15 * s, 58 * s, 54 * s], radius=4 * s, fill="#D8DEE4", outline="#2E343A", width=max(1, int(3 * s)))
    d.ellipse([18 * s, 21 * s, 46 * s, 49 * s], fill="#2F6FB6", outline="#1A3A5E", width=max(1, int(3 * s)))
    d.ellipse([24 * s, 27 * s, 40 * s, 43 * s], fill="#75B8F2")
    d.ellipse([27 * s, 29 * s, 32 * s, 34 * s], fill="#FFFFFF")
    d.rectangle([47 * s, 20 * s, 53 * s, 25 * s], fill="#E05252")


def _draw_folder(d: ImageDraw.ImageDraw, s: float) -> None:
    d.polygon(
        [(6 * s, 14 * s), (26 * s, 14 * s), (31 * s, 21 * s), (58 * s, 21 * s), (58 * s, 52 * s), (6 * s, 52 * s)],
        fill="#F2C94C",
        outline="#A67C00",
    )
    d.line([(6 * s, 14 * s), (26 * s, 14 * s), (31 * s, 21 * s), (58 * s, 21 * s), (58 * s, 52 * s), (6 * s, 52 * s), (6 * s, 14 * s)], fill="#9E7400", width=max(1, int(3 * s)))
    d.rectangle([10 * s, 25 * s, 54 * s, 31 * s], fill="#FCE588")


def _draw_play(d: ImageDraw.ImageDraw, s: float) -> None:
    pts = [(16 * s, 10 * s), (52 * s, 32 * s), (16 * s, 54 * s)]
    d.polygon(pts, fill="#2E9E5B", outline="#165C32")
    d.line(pts + [pts[0]], fill="#165C32", width=max(1, int(3 * s)))


def _draw_stop(d: ImageDraw.ImageDraw, s: float) -> None:
    d.rounded_rectangle([12 * s, 12 * s, 52 * s, 52 * s], radius=4 * s, fill="#D94343", outline="#821D1D", width=max(1, int(3 * s)))
    d.rectangle([20 * s, 20 * s, 44 * s, 44 * s], fill="#F57A7A")


def _draw_refresh(d: ImageDraw.ImageDraw, s: float) -> None:
    w = max(2, int(6 * s))
    d.arc([10 * s, 10 * s, 54 * s, 54 * s], start=35, end=315, fill="#2F6FB6", width=w)
    d.polygon([(46 * s, 8 * s), (58 * s, 24 * s), (39 * s, 23 * s)], fill="#2F6FB6")


def _draw_ruler(d: ImageDraw.ImageDraw, s: float) -> None:
    # Vertical ideal guide (blue dashed look) vs tilted red line being straightened
    d.line([(20 * s, 8 * s), (20 * s, 56 * s)], fill="#2F6FB6", width=max(2, int(4 * s)))
    d.line([(46 * s, 10 * s), (32 * s, 54 * s)], fill="#D93B3B", width=max(2, int(4 * s)))
    d.ellipse([41 * s, 6 * s, 51 * s, 16 * s], fill="#FFCC00", outline="#7A5200", width=max(1, int(2 * s)))
    d.ellipse([27 * s, 49 * s, 37 * s, 59 * s], fill="#FFCC00", outline="#7A5200", width=max(1, int(2 * s)))


def _draw_clear(d: ImageDraw.ImageDraw, s: float) -> None:
    w = max(2, int(6 * s))
    d.line([(14 * s, 14 * s), (50 * s, 50 * s)], fill="#C93B3B", width=w)
    d.line([(50 * s, 14 * s), (14 * s, 50 * s)], fill="#C93B3B", width=w)


def _draw_bench(d: ImageDraw.ImageDraw, s: float) -> None:
    d.ellipse([8 * s, 10 * s, 56 * s, 58 * s], fill="#E9EEF5", outline="#2F5D8C", width=max(1, int(3 * s)))
    d.arc([15 * s, 17 * s, 49 * s, 51 * s], start=180, end=360, fill="#2E9E5B", width=max(2, int(4 * s)))
    d.line([(32 * s, 36 * s), (45 * s, 22 * s)], fill="#D94343", width=max(2, int(3.5 * s)))
    d.ellipse([28 * s, 32 * s, 36 * s, 40 * s], fill="#2F5D8C")


_DRAWERS = {
    "computer": _draw_computer,
    "gpu": _draw_gpu,
    "video": _draw_video,
    "photo": _draw_photo,
    "folder": _draw_folder,
    "play": _draw_play,
    "stop": _draw_stop,
    "refresh": _draw_refresh,
    "ruler": _draw_ruler,
    "clear": _draw_clear,
    "bench": _draw_bench,
}


def build_classic_icons(master: tk.Misc, scale: float = 1.0) -> Dict[str, ImageTk.PhotoImage]:
    """Create a dictionary of razor-sharp DPI-scaled classic Win32-style icons."""
    icon_px = max(16, int(round(16 * scale)))
    result: Dict[str, ImageTk.PhotoImage] = {}
    for name, fn in _DRAWERS.items():
        pil_img = _render_icon(icon_px, fn)
        result[name] = ImageTk.PhotoImage(pil_img, master=master)
    return result
