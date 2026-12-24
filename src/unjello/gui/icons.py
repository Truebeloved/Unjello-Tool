"""Programmatic 16x16 classic Win32-style pixel icons (Device Manager / CPU-Z aesthetic).

Zero external image asset dependencies — builds crisp Tk PhotoImages from pixel maps.
"""

from __future__ import annotations

import tkinter as tk
from typing import Dict, List


_PALETTES = {
    ".": None,  # transparent
    "k": "#2B2B2B",  # dark border
    "g": "#808080",  # mid gray
    "l": "#D8D8D8",  # light gray
    "w": "#FFFFFF",  # white
    "b": "#2F6FB6",  # classic windows blue
    "c": "#6BA7E5",  # light blue
    "y": "#E6B800",  # folder yellow
    "d": "#B88900",  # folder dark border
    "G": "#2E8B57",  # chip/play green
    "L": "#7AD19B",  # light green
    "r": "#C93B3B",  # stop red
    "o": "#D97B29",  # orange accent
}

_ICON_MAPS: Dict[str, List[str]] = {
    "computer": [
        "................",
        "..kkkkkkkkkkkk..",
        ".kbbbbbbbbbbbbk.",
        ".kbccccccccccbk.",
        ".kbcwwwwwwwwcbk.",
        ".kbcwccccccwcbk.",
        ".kbcwwwwwwwwcbk.",
        ".kbccccccccccbk.",
        ".kbbbbbbbbbbbbk.",
        "..kkkkkkkkkkkk..",
        "......kggk......",
        ".....kggggk.....",
        "...kkkkkkkkkk...",
        "..kllllllllllk..",
        "..kkkkkkkkkkkk..",
        "................",
    ],
    "gpu": [
        "................",
        "....k.k.k.k.....",
        "..kkkkkkkkkkkk..",
        ".kGGGGGGGGGGGGk.",
        ".kGLLLLLLLLLLGk.",
        ".kGLkkkkkkkkLGk.",
        ".kGLkggggggkLGk.",
        ".kGLkgwwwwgkLGk.",
        ".kGLkgwwwwgkLGk.",
        ".kGLkggggggkLGk.",
        ".kGLkkkkkkkkLGk.",
        ".kGLLLLLLLLLLGk.",
        ".kGGGGGGGGGGGGk.",
        "..kkkkkkkkkkkk..",
        "....y.y.y.y.....",
        "................",
    ],
    "video": [
        "................",
        ".kkkkkkkkkkkkkk.",
        ".kwwkbbbbbbkwwk.",
        ".kkkkbccccbkkkk.",
        ".kwwkbccccbkwwk.",
        ".kkkkbccccbkkkk.",
        ".kwwkbbbbbbkwwk.",
        ".kkkkkkkkkkkkkk.",
        ".kwwkbbbbbbkwwk.",
        ".kkkkbccccbkkkk.",
        ".kwwkbccccbkwwk.",
        ".kkkkbccccbkkkk.",
        ".kwwkbbbbbbkwwk.",
        ".kkkkkkkkkkkkkk.",
        "................",
        "................",
    ],
    "photo": [
        "................",
        ".....kkkkkk.....",
        "....kggggggk....",
        ".kkkkkkkkkkkkkk.",
        ".kllllllllllllk.",
        ".klwwkbbbbklllk.",
        ".kllkbccccbkllk.",
        ".kllkbcwwcbkllk.",
        ".kllkbcwwcbkllk.",
        ".kllkbccccbkllk.",
        ".klllkbbbbklllk.",
        ".kllllllllllllk.",
        ".kkkkkkkkkkkkkk.",
        "................",
        "................",
        "................",
    ],
    "folder": [
        "................",
        "................",
        "..ddddd.........",
        ".dyyyyyd........",
        ".dyyyyyyddddddd.",
        ".dyyyyyyyyyyyyd.",
        ".dyywwwwwwwwwyd.",
        ".dyyyyyyyyyyyyd.",
        ".dyyyyyyyyyyyyd.",
        ".dyyyyyyyyyyyyd.",
        ".dyyyyyyyyyyyyd.",
        ".dyyyyyyyyyyyyd.",
        "..ddddddddddddd.",
        "................",
        "................",
        "................",
    ],
    "play": [
        "................",
        "....kk..........",
        "....kGk.........",
        "....kLGk........",
        "....kLLGk.......",
        "....kLLLGk......",
        "....kLLLLGk.....",
        "....kLLLLLGk....",
        "....kLLLLGk.....",
        "....kLLLGk......",
        "....kLLGk.......",
        "....kLGk........",
        "....kGk.........",
        "....kk..........",
        "................",
        "................",
    ],
    "stop": [
        "................",
        "................",
        "...kkkkkkkkkk...",
        "..krrrrrrrrrrk..",
        "..krwwwwwwwwrk..",
        "..krwrrrrrrwrk..",
        "..krwrrrrrrwrk..",
        "..krwrrrrrrwrk..",
        "..krwrrrrrrwrk..",
        "..krwrrrrrrwrk..",
        "..krwrrrrrrwrk..",
        "..krwwwwwwwwrk..",
        "..krrrrrrrrrrk..",
        "...kkkkkkkkkk...",
        "................",
        "................",
    ],
    "refresh": [
        "................",
        ".....kkkkkk.....",
        "...kkbbbbbbkk...",
        "..kbbccccccbbk..",
        "..kbk......kbk..",
        ".kbbk......kbbk.",
        ".kbbk.....kkbkk.",
        ".kbbk......kkk..",
        ".kbbk...........",
        ".kbbk......kbbk.",
        "..kbk......kbk..",
        "..kbbccccccbbk..",
        "...kkbbbbbbkk...",
        ".....kkkkkk.....",
        "................",
        "................",
    ],
    "ruler": [
        "................",
        "......k.........",
        "......kr........",
        "......krr.......",
        "......kr........",
        ".....k.r........",
        ".....k..r.......",
        ".....k..r.......",
        "....k...r.......",
        "....k....r......",
        "....k....r......",
        "...k.....r......",
        "...k......r.....",
        "...k......r.....",
        "..k.......r.....",
        "................",
    ],
    "clear": [
        "................",
        "................",
        "..kk........kk..",
        ".krrk......krrk.",
        "..krrk....krrk..",
        "...krrk..krrk...",
        "....krrkkrrk....",
        ".....krrrrk.....",
        ".....krrrrk.....",
        "....krrkkrrk....",
        "...krrk..krrk...",
        "..krrk....krrk..",
        ".krrk......krrk.",
        "..kk........kk..",
        "................",
        "................",
    ],
}


def build_classic_icons(master: tk.Misc) -> Dict[str, tk.PhotoImage]:
    """Create a dictionary of 16x16 classic Win32-style PhotoImages."""
    result: Dict[str, tk.PhotoImage] = {}
    for name, rows in _ICON_MAPS.items():
        img = tk.PhotoImage(master=master, width=16, height=16)
        for y, row in enumerate(rows):
            for x, ch in enumerate(row):
                color = _PALETTES.get(ch)
                if color:
                    img.put(color, (x, y))
        result[name] = img
    return result
