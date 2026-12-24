"""Core WarpField data structure and safe max-inscribed-rectangle auto-crop solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class CropBox:
    x0: int
    y0: int
    x1: int  # exclusive
    y1: int  # exclusive

    @property
    def width(self) -> int:
        return max(0, self.x1 - self.x0)

    @property
    def height(self) -> int:
        return max(0, self.y1 - self.y0)

    def as_tuple(self) -> Tuple[int, int, int, int]:
        return (self.x0, self.y0, self.x1, self.y1)


@dataclass
class WarpField:
    """Dense 32-bit float geometric remapping field.

    For each destination pixel (x, y), the resampler fetches the source pixel at:
        src_x = map_x[y, x] = x + dx[y, x]
        src_y = map_y[y, x] = y + dy[y, x]
    """

    map_x: np.ndarray  # float32, shape (H, W)
    map_y: np.ndarray  # float32, shape (H, W)
    method_name: str = "Unknown"
    confidence: float = 1.0
    notes: str = ""

    @property
    def shape(self) -> Tuple[int, int]:
        return int(self.map_x.shape[0]), int(self.map_x.shape[1])

    @classmethod
    def identity(cls, height: int, width: int, method_name: str = "Identity") -> "WarpField":
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        return cls(map_x=xx, map_y=yy, method_name=method_name)

    @classmethod
    def from_displacement(
        cls,
        dx: np.ndarray,
        dy: np.ndarray,
        method_name: str = "Displacement",
        confidence: float = 1.0,
        notes: str = "",
    ) -> "WarpField":
        h, w = dx.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        return cls(
            map_x=(xx + dx.astype(np.float32)),
            map_y=(yy + dy.astype(np.float32)),
            method_name=method_name,
            confidence=confidence,
            notes=notes,
        )

    @classmethod
    def from_scanline_shear(
        cls,
        height: int,
        width: int,
        shear_x_per_row: float,
        quad_x_per_row2: float = 0.0,
        method_name: str = "Scanline Shear",
        confidence: float = 1.0,
        notes: str = "",
    ) -> "WarpField":
        """Create a smooth per-scanline horizontal unskew warp centered at H/2."""
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        cy = (height - 1) * 0.5
        dy_c = yy - cy
        dx = shear_x_per_row * dy_c + quad_x_per_row2 * (dy_c ** 2)
        return cls(
            map_x=xx + dx.astype(np.float32),
            map_y=yy,
            method_name=method_name,
            confidence=confidence,
            notes=notes,
        )

    def max_displacement_px(self) -> float:
        h, w = self.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        mag = np.hypot(self.map_x - xx, self.map_y - yy)
        return float(np.max(mag))

    def compute_safe_crop(self, keep_aspect: bool = False) -> CropBox:
        """Compute an axis-aligned interior crop box with 0 out-of-bounds pixels."""
        h, w = self.shape
        valid = (
            (self.map_x >= 0.0)
            & (self.map_x <= float(w - 1))
            & (self.map_y >= 0.0)
            & (self.map_y <= float(h - 1))
        )

        # Iteratively shrink borders until the rectangle contains only valid pixels
        x0, y0, x1, y1 = 0, 0, w, h
        while x1 - x0 > 16 and y1 - y0 > 16:
            sub = valid[y0:y1, x0:x1]
            if bool(np.all(sub)):
                break
            # Compare invalid pixel density on each of the 4 edges and trim the worst edge
            top_bad = int(np.size(sub[0, :]) - np.count_nonzero(sub[0, :]))
            bot_bad = int(np.size(sub[-1, :]) - np.count_nonzero(sub[-1, :]))
            left_bad = int(np.size(sub[:, 0]) - np.count_nonzero(sub[:, 0]))
            right_bad = int(np.size(sub[:, -1]) - np.count_nonzero(sub[:, -1]))
            worst = max(top_bad, bot_bad, left_bad, right_bad)
            if worst == 0:
                # Interior hole (rare extreme local warp); stop trimming edges
                break
            if left_bad == worst:
                x0 += 1
            elif right_bad == worst:
                x1 -= 1
            elif top_bad == worst:
                y0 += 1
            else:
                y1 -= 1

        if keep_aspect and x1 > x0 and y1 > y0:
            target_aspect = w / float(h)
            cur_w = x1 - x0
            cur_h = y1 - y0
            cur_aspect = cur_w / float(cur_h)
            if cur_aspect > target_aspect:
                new_w = max(16, int(round(cur_h * target_aspect)))
                pad = (cur_w - new_w) // 2
                x0 += pad
                x1 = x0 + new_w
            else:
                new_h = max(16, int(round(cur_w / target_aspect)))
                pad = (cur_h - new_h) // 2
                y0 += pad
                y1 = y0 + new_h

        # Keep even dimensions for video codec compatibility
        cw = (x1 - x0) & ~1
        ch = (y1 - y0) & ~1
        x1 = x0 + max(16, cw)
        y1 = y0 + max(16, ch)
        return CropBox(x0=x0, y0=y0, x1=min(w, x1), y1=min(h, y1))
