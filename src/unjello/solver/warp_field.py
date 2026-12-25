"""Core WarpField data structure and safe max-inscribed-rectangle auto-crop solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

import cv2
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


def intersect_crop_boxes(
    boxes: Iterable[CropBox],
    full_width: int,
    full_height: int,
    keep_aspect: bool = False,
    min_dim: int = 32,
    robust_percentile: float = 100.0,
) -> CropBox:
    """Compute the tight safe intersection of multiple per-frame CropBoxes.

    When `robust_percentile < 100.0` (e.g. 98.0 for long videos), prevents a single outlier
    flash/glitch frame from over-cropping an entire clip.
    """
    box_list = list(boxes)
    if not box_list:
        x0, y0, x1, y1 = 0, 0, full_width, full_height
    elif robust_percentile < 99.9 and len(box_list) >= 8:
        x0 = int(np.ceil(np.percentile([b.x0 for b in box_list], robust_percentile)))
        y0 = int(np.ceil(np.percentile([b.y0 for b in box_list], robust_percentile)))
        x1 = int(np.floor(np.percentile([b.x1 for b in box_list], 100.0 - robust_percentile)))
        y1 = int(np.floor(np.percentile([b.y1 for b in box_list], 100.0 - robust_percentile)))
    else:
        x0 = max(b.x0 for b in box_list)
        y0 = max(b.y0 for b in box_list)
        x1 = min(b.x1 for b in box_list)
        y1 = min(b.y1 for b in box_list)

    if x1 - x0 < min_dim or y1 - y0 < min_dim:
        # Extreme warp safeguard: keep at least central 50%
        x0, x1 = full_width // 4, full_width - full_width // 4
        y0, y1 = full_height // 4, full_height - full_height // 4

    if keep_aspect and x1 > x0 and y1 > y0:
        target_aspect = full_width / float(full_height)
        cur_w = x1 - x0
        cur_h = y1 - y0
        if cur_w / float(cur_h) > target_aspect:
            new_w = max(min_dim, int(round(cur_h * target_aspect)))
            pad = (cur_w - new_w) // 2
            x0 += pad
            x1 = x0 + new_w
        else:
            new_h = max(min_dim, int(round(cur_w / target_aspect)))
            pad = (cur_h - new_h) // 2
            y0 += pad
            y1 = y0 + new_h

    cw = max(16, (x1 - x0) & ~1)
    ch = max(16, (y1 - y0) & ~1)
    return CropBox(x0=x0, y0=y0, x1=min(full_width, x0 + cw), y1=min(full_height, y0 + ch))


@dataclass
class WarpField:
    """Dense 32-bit float geometric remapping field.

    For each destination pixel (x, y), the resampler fetches the source pixel at:
        src_x = map_x[y, x]
        src_y = map_y[y, x]

    Optionally carries a compact low-resolution displacement grid `(compact_dx, compact_dy)`
    so GPU shaders can sample it directly with minimal PCIe bandwidth!
    """

    map_x: np.ndarray  # float32, shape (H, W)
    map_y: np.ndarray  # float32, shape (H, W)
    method_name: str = "Unknown"
    confidence: float = 1.0
    notes: str = ""
    compact_dx: Optional[np.ndarray] = None  # float32, shape (gh, gw) in full-res pixel units
    compact_dy: Optional[np.ndarray] = None  # float32, shape (gh, gw) in full-res pixel units
    is_cut_before: bool = False
    is_cut_after: bool = False

    def sanitize(self, max_ratio: float = 0.35) -> "WarpField":
        """Clamp NaN/Inf/extreme displacements so corrupt frames can never crash downstream ops."""
        h, w = self.shape
        lim_x = max(16.0, float(w) * max_ratio)
        lim_y = max(16.0, float(h) * max_ratio)
        if self.compact_dx is not None and self.compact_dy is not None:
            self.compact_dx = np.clip(np.nan_to_num(self.compact_dx, nan=0.0, posinf=0.0, neginf=0.0), -lim_x, lim_x).astype(np.float32)
            self.compact_dy = np.clip(np.nan_to_num(self.compact_dy, nan=0.0, posinf=0.0, neginf=0.0), -lim_y, lim_y).astype(np.float32)
        if self.map_x.size > 0 and self.map_y.size > 0:
            if not np.all(np.isfinite(self.map_x)):
                self.map_x = np.nan_to_num(self.map_x, nan=0.0, posinf=float(w - 1), neginf=0.0).astype(np.float32)
            if not np.all(np.isfinite(self.map_y)):
                self.map_y = np.nan_to_num(self.map_y, nan=0.0, posinf=float(h - 1), neginf=0.0).astype(np.float32)
        return self

    @property
    def shape(self) -> Tuple[int, int]:
        return int(self.map_x.shape[0]), int(self.map_x.shape[1])

    @classmethod
    def identity(cls, height: int, width: int, method_name: str = "Identity") -> "WarpField":
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        z = np.zeros((4, 4), dtype=np.float32)
        return cls(map_x=xx, map_y=yy, method_name=method_name, compact_dx=z, compact_dy=z)

    @classmethod
    def from_displacement(
        cls,
        dx: np.ndarray,
        dy: np.ndarray,
        method_name: str = "Displacement",
        confidence: float = 1.0,
        notes: str = "",
        compact_dx: Optional[np.ndarray] = None,
        compact_dy: Optional[np.ndarray] = None,
    ) -> "WarpField":
        h, w = dx.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        return cls(
            map_x=(xx + dx.astype(np.float32)),
            map_y=(yy + dy.astype(np.float32)),
            method_name=method_name,
            confidence=confidence,
            notes=notes,
            compact_dx=compact_dx,
            compact_dy=compact_dy,
        )

    @classmethod
    def from_compact_displacement(
        cls,
        height: int,
        width: int,
        compact_dx: np.ndarray,
        compact_dy: np.ndarray,
        method_name: str = "Compact Displacement",
        confidence: float = 1.0,
        notes: str = "",
        materialize_full: bool = True,
    ) -> "WarpField":
        """Build a WarpField from a compact (gh, gw) displacement grid (values in full-res pixels)."""
        cdx = np.ascontiguousarray(compact_dx, dtype=np.float32)
        cdy = np.ascontiguousarray(compact_dy, dtype=np.float32)
        if materialize_full:
            dx_full = cv2.resize(cdx, (width, height), interpolation=cv2.INTER_CUBIC)
            dy_full = cv2.resize(cdy, (width, height), interpolation=cv2.INTER_CUBIC)
            return cls.from_displacement(
                dx_full,
                dy_full,
                method_name=method_name,
                confidence=confidence,
                notes=notes,
                compact_dx=cdx,
                compact_dy=cdy,
            )
        # Lightweight mode for fast GPU upload without building full-res host arrays
        return cls(
            map_x=np.empty((height, width), dtype=np.float32),
            map_y=np.empty((height, width), dtype=np.float32),
            method_name=method_name,
            confidence=confidence,
            notes=notes,
            compact_dx=cdx,
            compact_dy=cdy,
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
        dx = shear_x_per_row * dy_c + quad_x_per_row2 * (dy_c ** 2 - (height ** 2) / 12.0)

        # Compact 1D-equivalent grid (gh=64, gw=8) for ultra-fast GPU shader upload
        gh = min(height, 64)
        gy = np.linspace(0.0, float(height - 1), gh, dtype=np.float32) - cy
        cdx_col = (shear_x_per_row * gy + quad_x_per_row2 * (gy ** 2 - (height ** 2) / 12.0)).astype(np.float32)
        cdx = np.repeat(cdx_col[:, None], 8, axis=1)
        cdy = np.zeros_like(cdx)

        return cls(
            map_x=(xx + dx.astype(np.float32)),
            map_y=yy,
            method_name=method_name,
            confidence=confidence,
            notes=notes,
            compact_dx=cdx,
            compact_dy=cdy,
        )

    def max_displacement_px(self) -> float:
        if self.compact_dx is not None and self.compact_dy is not None:
            return float(np.max(np.hypot(self.compact_dx, self.compact_dy)))
        h, w = self.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        return float(np.max(np.hypot(self.map_x - xx, self.map_y - yy)))

    def compute_safe_crop(self, keep_aspect: bool = False) -> CropBox:
        """Compute an exact axis-aligned interior crop box with 0 out-of-bounds pixels."""
        h, w = self.shape
        if self.compact_dx is not None and self.compact_dy is not None:
            cdx = self.compact_dx
            cdy = self.compact_dy
            gh, gw = cdx.shape[:2]
            x0, y0, x1, y1 = 0, 0, w, h

            def _interp_grid(grid: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
                gx = np.clip(xs * ((gw - 1) / max(1.0, float(w - 1))), 0.0, float(gw - 1)).astype(np.float32)
                gy = np.clip(ys * ((gh - 1) / max(1.0, float(h - 1))), 0.0, float(gh - 1)).astype(np.float32)
                return cv2.remap(grid, gx[None, :], gy[None, :], interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]

            # Exact 1-pixel boundary tightening along all 4 edges (zero coarse-grid quantization!)
            for _ in range(8):
                if x1 - x0 <= 16 or y1 - y0 <= 16:
                    break
                ys_edge = np.linspace(float(y0), float(y1 - 1), min(256, max(2, y1 - y0)), dtype=np.float32)
                xs_edge = np.linspace(float(x0), float(x1 - 1), min(256, max(2, x1 - x0)), dtype=np.float32)

                dx_l = _interp_grid(cdx, np.full_like(ys_edge, float(x0)), ys_edge)
                dx_r = _interp_grid(cdx, np.full_like(ys_edge, float(x1 - 1)), ys_edge)
                dy_t = _interp_grid(cdy, xs_edge, np.full_like(xs_edge, float(y0)))
                dy_b = _interp_grid(cdy, xs_edge, np.full_like(xs_edge, float(y1 - 1)))

                need_l = int(np.ceil(max(0.0, float(-np.min(x0 + dx_l)))))
                need_r = int(np.ceil(max(0.0, float(np.max((x1 - 1) + dx_r) - (w - 1)))))
                need_t = int(np.ceil(max(0.0, float(-np.min(y0 + dy_t)))))
                need_b = int(np.ceil(max(0.0, float(np.max((y1 - 1) + dy_b) - (h - 1)))))

                if need_l == 0 and need_r == 0 and need_t == 0 and need_b == 0:
                    break
                x0 = min(w - 16, x0 + need_l)
                x1 = max(x0 + 16, x1 - need_r)
                y0 = min(h - 16, y0 + need_t)
                y1 = max(y0 + 16, y1 - need_b)

            return intersect_crop_boxes([CropBox(x0, y0, x1, y1)], w, h, keep_aspect=keep_aspect)

        valid = (
            (self.map_x >= 0.0)
            & (self.map_x <= float(w - 1))
            & (self.map_y >= 0.0)
            & (self.map_y <= float(h - 1))
        )
        raw_box = _shrink_valid_box(valid)
        return intersect_crop_boxes([raw_box], w, h, keep_aspect=keep_aspect)


def _shrink_valid_box(valid: np.ndarray) -> CropBox:
    h, w = valid.shape
    x0, y0, x1, y1 = 0, 0, w, h
    while x1 - x0 > 4 and y1 - y0 > 4:
        sub = valid[y0:y1, x0:x1]
        if bool(np.all(sub)):
            break
        top_bad = int(sub[0, :].size - np.count_nonzero(sub[0, :]))
        bot_bad = int(sub[-1, :].size - np.count_nonzero(sub[-1, :]))
        left_bad = int(sub[:, 0].size - np.count_nonzero(sub[:, 0]))
        right_bad = int(sub[:, -1].size - np.count_nonzero(sub[:, -1]))
        worst = max(top_bad, bot_bad, left_bad, right_bad)
        if worst == 0:
            break
        if left_bad == worst:
            x0 += 1
        elif right_bad == worst:
            x1 -= 1
        elif top_bad == worst:
            y0 += 1
        else:
            y1 -= 1
    return CropBox(x0=x0, y0=y0, x1=x1, y1=y1)
