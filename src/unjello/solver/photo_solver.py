"""Engine C: Photo Rolling Shutter Solvers.

Supports three complementary modes:
  1. Burst Multi-Frame Mode: uses adjacent burst photos + sensor readout_ms (highest physical accuracy)
  2. Single-Photo Automatic Geometric Unskew: LSD line-segment verticality analysis + RANSAC shear estimation
  3. Interactive Reference Guide-Line Mode: user marks 1+ straight/vertical reference lines -> exact analytical unwarp
  (+ optional ONNX AI displacement model hook)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .onnx_engine import ONNXDisplacementModel
from .warp_field import WarpField


GuideLine = Tuple[float, float, float, float]  # (x1, y1, x2, y2) in image pixel coordinates


class PhotoRollingShutterSolver:
    """Rolling shutter solver for burst sequences and standalone photos."""

    def __init__(
        self,
        readout_ms: float = 30.0,
        onnx_model_path: Optional[Path] = None,
        onnx_provider: Optional[str] = None,
    ) -> None:
        self.readout_ms = max(0.0, float(readout_ms))
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.onnx_model: Optional[ONNXDisplacementModel] = None
        if onnx_model_path and onnx_model_path.exists() and ONNXDisplacementModel.is_runtime_installed():
            self.onnx_model = ONNXDisplacementModel(onnx_model_path, preferred_provider=onnx_provider)

    @staticmethod
    def _to_gray_proxy(img: np.ndarray, target_w: int = 960) -> tuple[np.ndarray, float]:
        h, w = img.shape[:2]
        scale = min(1.0, target_w / float(w))
        nw = max(64, int(round(w * scale)))
        nh = max(64, int(round(h * scale)))

        if img.dtype != np.uint8:
            fmin = float(np.percentile(img, 1))
            fmax = float(np.percentile(img, 99))
            denom = max(1e-6, fmax - fmin)
            u8 = np.clip((img.astype(np.float32) - fmin) / denom * 255.0, 0, 255).astype(np.uint8)
        else:
            u8 = img

        small = cv2.resize(u8, (nw, nh), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) if small.ndim == 3 else small
        return gray, scale

    def solve_burst(
        self,
        target_img: np.ndarray,
        neighbor_img: np.ndarray,
        delta_t_sec: float,
        neighbor_is_after: bool = True,
        mode: str = "global_plus_local",
    ) -> WarpField:
        """Solve rolling shutter WarpField using an adjacent burst photograph.

        Args:
            target_img: Photo to correct (RGB float32 or uint8).
            neighbor_img: Adjacent photo from the same burst sequence.
            delta_t_sec: Time interval between the two photos in seconds (e.g. 0.1s for 10fps burst).
            neighbor_is_after: True if neighbor_img was captured after target_img.
            mode: 'scanline_only' or 'global_plus_local'.
        """
        h, w = target_img.shape[:2]
        dt = max(1e-3, abs(float(delta_t_sec)))
        readout_sec = self.readout_ms / 1000.0
        ratio = float(np.clip(readout_sec / dt, 0.0, 1.5))

        g_t, _ = self._to_gray_proxy(target_img, target_w=768)
        g_n, _ = self._to_gray_proxy(neighbor_img, target_w=768)
        nh, nw = g_t.shape[:2]

        flow = self.dis.calc(g_t, g_n, None)
        if not neighbor_is_after:
            flow = -flow

        rows_norm = np.linspace(-0.5, 0.5, nh, dtype=np.float32)[:, None]
        tau = ratio * rows_norm

        if mode == "scanline_only":
            vx_med = float(np.median(flow[:, :, 0]))
            vy_med = float(np.median(flow[:, :, 1]))
            dx_p = (tau * vx_med).repeat(nw, axis=1)
            dy_p = (tau * vy_med).repeat(nw, axis=1)
        else:
            vx_s = cv2.GaussianBlur(flow[:, :, 0], (0, 0), sigmaX=4.0, sigmaY=4.0)
            vy_s = cv2.GaussianBlur(flow[:, :, 1], (0, 0), sigmaX=4.0, sigmaY=4.0)
            dx_p = tau * vx_s
            dy_p = tau * vy_s

        dx_full = cv2.resize(dx_p, (w, h), interpolation=cv2.INTER_CUBIC) * (w / float(nw))
        dy_full = cv2.resize(dy_p, (w, h), interpolation=cv2.INTER_CUBIC) * (h / float(nh))

        return WarpField.from_displacement(
            dx_full,
            dy_full,
            method_name="连拍多帧光流求解器 (Burst)",
            confidence=0.92,
            notes=f"readout={self.readout_ms:.1f}ms, burst_dt={dt * 1000:.0f}ms, ratio={ratio:.3f}",
        )

    def solve_single_geometric(
        self,
        img: np.ndarray,
        max_tilt_deg: float = 24.0,
        min_line_length_ratio: float = 0.05,
    ) -> WarpField:
        """Single-photo automatic rolling shutter skew estimator using LSD vertical line consensus.

        Detects strong near-vertical structures (buildings, poles, door frames), estimates their
        consistent horizontal shear slope s = dx/dy via weighted median + inlier refinement,
        and produces a smooth scanline unskew WarpField.
        """
        h, w = img.shape[:2]

        # If an ONNX single-image RS model is configured, use it directly
        if self.onnx_model is not None:
            u8 = img if img.dtype == np.uint8 else np.clip(img * 255.0, 0, 255).astype(np.uint8)
            return self.onnx_model.predict_warp([u8])

        gray, scale = self._to_gray_proxy(img, target_w=1024)
        nh, nw = gray.shape[:2]

        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        lines, _, _, _ = lsd.detect(gray)

        if lines is None or len(lines) == 0:
            return WarpField.identity(h, w, method_name="单图几何求解器 (未检出显著直线)")

        min_len = min(nw, nh) * min_line_length_ratio
        max_slope = math.tan(math.radians(max_tilt_deg))

        slopes: List[float] = []
        weights: List[float] = []
        for seg in lines.reshape(-1, 4):
            x1, y1, x2, y2 = float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3])
            dx = x2 - x1
            dy = y2 - y1
            length = math.hypot(dx, dy)
            if length < min_len or abs(dy) < 1e-3:
                continue
            # Ensure dy > 0 (top-to-bottom orientation)
            if dy < 0:
                dx, dy = -dx, -dy
            slope = dx / dy  # horizontal pixels shifted per vertical row
            if abs(slope) <= max_slope:
                slopes.append(slope)
                weights.append(length ** 1.5)

        if len(slopes) < 2:
            return WarpField.identity(h, w, method_name="单图几何求解器 (竖直结构不足)")

        slopes_arr = np.asarray(slopes, dtype=np.float64)
        weights_arr = np.asarray(weights, dtype=np.float64)

        # Weighted RANSAC / consensus clustering to ignore genuine diagonal architectural roofs
        best_slope = 0.0
        best_score = -1.0
        tol = 0.035  # ~2 degrees slope tolerance
        for cand in slopes_arr:
            inliers = np.abs(slopes_arr - cand) <= tol
            score = float(np.sum(weights_arr[inliers]))
            if score > best_score:
                best_score = score
                best_slope = float(np.sum(slopes_arr[inliers] * weights_arr[inliers]) / max(1e-6, score))

        inlier_ratio = best_score / max(1e-6, float(np.sum(weights_arr)))
        tilt_deg = math.degrees(math.atan(best_slope))

        # Ignore microscopic tilts (< 0.4 deg) to prevent unnecessary resampling
        if abs(tilt_deg) < 0.4:
            return WarpField.identity(
                h,
                w,
                method_name="单图几何求解器 (画面已垂直)",
            )

        # In source image, a true vertical line has x_src(y) = x0 + best_slope * (y - cy).
        # Therefore destination (x, y) must sample src_x = x + best_slope * (y - cy).
        return WarpField.from_scanline_shear(
            height=h,
            width=w,
            shear_x_per_row=float(best_slope),
            method_name="单图几何自动校正 (LSD + RANSAC)",
            confidence=float(np.clip(inlier_ratio, 0.2, 0.95)),
            notes=f"估计斜切角={tilt_deg:+.2f}°, 支撑直线={len(slopes)}, 内点权重={inlier_ratio:.0%}",
        )

    def solve_from_guide_lines(
        self,
        height: int,
        width: int,
        guide_lines: Sequence[GuideLine],
    ) -> WarpField:
        """Exact analytical unskew from user-drawn reference lines that should be vertical."""
        slopes = []
        weights = []
        for x1, y1, x2, y2 in guide_lines:
            dx = float(x2 - x1)
            dy = float(y2 - y1)
            if abs(dy) < 2.0:
                continue
            if dy < 0:
                dx, dy = -dx, -dy
            slopes.append(dx / dy)
            weights.append(abs(dy))

        if not slopes:
            return WarpField.identity(height, width, method_name="参考线校正 (无效参考线)")

        slope = float(np.average(slopes, weights=weights))
        tilt_deg = math.degrees(math.atan(slope))
        return WarpField.from_scanline_shear(
            height=height,
            width=width,
            shear_x_per_row=slope,
            method_name=f"交互式参考线精确校正 ({len(slopes)} 条参考线)",
            confidence=1.0,
            notes=f"用户参考斜切角={tilt_deg:+.2f}°",
        )
