"""Engine C: Upgraded Photo Rolling Shutter Solvers.

Supports three complementary modes:
  1. Burst Multi-Frame Mode (supports 2-frame OR 3-frame central 2nd-order velocity + acceleration
     + fixed-point RS inverse lookup using exact EXIF sub-second timestamps!)
  2. Single-Photo Keystone-Immune Geometric Unskew:
     Separates uniform rolling shutter skew `s_rs` from symmetric wide-angle perspective
     keystone convergence `k_keystone * (x - W/2)` via weighted Huber IRLS + RANSAC!
     Prevents false skewing of normal upward-tilted wide-angle architecture photos.
  3. Interactive Reference Guide-Line Mode:
     User marks 1+ vertical reference lines (or curved polylines) -> exact analytical unskew.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..resampler.noise import estimate_noise_sigma_norm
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
        self.dis.setUseSpatialPropagation(True)
        self.onnx_model: Optional[ONNXDisplacementModel] = None
        if onnx_model_path and onnx_model_path.exists() and ONNXDisplacementModel.is_runtime_installed():
            self.onnx_model = ONNXDisplacementModel(onnx_model_path, preferred_provider=onnx_provider)

    @staticmethod
    def _to_gray_proxy(img: np.ndarray, target_w: int = 1024) -> tuple[np.ndarray, float]:
        """Fast, low-memory grayscale proxy (subsampled percentile for 16-bit RAW)."""
        h, w = img.shape[:2]
        scale = min(1.0, target_w / float(w))
        nw = max(64, int(round(w * scale)))
        nh = max(64, int(round(h * scale)))

        # Resize FIRST on 16-bit / float32 before contrast normalization (massive speedup on 45MP RAW!)
        small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA) if (nw != w or nh != h) else img

        if small.dtype != np.uint8:
            sub = small[::4, ::4]
            fmin = float(np.percentile(sub, 1))
            fmax = float(np.percentile(sub, 99))
            denom = max(1e-6, fmax - fmin)
            u8 = np.clip((small.astype(np.float32) - fmin) / denom * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            u8 = small

        gray = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY) if u8.ndim == 3 else u8
        # Edge-preserving pre-denoise strictly on proxy so high-ISO grain never breaks LSD lines or burst flow
        sigma = estimate_noise_sigma_norm(gray)
        if sigma > 0.03:
            gray = cv2.bilateralFilter(gray, d=5, sigmaColor=float(min(45.0, sigma * 500.0)), sigmaSpace=4.0)
        elif sigma > 0.015:
            gray = cv2.GaussianBlur(gray, (3, 3), sigmaX=0.8)
        return gray, scale

    def solve_burst(
        self,
        target_img: np.ndarray,
        neighbor_img: np.ndarray,
        delta_t_sec: float,
        neighbor_is_after: bool = True,
        mode: str = "global_plus_local",
        second_neighbor_img: Optional[np.ndarray] = None,
        second_delta_t_sec: Optional[float] = None,
    ) -> WarpField:
        """Solve rolling shutter WarpField using 1 or 2 adjacent burst photographs.

        When both `prev` and `next` burst neighbors are provided, uses 2nd-order central
        velocity + acceleration kinematics for maximum accuracy!
        """
        h, w = target_img.shape[:2]
        dt1 = max(1e-3, abs(float(delta_t_sec)))
        readout_sec = self.readout_ms / 1000.0

        g_t, _ = self._to_gray_proxy(target_img, target_w=768)
        g_n1, _ = self._to_gray_proxy(neighbor_img, target_w=768)
        nh, nw = g_t.shape[:2]

        f1 = self.dis.calc(g_t, g_n1, None)  # pixels moved over +/- dt1
        v_per_sec = (f1 / dt1) if neighbor_is_after else (-f1 / dt1)
        a_per_sec2 = np.zeros_like(v_per_sec)
        burst_desc = f"2帧连拍, dt={dt1 * 1000:.0f}ms"

        # If a second neighbor on the opposite temporal side is available -> 2nd-order central fit!
        if second_neighbor_img is not None and second_delta_t_sec is not None:
            dt2 = max(1e-3, abs(float(second_delta_t_sec)))
            g_n2, _ = self._to_gray_proxy(second_neighbor_img, target_w=768)
            f2 = self.dis.calc(g_t, g_n2, None)
            # t1 = +dt1 (if after) else -dt1; t2 has opposite sign
            t1 = dt1 if neighbor_is_after else -dt1
            t2 = -dt2 if neighbor_is_after else dt2
            # Solve f(t) = v*t + 0.5*a*t^2 exactly for unequal burst intervals t1, t2:
            denom = t1 * t2 * (t2 - t1)
            if abs(denom) > 1e-8:
                v_per_sec = (f1 * (t2 ** 2) - f2 * (t1 ** 2)) / denom
                a_per_sec2 = 2.0 * (f2 * t1 - f1 * t2) / denom
                burst_desc = f"3帧二阶连拍, dt={dt1 * 1000:.0f}/{dt2 * 1000:.0f}ms"

        yy_p, xx_p = np.mgrid[0:nh, 0:nw].astype(np.float32)

        if mode == "scanline_only":
            vx_s = np.full((nh, nw), float(np.median(v_per_sec[:, :, 0])), dtype=np.float32)
            vy_s = np.full((nh, nw), float(np.median(v_per_sec[:, :, 1])), dtype=np.float32)
            ax_s = np.full((nh, nw), float(np.median(a_per_sec2[:, :, 0])), dtype=np.float32)
            ay_s = np.full((nh, nw), float(np.median(a_per_sec2[:, :, 1])), dtype=np.float32)
        else:
            vx_s = cv2.GaussianBlur(v_per_sec[:, :, 0], (0, 0), sigmaX=4.0, sigmaY=4.0)
            vy_s = cv2.GaussianBlur(v_per_sec[:, :, 1], (0, 0), sigmaX=4.0, sigmaY=4.0)
            ax_s = cv2.GaussianBlur(a_per_sec2[:, :, 0], (0, 0), sigmaX=6.0, sigmaY=6.0)
            ay_s = cv2.GaussianBlur(a_per_sec2[:, :, 1], (0, 0), sigmaX=6.0, sigmaY=6.0)

        # Fixed-point RS-to-GS inverse mapping in physical seconds
        tau = readout_sec * (yy_p / max(1.0, nh - 1) - 0.5)
        dx_p = vx_s * tau + 0.5 * ax_s * (tau ** 2)
        dy_p = vy_s * tau + 0.5 * ay_s * (tau ** 2)
        for _ in range(3):
            sx = np.clip(xx_p + dx_p, 0.0, float(nw - 1))
            sy = np.clip(yy_p + dy_p, 0.0, float(nh - 1))
            vx_q = cv2.remap(vx_s, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            vy_q = cv2.remap(vy_s, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            tau_q = readout_sec * (sy / max(1.0, nh - 1) - 0.5)
            dx_p = vx_q * tau_q + 0.5 * ax_s * (tau_q ** 2)
            dy_p = vy_q * tau_q + 0.5 * ay_s * (tau_q ** 2)

        inv_sx = w / float(nw)
        inv_sy = h / float(nh)
        cdx = cv2.resize(dx_p * inv_sx, (min(nw, 128), min(nh, 96)), interpolation=cv2.INTER_AREA).astype(np.float32)
        cdy = cv2.resize(dy_p * inv_sy, (min(nw, 128), min(nh, 96)), interpolation=cv2.INTER_AREA).astype(np.float32)

        return WarpField.from_compact_displacement(
            height=h,
            width=w,
            compact_dx=cdx,
            compact_dy=cdy,
            method_name=f"连拍多帧光流求解器 ({burst_desc})",
            confidence=0.93,
            notes=f"readout={self.readout_ms:.1f}ms, {burst_desc}",
            materialize_full=False,
        )

    def solve_single_geometric(
        self,
        img: np.ndarray,
        max_tilt_deg: float = 24.0,
        min_line_length_ratio: float = 0.05,
    ) -> WarpField:
        """Keystone-immune single-photo rolling shutter skew estimator (LSD + Huber IRLS).

        Models observed vertical-line slope as:
            slope(x) = s_rs + k_keystone * x_norm
        where x_norm in [-1, 1]. This cleanly separates uniform horizontal rolling shutter
        skew `s_rs` from symmetric wide-angle upward/downward perspective convergence `k_keystone`.
        """
        h, w = img.shape[:2]

        if self.onnx_model is not None:
            u8 = img if img.dtype == np.uint8 else np.clip(img * 255.0, 0, 255).astype(np.uint8)
            return self.onnx_model.predict_warp([u8])

        gray, _ = self._to_gray_proxy(img, target_w=1024)
        nh, nw = gray.shape[:2]

        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        lines, _, _, _ = lsd.detect(gray)

        if lines is None or len(lines) == 0:
            return WarpField.identity(h, w, method_name="单图几何求解器 (未检出显著直线)")

        min_len = min(nw, nh) * min_line_length_ratio
        max_slope = math.tan(math.radians(max_tilt_deg))

        slopes: List[float] = []
        x_norms: List[float] = []
        y_norms: List[float] = []
        weights: List[float] = []

        for seg in lines.reshape(-1, 4):
            x1, y1, x2, y2 = float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3])
            dx = x2 - x1
            dy = y2 - y1
            length = math.hypot(dx, dy)
            if length < min_len or abs(dy) < 1e-3:
                continue
            if dy < 0:
                dx, dy = -dx, -dy
            slope = dx / dy
            if abs(slope) <= max_slope:
                xm = 0.5 * (x1 + x2)
                ym = 0.5 * (y1 + y2)
                slopes.append(slope)
                x_norms.append((xm / max(1.0, nw - 1)) * 2.0 - 1.0)
                y_norms.append((ym / max(1.0, nh - 1)) - 0.5)
                weights.append(length ** 1.5)

        if len(slopes) < 2:
            return WarpField.identity(h, w, method_name="单图几何求解器 (竖直结构不足)")

        s_arr = np.asarray(slopes, dtype=np.float64)
        xn_arr = np.asarray(x_norms, dtype=np.float64)
        yn_arr = np.asarray(y_norms, dtype=np.float64)
        w_arr = np.asarray(weights, dtype=np.float64)

        # Check horizontal spread: only fit keystone term if lines span both left & right halves
        has_lr_spread = (float(np.min(xn_arr)) < -0.15) and (float(np.max(xn_arr)) > 0.15) and len(s_arr) >= 4

        # Weighted Huber IRLS separating rolling shutter `s_rs` from perspective keystone `k_ks`
        if has_lr_spread:
            A = np.stack([np.ones_like(xn_arr), xn_arr], axis=1)  # [s_rs, k_keystone]
            rw = w_arr.copy()
            params = np.array([float(np.median(s_arr)), 0.0], dtype=np.float64)
            delta = 0.03  # ~1.7 deg Huber threshold
            for _ in range(12):
                Aw = A * rw[:, None]
                lhs = A.T @ Aw + np.diag([1e-8, 1e-4])
                rhs = A.T @ (rw * s_arr)
                params = np.linalg.solve(lhs, rhs)
                resid = np.abs(s_arr - (A @ params))
                huber = np.where(resid <= delta, 1.0, delta / np.maximum(1e-6, resid))
                rw = w_arr * huber
            best_slope = float(params[0])
            keystone_slope = float(params[1])
            pred = A @ params
        else:
            # Fallback to 1D consensus clustering when lines exist only in a narrow vertical band
            best_slope = 0.0
            best_score = -1.0
            tol = 0.035
            for cand in s_arr:
                inliers = np.abs(s_arr - cand) <= tol
                score = float(np.sum(w_arr[inliers]))
                if score > best_score:
                    best_score = score
                    best_slope = float(np.sum(s_arr[inliers] * w_arr[inliers]) / max(1e-6, score))
            keystone_slope = 0.0
            pred = np.full_like(s_arr, best_slope)

        inliers = np.abs(s_arr - pred) <= 0.04
        inlier_ratio = float(np.sum(w_arr[inliers]) / max(1e-6, float(np.sum(w_arr))))
        tilt_deg = math.degrees(math.atan(best_slope))
        ks_deg = math.degrees(math.atan(keystone_slope))

        if abs(tilt_deg) < 0.4:
            note = f"画面已垂直 (透视汇聚={ks_deg:+.1f}°, 无果冻斜切)" if abs(ks_deg) > 1.0 else "画面已垂直"
            return WarpField.identity(h, w, method_name=f"单图几何求解器 ({note})")

        # Optional 2nd-order curvature (acceleration bend) check on strong inliers spanning top & bottom
        quad_per_row2 = 0.0
        if np.count_nonzero(inliers) >= 6:
            yn_in = yn_arr[inliers]
            if float(np.max(yn_in) - np.min(yn_in)) > 0.35:
                resid_in = s_arr[inliers] - pred[inliers]
                w_in = w_arr[inliers]
                # d/dy (q * (y - cy)^2) = 2 * q * (y - cy) = 2 * q * H * yn
                denom = float(np.sum(w_in * (yn_in ** 2)))
                if denom > 1e-4:
                    slope_vs_yn = float(np.sum(w_in * yn_in * resid_in) / denom)
                    # Only apply curvature when statistically significant and modest
                    if abs(slope_vs_yn) > 0.04 and abs(slope_vs_yn) < 0.35:
                        quad_per_row2 = slope_vs_yn / (2.0 * float(h))

        return WarpField.from_scanline_shear(
            height=h,
            width=w,
            shear_x_per_row=float(best_slope),
            quad_x_per_row2=float(quad_per_row2),
            method_name="单图几何自动校正 (LSD + 抗透视 IRLS)",
            confidence=float(np.clip(inlier_ratio, 0.25, 0.96)),
            notes=f"果冻斜切={tilt_deg:+.2f}° (透视分离={ks_deg:+.1f}°), 直线={len(slopes)}, 内点={inlier_ratio:.0%}",
        )

    def solve_from_guide_lines(
        self,
        height: int,
        width: int,
        guide_lines: Sequence[GuideLine],
    ) -> WarpField:
        """Exact analytical unskew (linear or quadratic bend) from user-drawn reference lines."""
        slopes: List[float] = []
        y_mids: List[float] = []
        weights: List[float] = []
        cy = (height - 1) * 0.5

        for x1, y1, x2, y2 in guide_lines:
            dx = float(x2 - x1)
            dy = float(y2 - y1)
            if abs(dy) < 2.0:
                continue
            if dy < 0:
                dx, dy = -dx, -dy
            slopes.append(dx / dy)
            y_mids.append(0.5 * (y1 + y2) - cy)
            weights.append(abs(dy))

        if not slopes:
            return WarpField.identity(height, width, method_name="参考线校正 (无效参考线)")

        s_arr = np.asarray(slopes, dtype=np.float64)
        ym_arr = np.asarray(y_mids, dtype=np.float64)
        w_arr = np.asarray(weights, dtype=np.float64)

        slope = float(np.average(s_arr, weights=w_arr))
        quad = 0.0
        # If user drew 2+ segments at clearly separated vertical bands (e.g. top & bottom of a bent pole),
        # solve exact quadratic bend automatically!
        if len(slopes) >= 2 and (float(np.max(ym_arr) - np.min(ym_arr)) > height * 0.15):
            A = np.stack([np.ones_like(ym_arr), 2.0 * ym_arr], axis=1)
            Aw = A * w_arr[:, None]
            params = np.linalg.solve(A.T @ Aw + np.diag([1e-9, 1e-9]), A.T @ (w_arr * s_arr))
            slope, quad = float(params[0]), float(params[1])

        tilt_deg = math.degrees(math.atan(slope))
        curve_note = f", 曲率矫正已启用" if abs(quad * height) > 0.01 else ""
        return WarpField.from_scanline_shear(
            height=height,
            width=width,
            shear_x_per_row=slope,
            quad_x_per_row2=quad,
            method_name=f"交互式参考线精确校正 ({len(slopes)} 条参考线)",
            confidence=1.0,
            notes=f"用户参考斜切角={tilt_deg:+.2f}°{curve_note}",
        )
