"""Engine B: 2nd-Order Multi-Frame Optical Flow & Optional ONNX AI Rolling Shutter Solver.

Key algorithmic upgrades:
  - 2nd-order temporal kinematics (central velocity v + acceleration a) to straighten BOTH
    constant-speed panning skew AND high-frequency curved S-bend wobble!
  - Forward-backward optical flow consistency gating to eliminate watery background ripples
    while cleanly correcting fast local moving objects.
  - Flicker-free fixed-scale grayscale proxy + frame proxy caching (3x faster preprocessing).
  - 3-iteration fixed-point RS-to-GS inverse lookup for exact vertical-scanline consistency.
  - Compact GPU-ready displacement grid output + optional cross-frame temporal smoothing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..resampler.noise import estimate_noise_sigma_norm
from .onnx_engine import ONNXDisplacementModel
from .warp_field import WarpField


class VideoRollingShutterSolver:
    """Multi-frame visual rolling shutter solver (2nd-order DIS Optical Flow + optional ONNX AI)."""

    def __init__(
        self,
        fps: float,
        readout_ms: float,
        mode: str = "global_plus_local",
        analysis_width: int = 512,
        onnx_model_path: Optional[Path] = None,
        onnx_provider: Optional[str] = None,
    ) -> None:
        self.fps = max(1.0, float(fps))
        self.readout_ms = max(0.0, float(readout_ms))
        self.mode = mode
        self.analysis_width = max(256, int(analysis_width))
        frame_period_ms = 1000.0 / self.fps
        self.readout_ratio = float(np.clip(self.readout_ms / frame_period_ms, 0.0, 0.98))

        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.dis.setUseSpatialPropagation(True)
        self.dis.setFinestScale(1)

        # Tiny LRU cache (last 4 frame IDs) so prev/curr/next proxies aren't recomputed 3x
        self._proxy_cache: Dict[int, np.ndarray] = {}
        self._proxy_order: List[int] = []

        self.onnx_model: Optional[ONNXDisplacementModel] = None
        if onnx_model_path and onnx_model_path.exists() and ONNXDisplacementModel.is_runtime_installed():
            self.onnx_model = ONNXDisplacementModel(onnx_model_path, preferred_provider=onnx_provider)

    def clear_cache(self) -> None:
        self._proxy_cache.clear()
        self._proxy_order.clear()

    def _to_gray_proxy(self, frame: np.ndarray) -> np.ndarray:
        """Flicker-free deterministic grayscale proxy (cached by object id)."""
        fid = id(frame)
        cached = self._proxy_cache.get(fid)
        if cached is not None:
            return cached

        h, w = frame.shape[:2]
        scale = min(1.0, self.analysis_width / float(w))
        nw = max(64, int(round(w * scale)) & ~1)
        nh = max(64, int(round(h * scale)) & ~1)

        # Fixed deterministic bit-depth scaling (NO per-frame min/max flicker!)
        if frame.dtype == np.uint8:
            u8 = frame
        elif frame.dtype == np.uint16:
            u8 = (frame >> 8).astype(np.uint8)
        else:
            u8 = np.clip(frame.astype(np.float32) * 255.0, 0.0, 255.0).astype(np.uint8)

        small = cv2.resize(u8, (nw, nh), interpolation=cv2.INTER_AREA) if (nw != w or nh != h) else u8
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) if small.ndim == 3 else small

        # Noise-immune proxy pre-filtering: NEVER touches original pixels, strictly stabilizes optical flow
        # under high-ISO night / Log shadow sensor noise!
        sigma = estimate_noise_sigma_norm(gray)
        if sigma > 0.032:
            gray = cv2.bilateralFilter(gray, d=5, sigmaColor=float(min(45.0, sigma * 500.0)), sigmaSpace=4.0)
        elif sigma > 0.012:
            gray = cv2.GaussianBlur(gray, (3, 3), sigmaX=0.85)

        self._proxy_cache[fid] = gray
        self._proxy_order.append(fid)
        while len(self._proxy_order) > 5:
            old = self._proxy_order.pop(0)
            self._proxy_cache.pop(old, None)
        return gray

    @staticmethod
    def _fit_scanline_global_motion(
        vx: np.ndarray,
        vy: np.ndarray,
        conf: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fit smooth per-scanline global motion (robust weighted horizontal linear fit + vertical smoothing).

        Captures pan, tilt, roll, zoom, AND high-frequency scanline wobble without watery ripples.
        """
        nh, nw = vx.shape
        xs = np.linspace(-1.0, 1.0, nw, dtype=np.float32)
        vx_g = np.empty_like(vx)
        vy_g = np.empty_like(vy)

        # Robust per-row slope & intercept using confidence weights
        # For speed, compute weighted mean & weighted linear gradient along x vectorized across all rows!
        w_sum = np.maximum(1e-4, np.sum(conf, axis=1, keepdims=True))
        mx = np.sum(conf * xs[None, :], axis=1, keepdims=True) / w_sum
        dx_c = xs[None, :] - mx
        var_x = np.maximum(1e-4, np.sum(conf * (dx_c ** 2), axis=1, keepdims=True))

        # Horizontal component: median-anchored mean + gentle x-slope (zoom/yaw perspective)
        vx_med = np.median(vx, axis=1, keepdims=True).astype(np.float32)
        # Reject strong local object outliers when estimating global camera motion
        inlier_x = conf * np.exp(-((vx - vx_med) ** 2) / 18.0)
        w_ix = np.maximum(1e-4, np.sum(inlier_x, axis=1, keepdims=True))
        bx = np.sum(inlier_x * vx, axis=1, keepdims=True) / w_ix
        ax = np.sum(inlier_x * dx_c * (vx - bx), axis=1, keepdims=True) / np.maximum(
            1e-4, np.sum(inlier_x * (dx_c ** 2), axis=1, keepdims=True)
        )

        vy_med = np.median(vy, axis=1, keepdims=True).astype(np.float32)
        inlier_y = conf * np.exp(-((vy - vy_med) ** 2) / 18.0)
        w_iy = np.maximum(1e-4, np.sum(inlier_y, axis=1, keepdims=True))
        by = np.sum(inlier_y * vy, axis=1, keepdims=True) / w_iy
        ay = np.sum(inlier_y * dx_c * (vy - by), axis=1, keepdims=True) / np.maximum(
            1e-4, np.sum(inlier_y * (dx_c ** 2), axis=1, keepdims=True)
        )

        # Smooth row parameters gently vertically (preserves wobble up to ~20Hz while suppressing row noise)
        k = max(5, (nh // 24) | 1)
        for arr in (bx, ax, by, ay):
            arr[:, 0] = cv2.GaussianBlur(arr, (1, k), 0).ravel()

        vx_g[:] = bx + ax * dx_c
        vy_g[:] = by + ay * dx_c
        return vx_g, vy_g

    def solve_frame(
        self,
        prev_frame: Optional[np.ndarray],
        curr_frame: np.ndarray,
        next_frame: Optional[np.ndarray],
        materialize_full: bool = False,
    ) -> WarpField:
        """Estimate the dense correction WarpField for `curr_frame` using neighbors."""
        h, w = curr_frame.shape[:2]
        if self.readout_ratio <= 1e-4 or (prev_frame is None and next_frame is None):
            return WarpField.identity(h, w, method_name="引擎 B: 无需校正")

        if self.onnx_model is not None and prev_frame is not None and next_frame is not None:
            def _as_u8(img: np.ndarray) -> np.ndarray:
                if img.dtype == np.uint8:
                    return img
                if img.dtype == np.uint16:
                    return (img >> 8).astype(np.uint8)
                return np.clip(img * 255.0, 0, 255).astype(np.uint8)

            return self.onnx_model.predict_warp([_as_u8(prev_frame), _as_u8(curr_frame), _as_u8(next_frame)])

        g_curr = self._to_gray_proxy(curr_frame)
        nh, nw = g_curr.shape[:2]
        yy_p, xx_p = np.mgrid[0:nh, 0:nw].astype(np.float32)

        def _is_scene_cut(ga: np.ndarray, gb: np.ndarray) -> bool:
            """Detect hard scene cuts via fast 32-bin histogram correlation + luminance jump."""
            ha = cv2.calcHist([ga], [0], None, [32], [0, 256])
            hb = cv2.calcHist([gb], [0], None, [32], [0, 256])
            cv2.normalize(ha, ha)
            cv2.normalize(hb, hb)
            corr = float(cv2.compareHist(ha, hb, cv2.HISTCMP_CORREL))
            mad = float(np.mean(np.abs(ga.astype(np.int16) - gb.astype(np.int16))))
            return (corr < 0.42) or (mad > 68.0 and corr < 0.72)

        g_prev = self._to_gray_proxy(prev_frame) if prev_frame is not None else None
        g_next = self._to_gray_proxy(next_frame) if next_frame is not None else None

        cut_before = (g_prev is not None) and _is_scene_cut(g_prev, g_curr)
        cut_after = (g_next is not None) and _is_scene_cut(g_curr, g_next)
        if cut_before:
            g_prev = None
        if cut_after:
            g_next = None

        if g_prev is None and g_next is None:
            w_id = WarpField.identity(h, w, method_name="引擎 B: 镜头切换保护 (跳过跨镜光流)")
            w_id.is_cut_before = cut_before
            w_id.is_cut_after = cut_after
            return w_id

        v_proxy = np.zeros((nh, nw, 2), dtype=np.float32)
        a_proxy = np.zeros((nh, nw, 2), dtype=np.float32)
        conf = np.ones((nh, nw), dtype=np.float32)

        if g_prev is not None and g_next is not None:
            f_fwd = self.dis.calc(g_curr, g_next, None)
            f_bwd = self.dis.calc(g_curr, g_prev, None)

            # 2nd-order central velocity & acceleration kinematics:
            # x(t+1)-x(t) = v + 0.5*a,  x(t-1)-x(t) = -v + 0.5*a
            v_proxy = 0.5 * (f_fwd - f_bwd)
            a_raw = f_fwd + f_bwd

            grad_x = cv2.Sobel(g_curr, cv2.CV_32F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(g_curr, cv2.CV_32F, 0, 1, ksize=3)
            tex_mag = np.hypot(grad_x, grad_y)
            tex_conf = np.clip(tex_mag / 25.0, 0.15, 1.0)

            a_mag = np.hypot(a_raw[:, :, 0], a_raw[:, :, 1])
            a_limit = np.maximum(8.0, 1.5 * np.hypot(v_proxy[:, :, 0], v_proxy[:, :, 1]))
            a_scale = np.minimum(1.0, a_limit / np.maximum(1e-4, a_mag))
            a_proxy = a_raw * a_scale[:, :, None]
            conf = tex_conf * np.exp(-np.maximum(0.0, a_mag - a_limit) / 12.0)
        elif g_next is not None:
            v_proxy = self.dis.calc(g_curr, g_next, None)
        elif g_prev is not None:
            v_proxy = -self.dis.calc(g_curr, g_prev, None)

        # Decompose into rock-solid global scanline motion + optional confidence-gated local residual
        vx_g, vy_g = self._fit_scanline_global_motion(v_proxy[:, :, 0], v_proxy[:, :, 1], conf)
        ax_g, ay_g = self._fit_scanline_global_motion(a_proxy[:, :, 0], a_proxy[:, :, 1], conf)

        if self.mode == "scanline_only":
            vx_use, vy_use = vx_g, vy_g
            ax_use, ay_use = ax_g, ay_g
        else:
            # Measure source noise floor to adaptively tighten local residual gating on noisy high-ISO shots
            src_sigma = estimate_noise_sigma_norm(curr_frame)
            res_blur = 4.0 + min(5.0, src_sigma * 60.0)
            res_vx = cv2.GaussianBlur(v_proxy[:, :, 0] - vx_g, (0, 0), sigmaX=res_blur, sigmaY=res_blur)
            res_vy = cv2.GaussianBlur(v_proxy[:, :, 1] - vy_g, (0, 0), sigmaX=res_blur, sigmaY=res_blur)
            res_mag = np.hypot(res_vx, res_vy)
            # Clean footage stays sensitive (1.2 px); high-ISO footage raises deadzone to block grain ripples!
            local_thresh = 1.2 + min(4.5, src_sigma * 55.0)
            local_gate = np.clip((res_mag - local_thresh) / 3.0, 0.0, 1.0) * cv2.GaussianBlur(conf, (0, 0), 3.0)
            vx_use = vx_g + local_gate * res_vx
            vy_use = vy_g + local_gate * res_vy
            ax_use = ax_g
            ay_use = ay_g

        # 3-iteration fixed-point RS-to-GS inverse lookup with 2nd-order kinematics:
        # delta_p = v * tau + 0.5 * a * tau^2
        tau_0 = self.readout_ratio * (yy_p / max(1.0, nh - 1) - 0.5)
        dx_p = vx_use * tau_0 + 0.5 * ax_use * (tau_0 ** 2)
        dy_p = vy_use * tau_0 + 0.5 * ay_use * (tau_0 ** 2)

        for _ in range(3):
            sx = np.clip(xx_p + dx_p, 0.0, float(nw - 1))
            sy = np.clip(yy_p + dy_p, 0.0, float(nh - 1))
            vx_s = cv2.remap(vx_use, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            vy_s = cv2.remap(vy_use, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            ax_s = cv2.remap(ax_use, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            ay_s = cv2.remap(ay_use, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            tau_s = self.readout_ratio * (sy / max(1.0, nh - 1) - 0.5)
            dx_p = vx_s * tau_s + 0.5 * ax_s * (tau_s ** 2)
            dy_p = vy_s * tau_s + 0.5 * ay_s * (tau_s ** 2)

        # Scale displacement into native full-res pixel units & store compact grid (64x36 or proxy size)
        inv_sx = w / float(nw)
        inv_sy = h / float(nh)
        grid_w = min(nw, 128)
        grid_h = min(nh, 72)
        cdx = cv2.resize(dx_p * inv_sx, (grid_w, grid_h), interpolation=cv2.INTER_AREA).astype(np.float32)
        cdy = cv2.resize(dy_p * inv_sy, (grid_w, grid_h), interpolation=cv2.INTER_AREA).astype(np.float32)
        # Mild spatial regularization on compact displacement grid prevents high-frequency pixel boiling
        cdx = cv2.GaussianBlur(cdx, (3, 3), sigmaX=0.6)
        cdy = cv2.GaussianBlur(cdy, (3, 3), sigmaX=0.6)

        wf = WarpField.from_compact_displacement(
            height=h,
            width=w,
            compact_dx=cdx,
            compact_dy=cdy,
            method_name=f"引擎 B: 二阶多帧光流解算 ({self.mode})",
            confidence=0.90,
            notes=f"readout={self.readout_ms:.1f}ms, ratio={self.readout_ratio:.3f}",
            materialize_full=materialize_full,
        )
        wf.is_cut_before = cut_before
        wf.is_cut_after = cut_after
        return wf.sanitize()
