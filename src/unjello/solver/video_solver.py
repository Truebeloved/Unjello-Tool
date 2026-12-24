"""Engine B: Multi-Frame Optical Flow & Optional ONNX AI Rolling Shutter Solver for Video.

Solves both global camera shake/panning skew AND local moving-object rolling shutter
distortion without requiring gyroscope metadata.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .onnx_engine import ONNXDisplacementModel
from .warp_field import WarpField


class VideoRollingShutterSolver:
    """Multi-frame visual rolling shutter solver (DIS Optical Flow + optional ONNX AI model)."""

    def __init__(
        self,
        fps: float,
        readout_ms: float,
        mode: str = "global_plus_local",
        analysis_width: int = 640,
        onnx_model_path: Optional[Path] = None,
        onnx_provider: Optional[str] = None,
    ) -> None:
        """
        Args:
            fps: Video frame rate.
            readout_ms: Camera sensor readout time in milliseconds.
            mode: 'scanline_only' (pure smooth per-row global motion) or
                  'global_plus_local' (handles both camera wobble and local moving objects).
            analysis_width: Proxy resolution width for fast optical flow estimation.
            onnx_model_path: Optional path to a pretrained ONNX RS displacement model.
        """
        self.fps = max(1.0, float(fps))
        self.readout_ms = max(0.0, float(readout_ms))
        self.mode = mode
        self.analysis_width = max(256, int(analysis_width))
        # Readout duty cycle: fraction of one frame period spent scanning top-to-bottom
        frame_period_ms = 1000.0 / self.fps
        self.readout_ratio = float(np.clip(self.readout_ms / frame_period_ms, 0.0, 0.98))

        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.dis.setUseSpatialPropagation(True)

        self.onnx_model: Optional[ONNXDisplacementModel] = None
        if onnx_model_path and onnx_model_path.exists() and ONNXDisplacementModel.is_runtime_installed():
            self.onnx_model = ONNXDisplacementModel(onnx_model_path, preferred_provider=onnx_provider)

    @staticmethod
    def _to_gray_proxy(frame_rgb_f32_or_u8: np.ndarray, target_w: int) -> tuple[np.ndarray, float]:
        h, w = frame_rgb_f32_or_u8.shape[:2]
        scale = min(1.0, target_w / float(w))
        nw = max(64, int(round(w * scale)))
        nh = max(64, int(round(h * scale)))

        if frame_rgb_f32_or_u8.dtype != np.uint8:
            # Proxy-only conversion: never touches the original array!
            fmin = float(np.min(frame_rgb_f32_or_u8))
            fmax = float(np.max(frame_rgb_f32_or_u8))
            denom = max(1e-6, fmax - fmin)
            u8 = np.clip((frame_rgb_f32_or_u8 - fmin) / denom * 255.0, 0, 255).astype(np.uint8)
        else:
            u8 = frame_rgb_f32_or_u8

        small = cv2.resize(u8, (nw, nh), interpolation=cv2.INTER_AREA)
        if small.ndim == 3:
            gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        else:
            gray = small
        return gray, scale

    def solve_frame(
        self,
        prev_frame: Optional[np.ndarray],
        curr_frame: np.ndarray,
        next_frame: Optional[np.ndarray],
    ) -> WarpField:
        """Estimate the dense correction WarpField for `curr_frame` using neighbors."""
        h, w = curr_frame.shape[:2]
        if self.readout_ratio <= 1e-4 or (prev_frame is None and next_frame is None):
            return WarpField.identity(h, w, method_name="引擎 B: 无需校正")

        # Priority: ONNX AI displacement model if user provided one
        if self.onnx_model is not None and prev_frame is not None and next_frame is not None:
            def _as_u8(img: np.ndarray) -> np.ndarray:
                if img.dtype == np.uint8:
                    return img
                return np.clip(img * 255.0, 0, 255).astype(np.uint8)

            return self.onnx_model.predict_warp([_as_u8(prev_frame), _as_u8(curr_frame), _as_u8(next_frame)])

        g_curr, scale = self._to_gray_proxy(curr_frame, self.analysis_width)
        nh, nw = g_curr.shape[:2]

        # Compute central velocity v(x, y) in proxy pixels per frame:
        # Flow(curr -> next) tells where pixel at t moves at t+1 (+v)
        # Flow(curr -> prev) tells where pixel at t was at t-1 (-v)
        # Central difference v = 0.5 * (F_fwd - F_bwd) cancels acceleration bias!
        v_proxy = np.zeros((nh, nw, 2), dtype=np.float32)
        if prev_frame is not None and next_frame is not None:
            g_prev, _ = self._to_gray_proxy(prev_frame, self.analysis_width)
            g_next, _ = self._to_gray_proxy(next_frame, self.analysis_width)
            f_fwd = self.dis.calc(g_curr, g_next, None)
            f_bwd = self.dis.calc(g_curr, g_prev, None)
            v_proxy = 0.5 * (f_fwd - f_bwd)
        elif next_frame is not None:
            g_next, _ = self._to_gray_proxy(next_frame, self.analysis_width)
            v_proxy = self.dis.calc(g_curr, g_next, None)
        elif prev_frame is not None:
            g_prev, _ = self._to_gray_proxy(prev_frame, self.analysis_width)
            v_proxy = -self.dis.calc(g_curr, g_prev, None)

        # Note on rolling-shutter optical flow self-consistency:
        # In a rolling shutter video, row y is captured at t + tau(y).
        # If an object moves with image velocity v = (vx, vy) px/frame,
        # the observed pixel at destination global-shutter coordinate (x, y)
        # was actually imaged at rolling-shutter coordinate (x + tau(y)*vx, y + tau(y)*vy),
        # where tau(y) = readout_ratio * (y / (H-1) - 0.5).
        # Because vertical motion shifts which scanline sees the object,
        # exact denominator adjustment is tau_eff = tau(y) / (1 - readout_ratio * vy / H).
        rows_norm = np.linspace(-0.5, 0.5, nh, dtype=np.float32)[:, None]  # (nh, 1)
        tau = self.readout_ratio * rows_norm  # (nh, 1)

        if self.mode == "scanline_only":
            # Robust median velocity per scanline, smoothed vertically for jitter-free pan/wobble removal
            vx_row = np.median(v_proxy[:, :, 0], axis=1).astype(np.float32)
            vy_row = np.median(v_proxy[:, :, 1], axis=1).astype(np.float32)
            k = max(5, (nh // 18) | 1)
            vx_row = cv2.GaussianBlur(vx_row.reshape(-1, 1), (1, k), 0).ravel()
            vy_row = cv2.GaussianBlur(vy_row.reshape(-1, 1), (1, k), 0).ravel()
            dx_proxy = (tau * vx_row[:, None]).repeat(nw, axis=1)
            dy_proxy = (tau * vy_row[:, None]).repeat(nw, axis=1)
        else:
            # Smooth dense velocity field slightly to prevent noise tearing while preserving local moving objects
            vx_dense = cv2.GaussianBlur(v_proxy[:, :, 0], (0, 0), sigmaX=3.0, sigmaY=3.0)
            vy_dense = cv2.GaussianBlur(v_proxy[:, :, 1], (0, 0), sigmaX=3.0, sigmaY=3.0)

            # Fixed-point refinement (2 steps) for exact RS-to-GS inverse lookup
            dx_proxy = tau * vx_dense
            dy_proxy = tau * vy_dense
            yy_p, xx_p = np.mgrid[0:nh, 0:nw].astype(np.float32)
            for _ in range(2):
                sx = np.clip(xx_p + dx_proxy, 0.0, float(nw - 1))
                sy = np.clip(yy_p + dy_proxy, 0.0, float(nh - 1))
                vx_s = cv2.remap(vx_dense, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                vy_s = cv2.remap(vy_dense, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                tau_s = self.readout_ratio * (sy / max(1.0, nh - 1) - 0.5)
                dx_proxy = tau_s * vx_s
                dy_proxy = tau_s * vy_s

        # Upsample displacement field back to native resolution and scale displacement magnitude
        inv_scale_x = w / float(nw)
        inv_scale_y = h / float(nh)
        dx_full = cv2.resize(dx_proxy, (w, h), interpolation=cv2.INTER_CUBIC) * inv_scale_x
        dy_full = cv2.resize(dy_proxy, (w, h), interpolation=cv2.INTER_CUBIC) * inv_scale_y

        return WarpField.from_displacement(
            dx_full,
            dy_full,
            method_name=f"引擎 B: 多帧光流解算 ({self.mode})",
            confidence=0.88,
            notes=f"readout={self.readout_ms:.1f}ms, ratio={self.readout_ratio:.3f}",
        )
