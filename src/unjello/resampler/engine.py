"""Unified auto-routed geometric resampler engine (CUDA -> OpenGL GPU Shader -> CPU Float32)."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from ..solver.warp_field import CropBox, WarpField


class ResamplerEngine:
    """Remaps images/frames in their native numeric domain (float32 / uint16 / uint8).

    Never performs tone mapping, gamma compression, or LUT application.
    """

    def __init__(self, backend: str = "auto") -> None:
        """
        Args:
            backend: 'auto', 'cuda', 'gpu_gl', or 'cpu'.
        """
        self.requested_backend = backend
        self.active_backend = "cpu"
        self.backend_description = "CPU Float32 (Lanczos4)"
        self._impl = None
        self._init_backend(backend)

    def _init_backend(self, backend: str) -> None:
        order = {
            "auto": ["cuda", "gpu_gl", "cpu"],
            "cuda": ["cuda", "gpu_gl", "cpu"],
            "gpu_gl": ["gpu_gl", "cpu"],
            "cpu": ["cpu"],
        }.get(backend, ["cuda", "gpu_gl", "cpu"])

        for candidate in order:
            if candidate == "cuda":
                try:
                    from .gpu_cuda import CUDAResampler

                    self._impl = CUDAResampler()
                    self.active_backend = "cuda"
                    self.backend_description = f"NVIDIA CUDA ({self._impl.device_name})"
                    return
                except Exception:
                    continue
            elif candidate == "gpu_gl":
                try:
                    from .gpu_gl import ModernGLResampler

                    self._impl = ModernGLResampler()
                    self.active_backend = "gpu_gl"
                    self.backend_description = f"GPU OpenGL Shader ({self._impl.renderer_name})"
                    return
                except Exception:
                    continue
            elif candidate == "cpu":
                self._impl = None
                self.active_backend = "cpu"
                self.backend_description = "CPU Float32 (OpenCV Lanczos4)"
                return

    def remap(
        self,
        image: np.ndarray,
        warp: WarpField,
        crop_box: Optional[CropBox] = None,
    ) -> np.ndarray:
        """Apply pure geometric warp while strictly preserving input dtype and dynamic range."""
        orig_dtype = image.dtype

        if orig_dtype == np.uint8:
            f32 = image.astype(np.float32)
            min_v, max_v = 0.0, 255.0
        elif orig_dtype == np.uint16:
            f32 = image.astype(np.float32)
            min_v, max_v = 0.0, 65535.0
        elif orig_dtype == np.float32:
            f32 = image
            min_v, max_v = None, None
        else:
            f32 = image.astype(np.float32)
            min_v, max_v = None, None

        if self._impl is not None:
            out_f32 = self._impl.remap_float32(f32, warp)
        else:
            # High-precision CPU fallback (Lanczos4)
            out_f32 = cv2.remap(
                f32,
                warp.map_x.astype(np.float32),
                warp.map_y.astype(np.float32),
                interpolation=cv2.INTER_LANCZOS4,
                borderMode=cv2.BORDER_REPLICATE,
            )

        if crop_box is not None and crop_box.width > 0 and crop_box.height > 0:
            out_f32 = out_f32[crop_box.y0 : crop_box.y1, crop_box.x0 : crop_box.x1]

        if orig_dtype == np.uint8:
            return np.clip(np.rint(out_f32), min_v, max_v).astype(np.uint8)
        if orig_dtype == np.uint16:
            return np.clip(np.rint(out_f32), min_v, max_v).astype(np.uint16)
        return out_f32.astype(orig_dtype, copy=False)

    def close(self) -> None:
        if self._impl is not None:
            self._impl.close()
            self._impl = None

    def __enter__(self) -> "ResamplerEngine":
        return self

    def __exit__(self, *args) -> None:
        self.close()
