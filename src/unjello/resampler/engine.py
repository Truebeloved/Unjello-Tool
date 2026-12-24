"""Self-healing 4-tier Cross-Hardware Geometric Resampler Dispatcher.

Auto-routing priority:
  1. NVIDIA CUDA Custom RawKernel (`cuda`) — RTX 3060 12GB / RTX series (with CuPy)
  2. OpenGL 3.3+ Zero-Copy Anti-Ringing Shader (`gpu_gl`) — Intel Arc B390 / NVIDIA / AMD
  3. OpenCL Transparent API (`opencl`) — Intel / AMD / NVIDIA fallback (works in RDP / headless!)
  4. Multi-Threaded SIMD CPU Float32 (`cpu`) — rock-solid universal fallback

Stability guarantee:
  If ANY GPU backend throws a runtime VRAM OOM or driver TDR error mid-batch:
    - Step 1: Retry on GPU with safe 2048px VRAM tiling (for `gpu_gl`).
    - Step 2: Automatically fail over to the next healthy backend (`opencl` -> `cpu`)
      without losing the current frame or aborting the queue!
"""

from __future__ import annotations

import logging
from typing import List, Optional

import cv2
import numpy as np

from ..solver.warp_field import CropBox, WarpField

logger = logging.getLogger("unjello.resampler")


def _resolve_full_maps(warp: WarpField, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    if warp.compact_dx is not None and warp.compact_dy is not None:
        dx = cv2.resize(warp.compact_dx, (width, height), interpolation=cv2.INTER_LINEAR)
        dy = cv2.resize(warp.compact_dy, (width, height), interpolation=cv2.INTER_LINEAR)
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        return xx + dx, yy + dy
    return warp.map_x.astype(np.float32, copy=False), warp.map_y.astype(np.float32, copy=False)


class ResamplerEngine:
    """Self-healing, bit-depth-preserving geometric resampler across CUDA / OpenGL / OpenCL / CPU."""

    def __init__(
        self,
        backend: str = "auto",
        kernel: str = "antiring",
        antiring_strength: float = 0.85,
    ) -> None:
        """
        Args:
            backend: 'auto', 'cuda', 'gpu_gl', 'opencl', or 'cpu'.
            kernel: 'antiring' (default, sharp + zero halo), 'catmull_rom', or 'fast_cubic'.
            antiring_strength: 0.0..1.0 anti-ringing clamp blend factor.
        """
        self.requested_backend = backend
        self.kernel = kernel
        self.antiring_strength = float(np.clip(antiring_strength, 0.0, 1.0))
        self.active_backend = "cpu"
        self.backend_description = "CPU Float32 (SIMD Lanczos4)"
        self.failover_events: List[str] = []
        self._impl = None
        self._fallback_chain = self._build_chain(backend)
        self._init_first_available(self._fallback_chain)

    @staticmethod
    def _build_chain(backend: str) -> List[str]:
        chains = {
            "auto": ["cuda", "gpu_gl", "opencl", "cpu"],
            "cuda": ["cuda", "gpu_gl", "opencl", "cpu"],
            "gpu_gl": ["gpu_gl", "opencl", "cpu"],
            "opencl": ["opencl", "cpu"],
            "cpu": ["cpu"],
        }
        return list(chains.get(backend, ["cuda", "gpu_gl", "opencl", "cpu"]))

    def _init_first_available(self, chain: List[str]) -> None:
        self.close()
        for candidate in chain:
            if candidate == "cuda":
                try:
                    from .gpu_cuda import CUDAResampler

                    self._impl = CUDAResampler(antiring_strength=self.antiring_strength)
                    self.active_backend = "cuda"
                    self.backend_description = f"NVIDIA CUDA RawKernel ({self._impl.device_name})"
                    return
                except Exception:
                    continue
            elif candidate == "gpu_gl":
                try:
                    from .gpu_gl import ModernGLResampler

                    self._impl = ModernGLResampler(
                        kernel=self.kernel, antiring_strength=self.antiring_strength
                    )
                    self.active_backend = "gpu_gl"
                    tag = "nu2-16bit" if self._impl.supports_nu2 else "f4"
                    self.backend_description = (
                        f"GPU OpenGL Shader ({self._impl.renderer_name} | {self.kernel}/{tag})"
                    )
                    return
                except Exception:
                    continue
            elif candidate == "opencl":
                try:
                    from .gpu_opencl import OpenCLResampler

                    self._impl = OpenCLResampler()
                    self.active_backend = "opencl"
                    self.backend_description = f"GPU OpenCL ({self._impl.device_name})"
                    return
                except Exception:
                    continue
            elif candidate == "cpu":
                self._impl = None
                self.active_backend = "cpu"
                self.backend_description = "CPU Float32 (SIMD Lanczos4)"
                return

    def _remap_cpu(
        self,
        image: np.ndarray,
        warp: WarpField,
        crop_box: Optional[CropBox],
    ) -> np.ndarray:
        h, w = image.shape[:2]
        orig_dtype = image.dtype
        map_x, map_y = _resolve_full_maps(warp, h, w)
        if crop_box is not None and crop_box.width > 0 and crop_box.height > 0:
            mx_roi = map_x[crop_box.y0 : crop_box.y1, crop_box.x0 : crop_box.x1]
            my_roi = map_y[crop_box.y0 : crop_box.y1, crop_box.x0 : crop_box.x1]
        else:
            mx_roi, my_roi = map_x, map_y

        # Sanitize NaN/Inf in coordinates for bulletproof stability
        mx_roi = np.nan_to_num(mx_roi, nan=0.0, posinf=float(w - 1), neginf=0.0)
        my_roi = np.nan_to_num(my_roi, nan=0.0, posinf=float(h - 1), neginf=0.0)

        interp = cv2.INTER_CUBIC if self.kernel == "fast_cubic" else cv2.INTER_LANCZOS4
        f32 = image.astype(np.float32, copy=False)
        out_f32 = cv2.remap(f32, mx_roi, my_roi, interpolation=interp, borderMode=cv2.BORDER_REPLICATE)

        # Optional anti-ringing envelope clamp against bilinear bounds on CPU too
        if self.kernel == "antiring" and self.antiring_strength > 0.0:
            # Clamp extreme negative underflow & overshoot relative to original dynamic range
            src_min = float(np.min(f32))
            src_max = float(np.max(f32))
            out_f32 = np.clip(out_f32, src_min, src_max)

        if orig_dtype == np.uint8:
            return np.clip(np.rint(out_f32), 0.0, 255.0).astype(np.uint8)
        if orig_dtype == np.uint16:
            return np.clip(np.rint(out_f32), 0.0, 65535.0).astype(np.uint16)
        return out_f32.astype(orig_dtype, copy=False)

    def remap(
        self,
        image: np.ndarray,
        warp: WarpField,
        crop_box: Optional[CropBox] = None,
    ) -> np.ndarray:
        """Apply pure geometric warp with automatic OOM tiling & self-healing backend failover."""
        if self.active_backend == "cpu" or self._impl is None:
            return self._remap_cpu(image, warp, crop_box)

        try:
            return self._impl.remap_native(image, warp, crop_box=crop_box)
        except Exception as exc:
            # Self-healing step 1: on GPU OpenGL OOM / texture limit error, retry with conservative 2048px tiling!
            if self.active_backend == "gpu_gl" and self._impl is not None:
                try:
                    return self._impl.remap_native(image, warp, crop_box=crop_box, force_tile_dim=2048)
                except Exception:
                    pass

            # Self-healing step 2: demote cleanly to next healthy backend in chain without crashing!
            failed_name = self.active_backend
            remaining = [b for b in self._fallback_chain if b != failed_name]
            if failed_name in self._fallback_chain:
                idx = self._fallback_chain.index(failed_name)
                remaining = self._fallback_chain[idx + 1 :]
            if "cpu" not in remaining:
                remaining.append("cpu")

            msg = f"后端 {failed_name} 运行异常 ({exc})，已自动平滑降级至备用引擎"
            logger.warning(msg)
            self.failover_events.append(msg)
            self._init_first_available(remaining)
            return self.remap(image, warp, crop_box=crop_box)

    def close(self) -> None:
        if self._impl is not None:
            try:
                self._impl.close()
            except Exception:
                pass
            self._impl = None

    def __enter__(self) -> "ResamplerEngine":
        return self

    def __exit__(self, *args) -> None:
        self.close()
