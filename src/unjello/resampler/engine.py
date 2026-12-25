"""Self-healing 4-tier Cross-Hardware Noise-Safe Geometric Resampler Dispatcher.

Default kernel: `adaptive_cubic` — automatically measures sensor noise sigma and uses
Mitchell-Netravali on noisy flat areas (sky/Log shadows) + Anti-Ringing Catmull-Rom on real
edges + exact passthrough on near-zero displacements!
"""

from __future__ import annotations

import logging
from typing import List, Optional

import cv2
import numpy as np

from ..solver.warp_field import CropBox, WarpField

logger = logging.getLogger("unjello.resampler")

VALID_KERNELS = ("adaptive_cubic", "antiring", "mitchell", "catmull_rom", "fast_cubic")


def _resolve_full_maps(warp: WarpField, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    if warp.compact_dx is not None and warp.compact_dy is not None:
        dx = cv2.resize(warp.compact_dx, (width, height), interpolation=cv2.INTER_LINEAR)
        dy = cv2.resize(warp.compact_dy, (width, height), interpolation=cv2.INTER_LINEAR)
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        return xx + dx, yy + dy
    return warp.map_x.astype(np.float32, copy=False), warp.map_y.astype(np.float32, copy=False)


class ResamplerEngine:
    """Self-healing, noise-safe, bit-depth-preserving geometric resampler."""

    def __init__(
        self,
        backend: str = "auto",
        kernel: str = "adaptive_cubic",
        antiring_strength: float = 0.90,
    ) -> None:
        self.requested_backend = backend
        self.kernel = kernel if kernel in VALID_KERNELS else "adaptive_cubic"
        self.antiring_strength = float(np.clip(antiring_strength, 0.0, 1.0))
        self.active_backend = "cpu"
        self.backend_description = "CPU Float32 (SIMD Noise-Safe Cubic)"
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

                    self._impl = CUDAResampler(
                        kernel=self.kernel, antiring_strength=self.antiring_strength
                    )
                    self.active_backend = "cuda"
                    self.backend_description = f"NVIDIA CUDA RawKernel ({self._impl.device_name} | {self.kernel})"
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
                self.backend_description = f"CPU Float32 (SIMD {self.kernel})"
                return

    def _remap_cpu(
        self,
        image: np.ndarray,
        warp: WarpField,
        crop_box: Optional[CropBox],
        kernel_override: Optional[str] = None,
    ) -> np.ndarray:
        h, w = image.shape[:2]
        orig_dtype = image.dtype
        map_x, map_y = _resolve_full_maps(warp, h, w)
        if crop_box is not None and crop_box.width > 0 and crop_box.height > 0:
            mx_roi = map_x[crop_box.y0 : crop_box.y1, crop_box.x0 : crop_box.x1]
            my_roi = map_y[crop_box.y0 : crop_box.y1, crop_box.x0 : crop_box.x1]
        else:
            mx_roi, my_roi = map_x, map_y

        mx_roi = np.nan_to_num(mx_roi, nan=0.0, posinf=float(w - 1), neginf=0.0)
        my_roi = np.nan_to_num(my_roi, nan=0.0, posinf=float(h - 1), neginf=0.0)

        k_active = kernel_override or self.kernel
        f32 = image.astype(np.float32, copy=False)

        if k_active in ("mitchell", "fast_cubic"):
            # Ring-minimized blend: cubic + bilinear envelope suppresses high-ISO ringing on CPU
            cub = cv2.remap(f32, mx_roi, my_roi, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            lin = cv2.remap(f32, mx_roi, my_roi, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            out_f32 = 0.7 * cub + 0.3 * lin
        elif k_active in ("adaptive_cubic", "antiring"):
            # Exact 2x2 neighborhood anti-ringing clamp on bicubic (matches GPU shader physics:
            # zero negative-lobe halos on step edges, bit-exact identity passthrough, no bilinear banding)
            cub = cv2.remap(f32, mx_roi, my_roi, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            x0 = np.clip(np.floor(mx_roi).astype(np.int32), 0, w - 1)
            y0 = np.clip(np.floor(my_roi).astype(np.int32), 0, h - 1)
            x1 = np.minimum(x0 + 1, w - 1)
            y1 = np.minimum(y0 + 1, h - 1)
            nb_min = np.minimum(np.minimum(f32[y0, x0], f32[y0, x1]), np.minimum(f32[y1, x0], f32[y1, x1]))
            nb_max = np.maximum(np.maximum(f32[y0, x0], f32[y0, x1]), np.maximum(f32[y1, x0], f32[y1, x1]))
            clamped = np.clip(cub, nb_min, nb_max)
            s = self.antiring_strength if k_active == "antiring" else min(1.0, max(0.85, self.antiring_strength))
            out_f32 = cub + s * (clamped - cub)
        elif k_active == "catmull_rom":
            out_f32 = cv2.remap(f32, mx_roi, my_roi, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        else:
            out_f32 = cv2.remap(f32, mx_roi, my_roi, interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)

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
        kernel_override: Optional[str] = None,
        noise_sigma_override: Optional[float] = None,
    ) -> np.ndarray:
        """Apply pure geometric warp with noise-safe interpolation & self-healing failover."""
        if self.active_backend == "cpu" or self._impl is None:
            return self._remap_cpu(image, warp, crop_box, kernel_override=kernel_override)

        try:
            if self.active_backend in ("gpu_gl", "cuda"):
                return self._impl.remap_native(
                    image,
                    warp,
                    crop_box=crop_box,
                    kernel_override=kernel_override,
                    noise_sigma_override=noise_sigma_override,
                )
            return self._impl.remap_native(image, warp, crop_box=crop_box)
        except Exception as exc:
            if self.active_backend == "gpu_gl" and self._impl is not None:
                try:
                    return self._impl.remap_native(
                        image,
                        warp,
                        crop_box=crop_box,
                        force_tile_dim=2048,
                        kernel_override=kernel_override,
                        noise_sigma_override=noise_sigma_override,
                    )
                except Exception:
                    pass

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
            return self.remap(
                image,
                warp,
                crop_box=crop_box,
                kernel_override=kernel_override,
                noise_sigma_override=noise_sigma_override,
            )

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
