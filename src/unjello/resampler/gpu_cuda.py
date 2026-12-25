"""NVIDIA CUDA Custom RawKernel Resampler with Structure-Adaptive Noise-Safe Interpolation.

Mirrors the exact ModernGL noise-safe kernel family on NVIDIA CUDA cores (RTX 3060 12GB / RTX):
  - Exact near-integer passthrough (0.0 dB extra noise on untouched scanlines)
  - Structure-Adaptive hybrid kernel (Mitchell-Netravali on flat/noisy shadows -> Anti-Ringing
    Catmull-Rom on real sharp edges) + dedicated Mitchell / Catmull-Rom / B-Spline modes
  - Compact displacement grid bilinear fetch + GPU-side Auto-Crop in a single fused kernel!
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..solver.warp_field import CropBox, WarpField
from .noise import estimate_noise_sigma_norm

_CUDA_KERNEL_SRC = r"""
extern "C" {

__device__ __forceinline__ void catmull_weights(float f, float w[4]) {
    float f2 = f * f;
    float f3 = f2 * f;
    w[0] = -0.5f * f + f2 - 0.5f * f3;
    w[1] =  1.0f - 2.5f * f2 + 1.5f * f3;
    w[2] =  0.5f * f + 2.0f * f2 - 1.5f * f3;
    w[3] = -0.5f * f2 + 0.5f * f3;
}

__device__ __forceinline__ void mitchell_weights(float f, float w[4]) {
    float f2 = f * f;
    float f3 = f2 * f;
    w[0] = (-7.0f * f3 + 15.0f * f2 - 9.0f * f + 1.0f) / 18.0f;
    w[1] = (21.0f * f3 - 36.0f * f2 + 16.0f) / 18.0f;
    w[2] = (-21.0f * f3 + 27.0f * f2 + 9.0f * f + 1.0f) / 18.0f;
    w[3] = (7.0f * f3 - 6.0f * f2) / 18.0f;
}

__device__ __forceinline__ void bspline_weights(float f, float w[4]) {
    float f2 = f * f;
    float f3 = f2 * f;
    float omf = 1.0f - f;
    w[0] = (omf * omf * omf) / 6.0f;
    w[1] = (3.0f * f3 - 6.0f * f2 + 4.0f) / 6.0f;
    w[2] = (-3.0f * f3 + 3.0f * f2 + 3.0f * f + 1.0f) / 6.0f;
    w[3] = f3 / 6.0f;
}

__device__ __forceinline__ float smoothstep_f(float e0, float e1, float x) {
    float t = fminf(fmaxf((x - e0) / fmaxf(1e-6f, e1 - e0), 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

__device__ __forceinline__ float sample_disp(
    const float* disp, int gw, int gh, float norm_x, float norm_y
) {
    float gx = fminf(fmaxf(norm_x * (float)(gw - 1), 0.0f), (float)(gw - 1));
    float gy = fminf(fmaxf(norm_y * (float)(gh - 1), 0.0f), (float)(gh - 1));
    int x0 = (int)floorf(gx);
    int y0 = (int)floorf(gy);
    int x1 = min(x0 + 1, gw - 1);
    int y1 = min(y0 + 1, gh - 1);
    float fx = gx - (float)x0;
    float fy = gy - (float)y0;
    float v00 = disp[y0 * gw + x0];
    float v10 = disp[y0 * gw + x1];
    float v01 = disp[y1 * gw + x0];
    float v11 = disp[y1 * gw + x1];
    return (1.0f - fy) * ((1.0f - fx) * v00 + fx * v10) + fy * ((1.0f - fx) * v01 + fx * v11);
}

__global__ void unjello_adaptive_cubic_f32(
    const float* __restrict__ src,
    const float* __restrict__ disp_x,
    const float* __restrict__ disp_y,
    float* __restrict__ dst,
    int src_w, int src_h, int channels,
    int gw, int gh, int is_abs,
    int crop_x0, int crop_y0, int out_w, int out_h,
    int kernel_mode, float antiring_strength, float noise_sigma_val
) {
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= out_w || oy >= out_h) return;

    float full_x = (float)(ox + crop_x0);
    float full_y = (float)(oy + crop_y0);

    float sx, sy;
    if (is_abs) {
        int idx = (oy + crop_y0) * src_w + (ox + crop_x0);
        sx = disp_x[idx];
        sy = disp_y[idx];
    } else {
        float nx = full_x / fmaxf(1.0f, (float)(src_w - 1));
        float ny = full_y / fmaxf(1.0f, (float)(src_h - 1));
        sx = full_x + sample_disp(disp_x, gw, gh, nx, ny);
        sy = full_y + sample_disp(disp_y, gw, gh, nx, ny);
    }

    int dst_base = (oy * out_w + ox) * channels;
    float near_x = floorf(sx + 0.5f);
    float near_y = floorf(sy + 0.5f);
    if (fabsf(sx - near_x) < 0.012f && fabsf(sy - near_y) < 0.012f) {
        int cx = min(max((int)near_x, 0), src_w - 1);
        int cy = min(max((int)near_y, 0), src_h - 1);
        int sbase = (cy * src_w + cx) * channels;
        for (int c = 0; c < channels; ++c) dst[dst_base + c] = src[sbase + c];
        return;
    }

    int ix = (int)floorf(sx);
    int iy = (int)floorf(sy);
    float fx = sx - (float)ix;
    float fy = sy - (float)iy;

    // Measure 2x2 central contrast across channels for noise-adaptive weighting
    float max_span = 0.0f;
    float c_lo[4], c_hi[4];
    for (int c = 0; c < channels && c < 4; ++c) {
        int x0 = min(max(ix, 0), src_w - 1), x1 = min(max(ix + 1, 0), src_w - 1);
        int y0 = min(max(iy, 0), src_h - 1), y1 = min(max(iy + 1, 0), src_h - 1);
        float v00 = src[(y0 * src_w + x0) * channels + c];
        float v10 = src[(y0 * src_w + x1) * channels + c];
        float v01 = src[(y1 * src_w + x0) * channels + c];
        float v11 = src[(y1 * src_w + x1) * channels + c];
        c_lo[c] = fminf(fminf(v00, v10), fminf(v01, v11));
        c_hi[c] = fmaxf(fmaxf(v00, v10), fmaxf(v01, v11));
        max_span = fmaxf(max_span, c_hi[c] - c_lo[c]);
    }

    float wx[4], wy[4];
    float ar = antiring_strength;
    if (kernel_mode == 4) {
        bspline_weights(fx, wx);
        bspline_weights(fy, wy);
        ar = 0.0f;
    } else if (kernel_mode == 3) {
        mitchell_weights(fx, wx);
        mitchell_weights(fy, wy);
    } else if (kernel_mode == 0) {
        float wx_cr[4], wy_cr[4], wx_mn[4], wy_mn[4];
        catmull_weights(fx, wx_cr);
        catmull_weights(fy, wy_cr);
        mitchell_weights(fx, wx_mn);
        mitchell_weights(fy, wy_mn);
        float ew = smoothstep_f(1.5f * noise_sigma_val, 3.8f * noise_sigma_val, max_span);
        for (int k = 0; k < 4; ++k) {
            wx[k] = wx_mn[k] + ew * (wx_cr[k] - wx_mn[k]);
            wy[k] = wy_mn[k] + ew * (wy_cr[k] - wy_mn[k]);
        }
        ar = 1.0f + ew * (antiring_strength - 1.0f);
    } else {
        catmull_weights(fx, wx);
        catmull_weights(fy, wy);
        if (kernel_mode == 2) ar = 0.0f;
    }

    for (int c = 0; c < channels; ++c) {
        float acc = 0.0f;
        for (int j = -1; j <= 2; ++j) {
            int cy = min(max(iy + j, 0), src_h - 1);
            float row_s = 0.0f;
            for (int i = -1; i <= 2; ++i) {
                int cx = min(max(ix + i, 0), src_w - 1);
                row_s += wx[i + 1] * src[(cy * src_w + cx) * channels + c];
            }
            acc += wy[j + 1] * row_s;
        }
        if (ar > 0.0f && c < 4) {
            float clamped = fminf(fmaxf(acc, c_lo[c]), c_hi[c]);
            acc = acc + ar * (clamped - acc);
        }
        dst[dst_base + c] = acc;
    }
}

}
"""


class CUDAResampler:
    """High-precision fused CUDA RawKernel Noise-Adaptive Catmull-Rom / Mitchell resampler."""

    def __init__(self, kernel: str = "adaptive_cubic", antiring_strength: float = 0.90) -> None:
        import cupy as cp  # type: ignore

        self.cp = cp
        self.kernel = kernel
        self.antiring_strength = float(np.clip(antiring_strength, 0.0, 1.0))
        props = cp.cuda.runtime.getDeviceProperties(0)
        self.device_name = props["name"].decode("utf-8", errors="ignore")
        self._kernel = cp.RawKernel(_CUDA_KERNEL_SRC, "unjello_adaptive_cubic_f32")

    def remap_native(
        self,
        image: np.ndarray,
        warp: WarpField,
        crop_box: Optional[CropBox] = None,
        kernel_override: Optional[str] = None,
        noise_sigma_override: Optional[float] = None,
    ) -> np.ndarray:
        cp = self.cp
        h, w = image.shape[:2]
        channels = 1 if image.ndim == 2 else image.shape[2]
        orig_dtype = image.dtype

        if crop_box is not None and crop_box.width > 0 and crop_box.height > 0:
            crop_x0, crop_y0 = crop_box.x0, crop_box.y0
            out_w, out_h = crop_box.width, crop_box.height
        else:
            crop_x0, crop_y0 = 0, 0
            out_w, out_h = w, h

        k_name = kernel_override or self.kernel
        k_mode = {"adaptive_cubic": 0, "antiring": 1, "catmull_rom": 2, "mitchell": 3, "fast_cubic": 4}.get(k_name, 0)

        sigma_norm = (
            float(noise_sigma_override)
            if noise_sigma_override is not None
            else (estimate_noise_sigma_norm(image, bit_depth=16 if orig_dtype == np.uint16 else None) if k_mode == 0 else 0.0)
        )
        scale_val = 255.0 if orig_dtype == np.uint8 else (65535.0 if orig_dtype == np.uint16 else 1.0)
        sigma_val = max(0.004 * scale_val, sigma_norm * scale_val)

        src_gpu = cp.asarray(np.ascontiguousarray(image, dtype=np.float32))
        if warp.compact_dx is not None and warp.compact_dy is not None:
            gh, gw = warp.compact_dx.shape[:2]
            dx_gpu = cp.asarray(np.ascontiguousarray(warp.compact_dx, dtype=np.float32))
            dy_gpu = cp.asarray(np.ascontiguousarray(warp.compact_dy, dtype=np.float32))
            is_abs = 0
        else:
            gh, gw = h, w
            dx_gpu = cp.asarray(np.ascontiguousarray(warp.map_x, dtype=np.float32))
            dy_gpu = cp.asarray(np.ascontiguousarray(warp.map_y, dtype=np.float32))
            is_abs = 1

        out_shape = (out_h, out_w) if channels == 1 else (out_h, out_w, channels)
        dst_gpu = cp.empty(out_shape, dtype=cp.float32)

        block = (16, 16)
        grid = ((out_w + block[0] - 1) // block[0], (out_h + block[1] - 1) // block[1])
        self._kernel(
            grid,
            block,
            (
                src_gpu,
                dx_gpu,
                dy_gpu,
                dst_gpu,
                np.int32(w),
                np.int32(h),
                np.int32(channels),
                np.int32(gw),
                np.int32(gh),
                np.int32(is_abs),
                np.int32(crop_x0),
                np.int32(crop_y0),
                np.int32(out_w),
                np.int32(out_h),
                np.int32(k_mode),
                np.float32(self.antiring_strength),
                np.float32(sigma_val),
            ),
        )
        out_f32 = cp.asnumpy(dst_gpu)

        if orig_dtype == np.uint8:
            return np.clip(np.rint(out_f32), 0.0, 255.0).astype(np.uint8)
        if orig_dtype == np.uint16:
            return np.clip(np.rint(out_f32), 0.0, 65535.0).astype(np.uint16)
        return out_f32.astype(orig_dtype, copy=False)

    def remap_float32(self, img_f32: np.ndarray, warp: WarpField) -> np.ndarray:
        return self.remap_native(img_f32.astype(np.float32, copy=False), warp, crop_box=None)

    def close(self) -> None:
        try:
            self.cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass
