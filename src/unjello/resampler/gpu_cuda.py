"""Optional NVIDIA CUDA fast-path resampler (activated automatically on RTX GPUs with CuPy)."""

from __future__ import annotations

import numpy as np

from ..solver.warp_field import WarpField


class CUDAResampler:
    """High-precision 32-bit float bicubic resampler executing directly on NVIDIA CUDA."""

    def __init__(self) -> None:
        import cupy as cp  # type: ignore
        from cupyx.scipy import ndimage as cp_ndimage  # type: ignore

        self.cp = cp
        self.ndimage = cp_ndimage
        props = cp.cuda.runtime.getDeviceProperties(0)
        self.device_name = props["name"].decode("utf-8", errors="ignore")

    def remap_float32(self, img_f32: np.ndarray, warp: WarpField) -> np.ndarray:
        cp = self.cp
        coords = cp.stack(
            [cp.asarray(warp.map_y, dtype=cp.float32), cp.asarray(warp.map_x, dtype=cp.float32)],
            axis=0,
        )
        if img_f32.ndim == 2:
            src_gpu = cp.asarray(img_f32, dtype=cp.float32)
            out_gpu = self.ndimage.map_coordinates(src_gpu, coords, order=3, mode="nearest")
            return cp.asnumpy(out_gpu)

        out_channels = []
        for c in range(img_f32.shape[2]):
            src_gpu = cp.asarray(img_f32[:, :, c], dtype=cp.float32)
            res_gpu = self.ndimage.map_coordinates(src_gpu, coords, order=3, mode="nearest")
            out_channels.append(res_gpu)
        return cp.asnumpy(cp.stack(out_channels, axis=-1))

    def close(self) -> None:
        pass
