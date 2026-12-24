"""Cross-vendor OpenCL GPU Resampler via OpenCV Transparent API (`cv2.UMat`).

Runs natively on Intel Arc (e.g. Arc B390), AMD Radeon, and NVIDIA GPUs via system OpenCL.dll
with zero extra Python dependencies — ideal fallback when OpenGL is unavailable (e.g. RDP/headless)
or when user explicitly selects OpenCL acceleration.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from ..solver.warp_field import CropBox, WarpField


class OpenCLResampler:
    """OpenCV OpenCL (`cv2.UMat`) hardware-accelerated geometric resampler."""

    def __init__(self) -> None:
        if not cv2.ocl.haveOpenCL():
            raise RuntimeError("OpenCL 不可用")
        cv2.ocl.setUseOpenCL(True)
        if not cv2.ocl.useOpenCL():
            raise RuntimeError("无法激活 OpenCL GPU 上下文")
        dev = cv2.ocl.Device.getDefault()
        self.device_name = dev.name().strip() or "OpenCL GPU"
        self.vendor_name = dev.vendorName().strip()
        self.global_mem_mb = int(dev.globalMemSize() // (1024 * 1024))

    def remap_native(
        self,
        image: np.ndarray,
        warp: WarpField,
        crop_box: Optional[CropBox] = None,
    ) -> np.ndarray:
        h, w = image.shape[:2]
        orig_dtype = image.dtype

        if warp.compact_dx is not None and warp.compact_dy is not None:
            dx = cv2.resize(warp.compact_dx, (w, h), interpolation=cv2.INTER_LINEAR)
            dy = cv2.resize(warp.compact_dy, (w, h), interpolation=cv2.INTER_LINEAR)
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            map_x = xx + dx
            map_y = yy + dy
        else:
            map_x = warp.map_x.astype(np.float32, copy=False)
            map_y = warp.map_y.astype(np.float32, copy=False)

        if crop_box is not None and crop_box.width > 0 and crop_box.height > 0:
            mx_roi = np.ascontiguousarray(map_x[crop_box.y0 : crop_box.y1, crop_box.x0 : crop_box.x1])
            my_roi = np.ascontiguousarray(map_y[crop_box.y0 : crop_box.y1, crop_box.x0 : crop_box.x1])
        else:
            mx_roi = np.ascontiguousarray(map_x)
            my_roi = np.ascontiguousarray(map_y)

        # OpenCV OpenCL supports native uint8, uint16, and float32 remap directly on GPU!
        u_src = cv2.UMat(np.ascontiguousarray(image))
        u_mx = cv2.UMat(mx_roi)
        u_my = cv2.UMat(my_roi)
        # INTER_CUBIC on OpenCL UMat runs hardware-accelerated Catmull-Rom-like bicubic
        u_out = cv2.remap(u_src, u_mx, u_my, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        out = u_out.get()

        if out.dtype != orig_dtype:
            if orig_dtype == np.uint8:
                return np.clip(np.rint(out), 0, 255).astype(np.uint8)
            if orig_dtype == np.uint16:
                return np.clip(np.rint(out), 0, 65535).astype(np.uint16)
            return out.astype(orig_dtype, copy=False)
        return out

    def close(self) -> None:
        pass
