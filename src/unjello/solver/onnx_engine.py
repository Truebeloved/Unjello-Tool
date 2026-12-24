"""Unified ONNX Runtime displacement-field inference with automatic GPU backend routing.

Priority order:
  1. NVIDIA TensorRT (RTX 3060 12GB / RTX series)
  2. NVIDIA CUDA
  3. Intel OpenVINO (Intel Arc B390 / Xe iGPU)
  4. Windows DirectML (cross-vendor Intel / AMD / NVIDIA)
  5. CPU fallback
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .warp_field import WarpField

PROVIDER_PRIORITY = [
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "OpenVINOExecutionProvider",
    "DmlExecutionProvider",
    "CPUExecutionProvider",
]


class ONNXDisplacementModel:
    """Runs an ONNX neural network that predicts dense (dx, dy) correction flow fields."""

    def __init__(self, model_path: Path, preferred_provider: Optional[str] = None) -> None:
        self.model_path = Path(model_path)
        self.session = None
        self.active_provider = "Unavailable"
        self.input_names: List[str] = []
        self.output_names: List[str] = []

        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        import onnxruntime as ort  # type: ignore

        avail = ort.get_available_providers()
        providers: List[str] = []
        if preferred_provider and preferred_provider in avail:
            providers.append(preferred_provider)
        for ep in PROVIDER_PRIORITY:
            if ep in avail and ep not in providers:
                providers.append(ep)

        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        used = self.session.get_providers()
        self.active_provider = used[0] if used else "CPUExecutionProvider"
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]

    @staticmethod
    def is_runtime_installed() -> bool:
        try:
            import onnxruntime  # type: ignore  # noqa: F401

            return True
        except Exception:
            return False

    def predict_warp(
        self,
        frames_rgb_u8: List[np.ndarray],
        input_size: Tuple[int, int] = (512, 288),
    ) -> WarpField:
        """Run ONNX model on 1..N proxy frames and upsample the predicted flow to full resolution."""
        assert self.session is not None
        h_orig, w_orig = frames_rgb_u8[0].shape[:2]
        w_in, h_in = input_size

        # Concatenate frames along channel dimension (standard multi-frame RS model convention)
        tensors = []
        for fr in frames_rgb_u8:
            resized = cv2.resize(fr, (w_in, h_in), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            tensors.append(np.transpose(resized, (2, 0, 1)))  # (3, H, W)
        x = np.concatenate(tensors, axis=0)[None, :, :, :].astype(np.float32)

        outputs = self.session.run(self.output_names, {self.input_names[0]: x})
        flow = outputs[0][0]  # Expect (2, h_in, w_in)
        dx_low = flow[0].astype(np.float32)
        dy_low = flow[1].astype(np.float32)

        # Upsample displacement field to full original resolution and scale pixel units
        dx = cv2.resize(dx_low, (w_orig, h_orig), interpolation=cv2.INTER_CUBIC) * (w_orig / float(w_in))
        dy = cv2.resize(dy_low, (w_orig, h_orig), interpolation=cv2.INTER_CUBIC) * (h_orig / float(h_in))

        return WarpField.from_displacement(
            dx,
            dy,
            method_name=f"ONNX AI 位移场 ({self.active_provider})",
            confidence=0.9,
            notes=f"Model={self.model_path.name}",
        )
