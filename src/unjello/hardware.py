"""Cross-vendor GPU & media hardware detection and auto-routing for UnJello.

Automatically probes:
  1. Windows DXGI GPU adapters (NVIDIA, Intel Arc, AMD) via ctypes (no external tools)
  2. NVIDIA CUDA driver/runtime (nvcuda.dll / cupy / onnxruntime-gpu)
  3. OpenGL / ModernGL GPU shader context (works natively on Intel Arc B390, RTX 3060, AMD)
  4. ONNX Runtime Execution Providers (TensorRT > CUDA > OpenVINO > DirectML > CPU)
  5. FFmpeg binary & hardware video codecs (NVDEC/NVENC, Intel QSV, D3D11VA)
"""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


VENDOR_MAP = {
    0x10DE: "NVIDIA",
    0x8086: "Intel",
    0x1002: "AMD",
    0x1022: "AMD",
    0x1414: "Microsoft",
    0x5143: "Qualcomm",
}


@dataclass
class GPUAdapterInfo:
    index: int
    name: str
    vendor: str
    vendor_id: int
    device_id: int
    dedicated_vram_mb: int
    shared_mem_mb: int
    is_software: bool = False

    @property
    def summary(self) -> str:
        if self.dedicated_vram_mb >= 512:
            mem = f"{self.dedicated_vram_mb / 1024:.1f} GB VRAM"
        else:
            mem = f"{self.shared_mem_mb / 1024:.1f} GB 共享显存"
        return f"{self.name} ({self.vendor}, {mem})"


@dataclass
class HardwareProfile:
    os_name: str
    cpu_count: int
    gpus: List[GPUAdapterInfo] = field(default_factory=list)
    gl_available: bool = False
    gl_vendor: str = ""
    gl_renderer: str = ""
    gl_version: str = ""
    gl_is_software: bool = False
    opencl_available: bool = False
    opencl_device: str = ""
    opencl_mem_mb: int = 0
    cuda_driver_available: bool = False
    cuda_device_count: int = 0
    cuda_device_name: str = ""
    cupy_available: bool = False
    onnx_available: bool = False
    onnx_providers: List[str] = field(default_factory=list)
    ffmpeg_path: Optional[str] = None
    ffmpeg_hwaccels: List[str] = field(default_factory=list)
    ffmpeg_encoders: List[str] = field(default_factory=list)
    rawpy_available: bool = False
    exiftool_path: Optional[str] = None

    # Auto-routed optimal selections
    selected_resampler: str = "CPU (Float32 Lanczos/Cubic)"
    selected_ai_backend: str = "Geometric / Built-in"
    selected_video_hwaccel: str = "CPU (Software)"
    primary_gpu_name: str = "CPU Only"

    def to_rows(self) -> List[tuple[str, str]]:
        """Return key-value pairs for classic CPU-Z / Device Manager style property tables."""
        rows = [
            ("操作系统", self.os_name),
            ("CPU 逻辑线程", str(self.cpu_count)),
            ("主选图形处理器 (GPU)", self.primary_gpu_name),
            ("自动路由 — 几何重采样引擎", self.selected_resampler),
            ("自动路由 — AI 位移场后端", self.selected_ai_backend),
            ("自动路由 — 视频硬件编解码", self.selected_video_hwaccel),
            (
                "NVIDIA CUDA 驱动/运行时",
                f"可用 ({self.cuda_device_count} 设备: {self.cuda_device_name})"
                if self.cuda_driver_available
                else "未检测到 (自动切换至跨厂商 GPU 管线)",
            ),
            (
                "OpenGL GPU Shader (ModernGL)",
                f"可用 ({self.gl_renderer} | GL {self.gl_version})"
                if (self.gl_available and not self.gl_is_software)
                else (f"已跳过软件渲染器 ({self.gl_renderer})" if self.gl_is_software else "不可用"),
            ),
            (
                "OpenCL GPU 通用算子 (cv2.UMat)",
                f"可用 ({self.opencl_device}, {self.opencl_mem_mb / 1024:.1f} GB 共享/显存)"
                if self.opencl_available
                else "不可用",
            ),
            (
                "ONNX Runtime 推理后端",
                ", ".join(self.onnx_providers) if self.onnx_available else "未安装 (可选扩展)",
            ),
            ("FFmpeg 媒体引擎", self.ffmpeg_path or "未找到"),
            (
                "FFmpeg 硬件加速接口",
                ", ".join(self.ffmpeg_hwaccels) if self.ffmpeg_hwaccels else "软件管线",
            ),
            ("RAW 解码引擎 (rawpy/LibRaw)", "可用" if self.rawpy_available else "未安装 (可选 pip install rawpy)"),
            ("ExifTool 元数据引擎", self.exiftool_path or "内置 EXIF/TIFF 引擎 (推荐安装 exiftool)"),
        ]
        for gpu in self.gpus:
            rows.append((f"DXGI 适配器 #{gpu.index}", gpu.summary))
        return rows


def _enumerate_dxgi_gpus() -> List[GPUAdapterInfo]:
    """Enumerate GPUs natively via Windows dxgi.dll COM vtable (works on Win10/11 without WMI)."""
    if sys.platform != "win32":
        return []

    class LUID(ctypes.Structure):
        _fields_ = [("LowPart", ctypes.c_uint32), ("HighPart", ctypes.c_int32)]

    class DXGI_ADAPTER_DESC1(ctypes.Structure):
        _fields_ = [
            ("Description", ctypes.c_wchar * 128),
            ("VendorId", ctypes.c_uint32),
            ("DeviceId", ctypes.c_uint32),
            ("SubSysId", ctypes.c_uint32),
            ("Revision", ctypes.c_uint32),
            ("DedicatedVideoMemory", ctypes.c_size_t),
            ("DedicatedSystemMemory", ctypes.c_size_t),
            ("SharedSystemMemory", ctypes.c_size_t),
            ("AdapterLuid", LUID),
            ("Flags", ctypes.c_uint32),
        ]

    class GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", ctypes.c_uint32),
            ("Data2", ctypes.c_uint16),
            ("Data3", ctypes.c_uint16),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    # IID_IDXGIFactory1 = {770aae78-f26f-4dba-a829-253c83d1b387}
    iid_factory1 = GUID(
        0x770AAE78,
        0xF26F,
        0x4DBA,
        (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87),
    )

    adapters: List[GPUAdapterInfo] = []
    try:
        dxgi = ctypes.windll.LoadLibrary("dxgi.dll")
        factory_ptr = ctypes.c_void_p()
        hr = dxgi.CreateDXGIFactory1(ctypes.byref(iid_factory1), ctypes.byref(factory_ptr))
        if hr != 0 or not factory_ptr.value:
            return []

        # IDXGIFactory1 vtable:
        # 0: QueryInterface, 1: AddRef, 2: Release, ..., 12: EnumAdapters1
        vtable_factory = ctypes.cast(
            ctypes.cast(factory_ptr, ctypes.POINTER(ctypes.c_void_p)).contents,
            ctypes.POINTER(ctypes.c_void_p),
        )
        enum_adapters1_fn = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)
        )(vtable_factory[12])
        release_factory_fn = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtable_factory[2])

        seen_luids = set()
        idx = 0
        while True:
            adapter_ptr = ctypes.c_void_p()
            hr = enum_adapters1_fn(factory_ptr, idx, ctypes.byref(adapter_ptr))
            if hr != 0 or not adapter_ptr.value:
                break

            vtable_adapter = ctypes.cast(
                ctypes.cast(adapter_ptr, ctypes.POINTER(ctypes.c_void_p)).contents,
                ctypes.POINTER(ctypes.c_void_p),
            )
            # IDXGIAdapter1 vtable: 2: Release, 10: GetDesc1
            get_desc1_fn = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(DXGI_ADAPTER_DESC1)
            )(vtable_adapter[10])
            release_adapter_fn = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtable_adapter[2])

            desc = DXGI_ADAPTER_DESC1()
            if get_desc1_fn(adapter_ptr, ctypes.byref(desc)) == 0:
                luid_key = (int(desc.AdapterLuid.HighPart), int(desc.AdapterLuid.LowPart), desc.Description.strip())
                if luid_key not in seen_luids:
                    seen_luids.add(luid_key)
                    is_sw = bool(desc.Flags & 2)  # DXGI_ADAPTER_FLAG_SOFTWARE
                    vendor = VENDOR_MAP.get(desc.VendorId, f"0x{desc.VendorId:04X}")
                    adapters.append(
                        GPUAdapterInfo(
                            index=len(adapters),
                            name=desc.Description.strip(),
                            vendor=vendor,
                            vendor_id=desc.VendorId,
                            device_id=desc.DeviceId,
                            dedicated_vram_mb=int(desc.DedicatedVideoMemory // (1024 * 1024)),
                            shared_mem_mb=int(desc.SharedSystemMemory // (1024 * 1024)),
                            is_software=is_sw,
                        )
                    )
            release_adapter_fn(adapter_ptr)
            idx += 1

        release_factory_fn(factory_ptr)
    except Exception:
        return []

    return adapters


def _probe_cuda() -> tuple[bool, int, str, bool]:
    """Probe NVIDIA CUDA driver (nvcuda.dll) and optional CuPy acceleration."""
    cupy_ok = False
    try:
        import cupy  # type: ignore

        _ = cupy.cuda.runtime.getDeviceCount()
        cupy_ok = True
    except Exception:
        cupy_ok = False

    lib_name = "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"
    try:
        cuda = ctypes.CDLL(lib_name)
        if cuda.cuInit(0) != 0:
            return False, 0, "", cupy_ok
        count = ctypes.c_int(0)
        if cuda.cuDeviceGetCount(ctypes.byref(count)) != 0 or count.value <= 0:
            return False, 0, "", cupy_ok
        dev = ctypes.c_int(0)
        name_buf = ctypes.create_string_buffer(256)
        if cuda.cuDeviceGet(ctypes.byref(dev), 0) == 0:
            cuda.cuDeviceGetName(name_buf, 256, dev)
        return True, count.value, name_buf.value.decode("utf-8", errors="ignore"), cupy_ok
    except Exception:
        return False, 0, "", cupy_ok


def _probe_moderngl() -> tuple[bool, str, str, str, bool]:
    """Probe cross-vendor GPU OpenGL context via ModernGL (rejects fake software GL renderers)."""
    try:
        import moderngl
        from .resampler.gpu_gl import is_software_gl_renderer

        ctx = moderngl.create_standalone_context()
        info = dict(ctx.info)
        ctx.release()
        vendor = str(info.get("GL_VENDOR", ""))
        renderer = str(info.get("GL_RENDERER", ""))
        version = str(info.get("GL_VERSION", ""))
        is_sw = is_software_gl_renderer(renderer)
        return (not is_sw), vendor, renderer, version, is_sw
    except Exception:
        return False, "", "", "", False


def _probe_opencl() -> tuple[bool, str, int]:
    """Probe cross-vendor OpenCL GPU availability via OpenCV Transparent API."""
    try:
        import cv2

        if not cv2.ocl.haveOpenCL():
            return False, "", 0
        cv2.ocl.setUseOpenCL(True)
        if not cv2.ocl.useOpenCL():
            return False, "", 0
        dev = cv2.ocl.Device.getDefault()
        name = dev.name().strip() or "OpenCL GPU"
        mem_mb = int(dev.globalMemSize() // (1024 * 1024))
        return True, name, mem_mb
    except Exception:
        return False, "", 0


def _probe_onnx() -> tuple[bool, List[str]]:
    try:
        import onnxruntime as ort  # type: ignore

        return True, list(ort.get_available_providers())
    except Exception:
        return False, []


def find_ffmpeg_executable() -> Optional[str]:
    """Resolve FFmpeg binary: prefer bundled exe when frozen, then PATH, then imageio-ffmpeg."""
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).parent
        meipass = Path(getattr(sys, "_MEIPASS", exe_dir))
        for cand in (
            exe_dir / "ffmpeg.exe",
            exe_dir / "bin" / "ffmpeg.exe",
            meipass / "ffmpeg.exe",
            meipass / "bin" / "ffmpeg.exe",
        ):
            if cand.exists():
                return str(cand)
    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        return sys_ffmpeg
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.exists(exe):
            return exe
    except Exception:
        pass
    return None


def _probe_ffmpeg_caps(ffmpeg_exe: Optional[str]) -> tuple[List[str], List[str]]:
    if not ffmpeg_exe:
        return [], []
    hwaccels: List[str] = []
    encoders: List[str] = []
    try:
        res = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-hwaccels"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        lines = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
        if "Hardware acceleration methods:" in lines:
            idx = lines.index("Hardware acceleration methods:")
            hwaccels = [ln for ln in lines[idx + 1 :] if ln]
    except Exception:
        pass

    try:
        res = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        out = res.stdout or ""
        for candidate in [
            "hevc_nvenc",
            "h264_nvenc",
            "hevc_qsv",
            "h264_qsv",
            "hevc_amf",
            "h264_amf",
            "prores_ks",
            "libx265",
            "libx264",
        ]:
            if f" {candidate} " in out:
                encoders.append(candidate)
    except Exception:
        pass
    return hwaccels, encoders


def probe_hardware() -> HardwareProfile:
    """Perform full hardware & acceleration backend detection and compute optimal routing."""
    prof = HardwareProfile(
        os_name=f"{platform.system()} {platform.release()} ({platform.machine()})",
        cpu_count=os.cpu_count() or 1,
    )

    prof.gpus = _enumerate_dxgi_gpus()
    prof.cuda_driver_available, prof.cuda_device_count, prof.cuda_device_name, prof.cupy_available = (
        _probe_cuda()
    )
    prof.gl_available, prof.gl_vendor, prof.gl_renderer, prof.gl_version, prof.gl_is_software = _probe_moderngl()
    prof.opencl_available, prof.opencl_device, prof.opencl_mem_mb = _probe_opencl()
    prof.onnx_available, prof.onnx_providers = _probe_onnx()
    prof.ffmpeg_path = find_ffmpeg_executable()
    prof.ffmpeg_hwaccels, prof.ffmpeg_encoders = _probe_ffmpeg_caps(prof.ffmpeg_path)
    prof.exiftool_path = shutil.which("exiftool")

    try:
        import rawpy  # type: ignore  # noqa: F401

        prof.rawpy_available = True
    except Exception:
        prof.rawpy_available = False

    # Select primary physical GPU (prefer NVIDIA discrete > AMD discrete > Intel Arc > other)
    hw_gpus = [g for g in prof.gpus if not g.is_software]
    nvidia_gpus = [g for g in hw_gpus if g.vendor == "NVIDIA"]
    intel_gpus = [g for g in hw_gpus if g.vendor == "Intel"]
    amd_gpus = [g for g in hw_gpus if g.vendor == "AMD"]

    if nvidia_gpus:
        primary = max(nvidia_gpus, key=lambda g: g.dedicated_vram_mb)
        prof.primary_gpu_name = primary.summary
    elif amd_gpus:
        primary = max(amd_gpus, key=lambda g: g.dedicated_vram_mb)
        prof.primary_gpu_name = primary.summary
    elif intel_gpus:
        primary = max(intel_gpus, key=lambda g: g.dedicated_vram_mb + g.shared_mem_mb)
        prof.primary_gpu_name = primary.summary
    elif prof.gl_renderer:
        prof.primary_gpu_name = f"{prof.gl_renderer} ({prof.gl_vendor})"

    # 1. Resampler auto-routing: CUDA RawKernel > ModernGL Zero-Copy Shader > OpenCL GPU > CPU SIMD
    if prof.cuda_driver_available and prof.cupy_available:
        prof.selected_resampler = f"NVIDIA CUDA RawKernel ({prof.cuda_device_name})"
    elif prof.gl_available:
        prof.selected_resampler = f"GPU OpenGL Shader ({prof.gl_renderer})"
    elif prof.opencl_available:
        prof.selected_resampler = f"GPU OpenCL ({prof.opencl_device})"
    else:
        prof.selected_resampler = "CPU Float32 (SIMD Lanczos4)"

    # 2. AI inference auto-routing
    if prof.onnx_available:
        for ep, label in [
            ("TensorrtExecutionProvider", "ONNX Runtime [NVIDIA TensorRT]"),
            ("CUDAExecutionProvider", "ONNX Runtime [NVIDIA CUDA]"),
            ("OpenVINOExecutionProvider", "ONNX Runtime [Intel OpenVINO]"),
            ("DmlExecutionProvider", "ONNX Runtime [Windows DirectML GPU]"),
            ("CPUExecutionProvider", "ONNX Runtime [CPU]"),
        ]:
            if ep in prof.onnx_providers:
                prof.selected_ai_backend = label
                break
    else:
        prof.selected_ai_backend = "内置物理/光流/几何求解器 (可安装 ONNX 启用 AI 模型)"

    # 3. Video hardware codec auto-routing
    if nvidia_gpus and "cuda" in prof.ffmpeg_hwaccels and "hevc_nvenc" in prof.ffmpeg_encoders:
        prof.selected_video_hwaccel = "NVIDIA NVDEC / NVENC (CUDA)"
    elif intel_gpus and "qsv" in prof.ffmpeg_hwaccels and "hevc_qsv" in prof.ffmpeg_encoders:
        prof.selected_video_hwaccel = "Intel Quick Sync Video (QSV 10-bit)"
    elif "d3d11va" in prof.ffmpeg_hwaccels:
        prof.selected_video_hwaccel = "Windows D3D11VA 硬解 + 高精度无损母版编码"
    else:
        prof.selected_video_hwaccel = "高精度软件管线 (10-bit/ProRes 无损色域)"

    return prof


def select_ffmpeg_hw_decode_args(prof: HardwareProfile) -> List[str]:
    """Return safe FFmpeg hardware decode flags when appropriate (never alters color space)."""
    # For strict 10-bit/Log preservation we prefer exact software decode into native bit-depth pipes
    # unless explicitly requested; expose detected hwaccel for UI/CLI reporting.
    if "CUDA" in prof.selected_video_hwaccel:
        return ["-hwaccel", "cuda"]
    if "QSV" in prof.selected_video_hwaccel:
        return ["-hwaccel", "qsv"]
    return []
