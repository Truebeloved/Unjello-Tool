"""Native Planar YUV 2-Pass Video Rolling Shutter Repair Pipeline.

Key guarantees & transparent disclosures:
  - Decodes in native sensor orientation (`-noautorotate`) and re-stamps exact Display Matrix
    rotation (`-display_rotation:v:0 <deg>`) so vertical phone / portrait videos NEVER turn sideways.
  - Supports 8-bit, 10-bit, AND 12-bit native planar YUV (`yuv420p/422p/444p`, `10le`, `12le`).
  - Default auto-crop (`crop_mode="strict"`) uses exact 100% intersection across all non-cut frames
    (ZERO out-of-bounds clamping smears on any frame). Optional `"percentile98"` trades 2% peak frames
    for wider FOV when explicitly requested.
  - Honest encoder behavior:
      * `ffv1_lossless` / `h265_lossless`: mathematically lossless codec encoding AFTER geometric
        resampling (reported via `codec_lossless=True`; does NOT mean input pixels are unchanged!).
      * `hw_qsv` / `hw_nvenc`: fail fast if requested HW encoder is unavailable (no silent fallback!);
        stamps CICP VUI color primaries, transfer, matrix, AND full-range flag via BSF.
      * `hw_auto`: never silently downsamples 4:2:2 10-bit chroma to 4:2:0; explicitly logs any fallback.
  - Stream scope: copies primary video, audio (`-c:a copy`), chapters (`-map_chapters 1`), and global
    metadata (`-map_metadata 1`). VFR timestamps are converted to CFR (`-r meta.fps`); dynamic HDR10+ /
    Dolby Vision RPU and secondary data tracks are not preserved.
"""

from __future__ import annotations

import math
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from ..camera_db import CameraDatabase
from ..hardware import find_ffmpeg_executable
from ..metadata import VideoMetadata, probe_video
from ..resampler.engine import ResamplerEngine
from ..resampler.noise import estimate_noise_sigma_norm
from ..solver.gyro_solver import (
    GyroRollingShutterSolver,
    load_gyro_sidecar,
    try_extract_embedded_gpmf_gyro,
)
from ..solver.video_solver import VideoRollingShutterSolver
from ..solver.warp_field import CropBox, WarpField, intersect_crop_boxes

VideoProgressCallback = Callable[[int, int, str], None]

# Supported native planar YUV formats: pix_fmt -> (sub_x, sub_y, bit_depth, np_dtype)
PLANAR_YUV_SPECS: Dict[str, Tuple[int, int, int, np.dtype]] = {
    "yuv420p": (2, 2, 8, np.dtype(np.uint8)),
    "yuvj420p": (2, 2, 8, np.dtype(np.uint8)),
    "yuv422p": (2, 1, 8, np.dtype(np.uint8)),
    "yuvj422p": (2, 1, 8, np.dtype(np.uint8)),
    "yuv444p": (1, 1, 8, np.dtype(np.uint8)),
    "yuvj444p": (1, 1, 8, np.dtype(np.uint8)),
    "yuv420p10le": (2, 2, 10, np.dtype("<u2")),
    "yuv422p10le": (2, 1, 10, np.dtype("<u2")),
    "yuv444p10le": (1, 1, 10, np.dtype("<u2")),
    "yuv420p12le": (2, 2, 12, np.dtype("<u2")),
    "yuv422p12le": (2, 1, 12, np.dtype("<u2")),
    "yuv444p12le": (1, 1, 12, np.dtype("<u2")),
}

_CICP_PRIMARIES = {"bt709": 1, "bt470bg": 5, "smpte170m": 6, "bt2020": 9, "smpte432": 12}
_CICP_TRANSFER = {
    "bt709": 1,
    "smpte170m": 6,
    "linear": 8,
    "iec61966-2-1": 13,
    "bt2020-10": 14,
    "bt2020-12": 15,
    "smpte2084": 16,
    "arib-std-b67": 18,
}
_CICP_MATRIX = {"bt709": 1, "bt470bg": 5, "smpte170m": 6, "bt2020nc": 9, "bt2020c": 10}


@dataclass
class VideoRepairOptions:
    auto_crop: bool = True
    crop_mode: str = "strict"        # 'strict' (100% zero edge-smear) | 'percentile98' (wider FOV, may clamp top 2% peak frames)
    keep_aspect: bool = False
    readout_ms_override: Optional[float] = None
    engine_mode: str = "auto"        # 'auto' | 'gyro' | 'visual_hybrid' | 'visual_scanline'
    backend: str = "auto"            # 'auto' | 'cuda' | 'gpu_gl' | 'opencl' | 'cpu'
    kernel: str = "adaptive_cubic"   # 'adaptive_cubic' | 'antiring' | 'mitchell' | 'catmull_rom' | 'fast_cubic'
    gyro_file_override: Optional[Path] = None
    # Explicit gyro camera intrinsics & IMU alignment parameters
    focal_length_mm: Optional[float] = None   # 35mm-equivalent focal length (e.g. 24, 35, 50)
    fov_deg: Optional[float] = None           # Horizontal FOV in degrees (overrides focal_length_mm if set)
    gyro_axis_order: str = "xyz"              # Axis permutation e.g. 'xyz', 'yxz', 'zxy'
    gyro_axis_signs: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    gyro_time_offset_ms: float = 0.0
    lens_k1: float = 0.0
    lens_k2: float = 0.0
    onnx_model_path: Optional[Path] = None
    output_master_codec: str = "same"  # 'same' | 'ffv1_lossless' | 'h265_lossless' | 'prores_hq' | 'hw_auto' | 'hw_qsv' | 'hw_nvenc' | 'h265_10bit' | 'h264'
    crf: int = 16
    temporal_smooth: bool = True
    chroma_noise_safe: bool = True
    export_ofx_track_path: Optional[Path] = None


@dataclass
class VideoRepairResult:
    input_path: Path
    output_path: Path
    frames_processed: int
    engine_used: str
    resampler_backend: str
    encoder_used: str
    original_size: Tuple[int, int]
    output_size: Tuple[int, int]
    log_profile_preserved: str
    input_bit_depth: int
    output_bit_depth: int
    rotation_deg_preserved: float
    max_shift_px: float
    planar_yuv_direct: bool = True
    codec_lossless: bool = False
    encoder_fallback: bool = False
    encoder_warnings: List[str] = field(default_factory=list)
    cancelled: bool = False

    @property
    def bit_depth_preserved(self) -> int:
        """Actual output bit depth (never overstates 12-bit if encoded to 10-bit)."""
        return self.output_bit_depth

    @property
    def mathematically_lossless(self) -> bool:
        """Alias for codec_lossless (codec stage only; geometric resampling always alters pixels)."""
        return self.codec_lossless


def _drain_stream(stream, sink: List[str]) -> None:
    try:
        data = stream.read()
        if data:
            sink.append(data.decode("utf-8", errors="replace"))
    except Exception:
        pass


def _build_color_flags(meta: VideoMetadata) -> List[str]:
    flags: List[str] = []
    if meta.color_primaries and meta.color_primaries != "unknown":
        flags.extend(["-color_primaries", meta.color_primaries])
    if meta.color_transfer and meta.color_transfer != "unknown":
        flags.extend(["-color_trc", meta.color_transfer])
    if meta.color_space and meta.color_space != "unknown":
        flags.extend(["-colorspace", meta.color_space])
    if meta.color_range in ("tv", "pc"):
        flags.extend(["-color_range", meta.color_range])
    return flags


def _build_x265_vui_params(meta: VideoMetadata, lossless: bool = False) -> str:
    params = ["log-level=error"]
    if lossless:
        params.append("lossless=1")
    if meta.color_primaries and meta.color_primaries != "unknown":
        params.append(f"colorprim={meta.color_primaries}")
    if meta.color_transfer and meta.color_transfer != "unknown":
        params.append(f"transfer={meta.color_transfer}")
    if meta.color_space and meta.color_space != "unknown":
        params.append(f"colormatrix={meta.color_space}")
    if meta.color_range == "pc":
        params.append("range=full")
    elif meta.color_range == "tv":
        params.append("range=limited")
    return ":".join(params)


def _build_hw_vui_bsf(meta: VideoMetadata, is_hevc: bool) -> List[str]:
    """Stamp CICP VUI color primaries, transfer, matrix, AND full-range flag onto QSV/NVENC streams."""
    parts: List[str] = []
    p_id = _CICP_PRIMARIES.get((meta.color_primaries or "").lower())
    t_id = _CICP_TRANSFER.get((meta.color_transfer or "").lower())
    m_id = _CICP_MATRIX.get((meta.color_space or "").lower())
    if p_id is not None:
        parts.append(f"colour_primaries={p_id}")
    if t_id is not None:
        parts.append(f"transfer_characteristics={t_id}")
    if m_id is not None:
        parts.append(f"matrix_coefficients={m_id}")
    if meta.color_range == "pc":
        parts.append("video_full_range_flag=1")
    elif meta.color_range == "tv":
        parts.append("video_full_range_flag=0")
    if not parts:
        return []
    bsf_name = "hevc_metadata" if is_hevc else "h264_metadata"
    return ["-bsf:v", f"{bsf_name}={':'.join(parts)}"]


def _align_even_crop(cb: CropBox, full_w: int, full_h: int) -> CropBox:
    x0 = min(full_w - 16, (cb.x0 + 1) & ~1)
    y0 = min(full_h - 16, (cb.y0 + 1) & ~1)
    cw = max(16, (min(full_w, cb.x1) - x0) & ~1)
    ch = max(16, (min(full_h, cb.y1) - y0) & ~1)
    return CropBox(x0=x0, y0=y0, x1=x0 + cw, y1=y0 + ch)


def _can_run_ffmpeg_encoder(ffmpeg_exe: str, encoder_name: str, pix_fmt: str) -> bool:
    try:
        res = subprocess.run(
            [
                ffmpeg_exe,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=128x128:r=25:d=0.08",
                "-c:v",
                encoder_name,
                "-pix_fmt",
                pix_fmt,
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            timeout=5,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


def _choose_pipe_and_encoder(
    ffmpeg_exe: str,
    meta: VideoMetadata,
    opts: VideoRepairOptions,
) -> Tuple[str, List[str], str, str, bool, bool, List[str]]:
    """Select native planar YUV pipe pixel format & real encoder without silent quality lies.

    Returns:
        (pipe_pix, enc_args, ext, label, codec_lossless, is_fallback, warnings)
    """
    warnings: List[str] = []
    is_12bit = meta.bit_depth >= 12
    is_high_bit = meta.bit_depth >= 10
    src_pix = (meta.pix_fmt or "").lower()
    norm_pix = src_pix.replace("yuvj", "yuv")
    mode = opts.output_master_codec

    # 1. FFV1 Level 3 — supports 8-bit, 10-bit, AND true 12-bit 4:2:0/4:2:2/4:4:4!
    if mode == "ffv1_lossless":
        if norm_pix in PLANAR_YUV_SPECS:
            pipe_pix = norm_pix
        elif is_12bit:
            pipe_pix = "yuv422p12le" if "422" in norm_pix else ("yuv444p12le" if "444" in norm_pix else "yuv420p12le")
        else:
            pipe_pix = "yuv422p10le" if is_high_bit else "yuv420p"
        return (
            pipe_pix,
            ["-c:v", "ffv1", "-level", "3", "-coder", "1", "-context", "1", "-slicecrc", "1", "-pix_fmt", pipe_pix],
            ".mkv",
            f"FFV1 Level 3 编码数学无损 ({pipe_pix})",
            True,
            False,
            warnings,
        )

    # 2. H.265 Lossless (`lossless=1`) — probe 12-bit support cleanly; warn if 12-bit must step to 10-bit
    if mode == "h265_lossless":
        if is_12bit and norm_pix in ("yuv420p12le", "yuv422p12le", "yuv444p12le"):
            if _can_run_ffmpeg_encoder(ffmpeg_exe, "libx265", norm_pix):
                pipe_pix = norm_pix
            else:
                pipe_pix = norm_pix.replace("12le", "10le")
                warnings.append(f"当前 FFmpeg 内置 libx265 未编译 12-bit 支持，已降位深为 {pipe_pix}")
        elif is_high_bit:
            pipe_pix = norm_pix if norm_pix in ("yuv420p10le", "yuv422p10le", "yuv444p10le") else "yuv420p10le"
        else:
            pipe_pix = norm_pix if norm_pix in ("yuv420p", "yuv422p", "yuv444p") else "yuv420p"
        return (
            pipe_pix,
            [
                "-c:v",
                "libx265",
                "-preset",
                "medium",
                "-pix_fmt",
                pipe_pix,
                "-x265-params",
                _build_x265_vui_params(meta, lossless=True),
                "-tag:v",
                "hvc1",
            ],
            ".mp4",
            f"H.265 编码数学无损 (libx265 lossless=1, {pipe_pix})",
            True,
            False,
            warnings,
        )

    # 3. Apple ProRes 422 HQ 10-bit Editing Master (.mov)
    if mode == "prores_hq":
        pipe_pix = norm_pix if norm_pix in ("yuv422p10le", "yuv444p10le") else "yuv422p10le"
        if is_12bit:
            warnings.append("ProRes 422 HQ 为 10-bit 编码，12-bit 源已转换为 10-bit")
        return (
            pipe_pix,
            ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"],
            ".mov",
            "Apple ProRes 422 HQ 10-bit (后期母版，有损)",
            False,
            False,
            warnings,
        )

    # 4. Real Hardware Encoders (NVENC / QSV) — fail fast on explicit request, honest warning on chroma/bit reduction
    if mode in ("hw_auto", "hw_nvenc", "hw_qsv"):
        is_422_or_444 = ("422" in norm_pix) or ("444" in norm_pix)
        if mode == "hw_auto" and (is_422_or_444 or is_12bit):
            # Refuse to silently degrade 4:2:2 / 12-bit chroma under `hw_auto`!
            warnings.append(
                f"源素材为 {meta.pix_fmt or f'{meta.bit_depth}-bit'}，hw_auto 拒绝静默降采样至 4:2:0，自动改用软件高精度编码"
            )
        else:
            want_order = (
                ["nvenc", "qsv"] if mode == "hw_auto" else (["nvenc"] if mode == "hw_nvenc" else ["qsv"])
            )
            for hw_kind in want_order:
                if hw_kind == "nvenc":
                    enc = "hevc_nvenc" if (is_high_bit or meta.codec_name in ("hevc", "h265")) else "h264_nvenc"
                    enc_pix = "p010le" if is_high_bit else "nv12"
                    pipe_pix = "yuv420p10le" if is_high_bit else "yuv420p"
                    if _can_run_ffmpeg_encoder(ffmpeg_exe, enc, enc_pix):
                        if is_422_or_444:
                            warnings.append(f"强制 {enc} 编码不支持 4:2:2/4:4:4，色度已显式降采样至 4:2:0 ({enc_pix})")
                        if is_12bit:
                            warnings.append(f"强制 {enc} 编码最高 10-bit，12-bit 源已降位深至 10-bit")
                        args = ["-c:v", enc, "-cq", str(opts.crf), "-preset", "p5", "-pix_fmt", enc_pix]
                        if enc == "hevc_nvenc":
                            args.extend(["-tag:v", "hvc1"])
                        args.extend(_build_hw_vui_bsf(meta, is_hevc=(enc == "hevc_nvenc")))
                        return (
                            pipe_pix,
                            args,
                            meta.path.suffix.lower() or ".mp4",
                            f"NVIDIA {enc} 硬件编码 (有损)",
                            False,
                            False,
                            warnings,
                        )
                elif hw_kind == "qsv":
                    enc = "hevc_qsv" if (is_high_bit or meta.codec_name in ("hevc", "h265")) else "h264_qsv"
                    enc_pix = "p010le" if is_high_bit else "nv12"
                    pipe_pix = "yuv420p10le" if is_high_bit else "yuv420p"
                    if _can_run_ffmpeg_encoder(ffmpeg_exe, enc, enc_pix):
                        if is_422_or_444:
                            warnings.append(f"强制 {enc} 编码不支持 4:2:2/4:4:4，色度已显式降采样至 4:2:0 ({enc_pix})")
                        if is_12bit:
                            warnings.append(f"强制 {enc} 编码最高 10-bit，12-bit 源已降位深至 10-bit")
                        args = ["-c:v", enc, "-global_quality", str(opts.crf), "-pix_fmt", enc_pix]
                        if enc == "hevc_qsv":
                            args.extend(["-tag:v", "hvc1"])
                        args.extend(_build_hw_vui_bsf(meta, is_hevc=(enc == "hevc_qsv")))
                        return (
                            pipe_pix,
                            args,
                            meta.path.suffix.lower() or ".mp4",
                            f"Intel {enc} 硬件编码 (有损)",
                            False,
                            False,
                            warnings,
                        )

            if mode in ("hw_qsv", "hw_nvenc"):
                raise RuntimeError(
                    f"请求的硬件编码器 ({mode}) 在本机驱动或 FFmpeg 环境中不可用，已中止执行（拒绝静默降级为软件有损编码）。"
                    "如需自动兜底请使用 --codec hw_auto 或 --codec same。"
                )
            warnings.append("本机无可用 NVENC/QSV 硬件编码器，hw_auto 已显式回退至软件编码")

    is_fallback = mode == "hw_auto"

    # 5. Software Re-encode (`same` / `h265_10bit` / `h264` / explicit hw_auto fallback)
    if mode == "h265_10bit" or (mode in ("same", "hw_auto") and is_high_bit):
        if is_12bit and norm_pix in ("yuv420p12le", "yuv422p12le", "yuv444p12le"):
            if _can_run_ffmpeg_encoder(ffmpeg_exe, "libx265", norm_pix):
                pipe_pix = norm_pix
            else:
                pipe_pix = norm_pix.replace("12le", "10le")
                warnings.append(f"当前 FFmpeg libx265 不支持 12-bit，输出已降位深为 {pipe_pix}（如需保留 12-bit 请选 ffv1_lossless）")
        else:
            pipe_pix = norm_pix if norm_pix in ("yuv422p10le", "yuv444p10le", "yuv420p10le") else (
                "yuv422p10le" if "422" in norm_pix else "yuv420p10le"
            )
        return (
            pipe_pix,
            [
                "-c:v",
                "libx265",
                "-crf",
                str(opts.crf),
                "-preset",
                "medium",
                "-pix_fmt",
                pipe_pix,
                "-x265-params",
                _build_x265_vui_params(meta, lossless=False),
                "-tag:v",
                "hvc1",
            ],
            meta.path.suffix.lower() or ".mp4",
            f"libx265 CRF {opts.crf} 高码率有损 ({pipe_pix})",
            False,
            is_fallback,
            warnings,
        )

    pipe_pix = norm_pix if norm_pix in ("yuv420p", "yuv422p", "yuv444p") else "yuv420p"
    codec = "libx265" if (mode != "h264" and meta.codec_name in ("hevc", "h265")) else "libx264"
    args = ["-c:v", codec, "-crf", str(opts.crf), "-preset", "medium", "-pix_fmt", pipe_pix]
    if codec == "libx265":
        args.extend(["-x265-params", _build_x265_vui_params(meta, lossless=False), "-tag:v", "hvc1"])
    return (
        pipe_pix,
        args,
        meta.path.suffix.lower() or ".mp4",
        f"{codec} CRF {opts.crf} 高码率有损 ({pipe_pix})",
        False,
        is_fallback,
        warnings,
    )


def _resolve_focal_length_px(width: int, opts: VideoRepairOptions) -> Optional[float]:
    if opts.fov_deg is not None and 5.0 < opts.fov_deg < 175.0:
        return 0.5 * float(width) / math.tan(math.radians(opts.fov_deg) * 0.5)
    if opts.focal_length_mm is not None and opts.focal_length_mm > 1.0:
        # 35mm full-frame horizontal sensor width = 36.0 mm
        return float(width) * (float(opts.focal_length_mm) / 36.0)
    return None


def _scale_warp_for_chroma(warp: WarpField, cw: int, ch: int, sub_x: int, sub_y: int) -> WarpField:
    inv_sx = 1.0 / float(sub_x)
    inv_sy = 1.0 / float(sub_y)
    if warp.compact_dx is not None and warp.compact_dy is not None:
        return WarpField.from_compact_displacement(
            height=ch,
            width=cw,
            compact_dx=(warp.compact_dx * inv_sx).astype(np.float32),
            compact_dy=(warp.compact_dy * inv_sy).astype(np.float32),
            method_name=warp.method_name,
            materialize_full=False,
        )
    import cv2

    mx_c = cv2.resize(warp.map_x, (cw, ch), interpolation=cv2.INTER_LINEAR) * inv_sx
    my_c = cv2.resize(warp.map_y, (cw, ch), interpolation=cv2.INTER_LINEAR) * inv_sy
    return WarpField(map_x=mx_c.astype(np.float32), map_y=my_c.astype(np.float32), method_name=warp.method_name)


def _remap_plane_highbit_exact(
    resampler: ResamplerEngine,
    plane: np.ndarray,
    bit_depth: int,
    warp: WarpField,
    crop: Optional[CropBox],
    kernel_override: Optional[str],
    noise_sigma_override: Optional[float],
) -> np.ndarray:
    """Bit-exact 10-bit (0..1023) or 12-bit (0..4095) GPU resampling via exact shift into 16-bit UNORM."""
    shift = 16 - bit_depth
    max_code = (1 << bit_depth) - 1
    half = 1 << (shift - 1)
    scaled16 = plane.astype(np.uint16) << shift
    out16 = resampler.remap(
        scaled16,
        warp,
        crop_box=crop,
        kernel_override=kernel_override,
        noise_sigma_override=noise_sigma_override,
    )
    return np.minimum(max_code, (out16.astype(np.uint32) + half) >> shift).astype("<u2")


def _analyze_video_pass1_proxy(
    ffmpeg_exe: str,
    input_path: Path,
    meta: VideoMetadata,
    solver: VideoRollingShutterSolver,
    temporal_smooth: bool,
    progress_cb: Optional[VideoProgressCallback],
    stop_event: Optional[threading.Event],
) -> List[WarpField]:
    pw = min(meta.width, solver.analysis_width) & ~1
    ph = max(64, int(round(meta.height * (pw / float(meta.width)))) & ~1)
    frame_bytes = pw * ph

    # `-noautorotate` keeps pixel rows aligned with the camera sensor's true readout scanlines!
    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-noautorotate",
        "-i",
        str(input_path),
        "-vf",
        f"scale={pw}:{ph}:flags=area",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdout is not None

    def read_gray() -> Optional[np.ndarray]:
        buf = proc.stdout.read(frame_bytes)
        if not buf or len(buf) < frame_bytes:
            return None
        return np.frombuffer(buf, dtype=np.uint8).reshape((ph, pw)).copy()

    warps: List[WarpField] = []
    f_prev: Optional[np.ndarray] = None
    f_curr: Optional[np.ndarray] = read_gray()
    f_next: Optional[np.ndarray] = read_gray() if f_curr is not None else None

    idx = 0
    try:
        while f_curr is not None:
            if stop_event is not None and stop_event.is_set():
                break
            w_p = solver.solve_frame(f_prev, f_curr, f_next, materialize_full=False)
            assert w_p.compact_dx is not None and w_p.compact_dy is not None
            sx = meta.width / float(pw)
            sy = meta.height / float(ph)
            w_full = WarpField.from_compact_displacement(
                height=meta.height,
                width=meta.width,
                compact_dx=w_p.compact_dx * sx,
                compact_dy=w_p.compact_dy * sy,
                method_name=w_p.method_name,
                confidence=w_p.confidence,
                notes=w_p.notes,
                materialize_full=False,
            )
            w_full.is_cut_before = w_p.is_cut_before
            w_full.is_cut_after = w_p.is_cut_after
            warps.append(w_full.sanitize())
            idx += 1
            if progress_cb and (idx == 1 or idx % 10 == 0):
                tot = max(idx, meta.frame_count)
                progress_cb(idx, tot * 2, f"阶段 1/2 代理运动分析 ({idx}/{tot} 帧)...")
            f_prev = f_curr
            f_curr = f_next
            f_next = read_gray() if f_curr is not None else None
    finally:
        proc.stdout.close()
        proc.wait(timeout=10)

    n = len(warps)
    if temporal_smooth and n >= 3:
        dx_stack = np.stack([w.compact_dx for w in warps], axis=0)
        dy_stack = np.stack([w.compact_dy for w in warps], axis=0)
        weights_5 = (-2, 0.06), (-1, 0.24), (0, 0.40), (1, 0.24), (2, 0.06)
        for i in range(n):
            if warps[i].is_cut_before or warps[i].is_cut_after:
                continue
            acc_x = np.zeros_like(dx_stack[0])
            acc_y = np.zeros_like(dy_stack[0])
            w_tot = 0.0
            for off, wt in weights_5:
                j = i + off
                if j < 0 or j >= n:
                    continue
                lo, hi = min(i, j), max(i, j)
                crossed = any(warps[k].is_cut_after or warps[k + 1].is_cut_before for k in range(lo, hi))
                if crossed:
                    continue
                acc_x += wt * dx_stack[j]
                acc_y += wt * dy_stack[j]
                w_tot += wt
            if w_tot > 0.0:
                warps[i].compact_dx = np.ascontiguousarray(acc_x / w_tot, dtype=np.float32)
                warps[i].compact_dy = np.ascontiguousarray(acc_y / w_tot, dtype=np.float32)

    return warps


def repair_video(
    input_path: Path,
    output_path: Optional[Path] = None,
    options: Optional[VideoRepairOptions] = None,
    db: Optional[CameraDatabase] = None,
    progress_cb: Optional[VideoProgressCallback] = None,
    stop_event: Optional[threading.Event] = None,
) -> VideoRepairResult:
    """Repair rolling shutter distortion across a video in native planar YUV space."""
    opts = options or VideoRepairOptions()
    db = db or CameraDatabase()
    input_path = Path(input_path)

    ffmpeg_exe = find_ffmpeg_executable()
    if not ffmpeg_exe:
        raise RuntimeError("未找到 FFmpeg 可执行文件，请安装 ffmpeg 或 imageio-ffmpeg。")

    meta = probe_video(input_path, db=db)
    if meta.width <= 0 or meta.height <= 0:
        raise RuntimeError(f"无法读取视频尺寸: {input_path}")

    readout_ms = opts.readout_ms_override if opts.readout_ms_override is not None else meta.readout_ms
    pipe_pix, enc_args, suggested_ext, enc_label, is_codec_lossless, is_fallback, enc_warnings = (
        _choose_pipe_and_encoder(ffmpeg_exe, meta, opts)
    )

    if output_path is None:
        force_ext = opts.output_master_codec in ("prores_hq", "ffv1_lossless", "h265_lossless")
        ext = suggested_ext if force_ext else (input_path.suffix or suggested_ext)
        output_path = input_path.with_name(f"{input_path.stem}_unjello{ext}")
    else:
        output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Auto-route Engine A (Gyro) vs Engine B (2-Pass Visual Optical Flow / optional ONNX)
    gyro_solver: Optional[GyroRollingShutterSolver] = None
    gyro_path = opts.gyro_file_override or meta.gyro_sidecar_path
    focal_px = _resolve_focal_length_px(meta.width, opts)

    if opts.engine_mode in ("auto", "gyro"):
        track = None
        if gyro_path and gyro_path.exists():
            track = load_gyro_sidecar(gyro_path)
        elif meta.has_gyro and "GPMF" in meta.gyro_source:
            track = try_extract_embedded_gpmf_gyro(input_path, meta.duration_sec)
        if track is not None:
            gyro_solver = GyroRollingShutterSolver(
                gyro_track=track,
                readout_ms=readout_ms,
                focal_length_px=focal_px,
                time_offset_sec=opts.gyro_time_offset_ms / 1000.0,
                axis_order=opts.gyro_axis_order,
                axis_signs=opts.gyro_axis_signs,
                lens_k1=opts.lens_k1,
                lens_k2=opts.lens_k2,
            )

    precomputed_warps: Optional[List[WarpField]] = None
    crop_box: Optional[CropBox] = None
    out_w, out_h = meta.width & ~1, meta.height & ~1
    crop_pct = 98.0 if opts.crop_mode == "percentile98" else 100.0

    if gyro_solver is not None:
        engine_label = f"引擎 A: 陀螺仪 3D SO(3) 旋转反投影 ({gyro_solver.track.source_name})"
        if opts.auto_crop:
            raw_cb = gyro_solver.compute_clip_safe_crop(
                fps=meta.fps,
                frame_count=max(1, meta.frame_count),
                height=meta.height,
                width=meta.width,
                keep_aspect=opts.keep_aspect,
            )
            crop_box = _align_even_crop(raw_cb, meta.width, meta.height)
            out_w, out_h = crop_box.width, crop_box.height
    else:
        visual_mode = "scanline_only" if opts.engine_mode == "visual_scanline" else "global_plus_local"
        visual_solver = VideoRollingShutterSolver(
            fps=meta.fps,
            readout_ms=readout_ms,
            mode=visual_mode,
            onnx_model_path=opts.onnx_model_path,
        )
        engine_label = f"引擎 B: 二阶多帧光流解算 ({visual_mode}, readout={readout_ms:.1f}ms)"
        precomputed_warps = _analyze_video_pass1_proxy(
            ffmpeg_exe=ffmpeg_exe,
            input_path=input_path,
            meta=meta,
            solver=visual_solver,
            temporal_smooth=opts.temporal_smooth,
            progress_cb=progress_cb,
            stop_event=stop_event,
        )
        if stop_event is not None and stop_event.is_set():
            return VideoRepairResult(
                input_path=input_path,
                output_path=output_path,
                frames_processed=0,
                engine_used=engine_label,
                resampler_backend="Cancelled",
                encoder_used=enc_label,
                original_size=(meta.width, meta.height),
                output_size=(meta.width, meta.height),
                log_profile_preserved=meta.log_profile,
                input_bit_depth=meta.bit_depth,
                output_bit_depth=PLANAR_YUV_SPECS[pipe_pix][2],
                rotation_deg_preserved=meta.rotation_deg,
                max_shift_px=0.0,
                codec_lossless=is_codec_lossless,
                encoder_fallback=is_fallback,
                encoder_warnings=enc_warnings,
                cancelled=True,
            )
        if not precomputed_warps:
            raise RuntimeError("未能从视频流中解码出任何帧。")

        if opts.auto_crop:
            # Strict 100% safe crop across ALL non-cut frames by default (zero edge clamping smears!)
            non_cut = [w for w in precomputed_warps if not (w.is_cut_before and w.is_cut_after)] or precomputed_warps
            frame_boxes = [w.compute_safe_crop(keep_aspect=False) for w in non_cut]
            raw_cb = intersect_crop_boxes(
                frame_boxes,
                meta.width,
                meta.height,
                keep_aspect=opts.keep_aspect,
                robust_percentile=crop_pct,
            )
            crop_box = _align_even_crop(raw_cb, meta.width, meta.height)
            out_w, out_h = crop_box.width, crop_box.height

    if crop_box is None and (out_w != meta.width or out_h != meta.height):
        crop_box = CropBox(0, 0, out_w, out_h)

    sub_x, sub_y, pipe_bits, plane_dtype = PLANAR_YUV_SPECS[pipe_pix]
    bps = plane_dtype.itemsize
    yw, yh = meta.width, meta.height
    cw_src, ch_src = yw // sub_x, yh // sub_y
    y_bytes = yw * yh * bps
    uv_bytes = cw_src * ch_src * bps
    frame_nbytes = y_bytes + 2 * uv_bytes

    chroma_crop: Optional[CropBox] = None
    if crop_box is not None:
        chroma_crop = CropBox(
            x0=crop_box.x0 // sub_x,
            y0=crop_box.y0 // sub_y,
            x1=crop_box.x1 // sub_x,
            y1=crop_box.y1 // sub_y,
        )

    dec_range_flags = ["-color_range", meta.color_range] if meta.color_range in ("tv", "pc") else []
    dec_cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-noautorotate",
        "-i",
        str(input_path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        pipe_pix,
        *dec_range_flags,
        "pipe:1",
    ]

    color_flags = _build_color_flags(meta)
    rotation_in_flags = (
        ["-noautorotate", "-display_rotation:v:0", f"{meta.rotation_deg:g}"]
        if abs(meta.rotation_deg) > 1e-3
        else []
    )
    container_flags = (
        ["-movflags", "+faststart+use_metadata_tags"]
        if output_path.suffix.lower() in (".mp4", ".mov", ".m4v")
        else []
    )
    # MP4 container cannot mux raw PCM (e.g. Nikon/Sony MOV `pcm_s16le`) with `-c:a copy` -> use lossless ALAC!
    if (
        meta.has_audio
        and output_path.suffix.lower() in (".mp4", ".m4v")
        and meta.audio_codec.startswith("pcm_")
    ):
        audio_args = ["-c:a", "alac"]
        enc_warnings.append(
            f"原片音频为未压缩 {meta.audio_codec}，MP4 容器不支持直拷 PCM，已自动无损转封为 ALAC 音频（输出 .mov/.mkv 可原样直拷）。"
        )
    else:
        audio_args = ["-c:a", "copy"]

    enc_cmd = [
        ffmpeg_exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        *rotation_in_flags,
        "-f",
        "rawvideo",
        "-pix_fmt",
        pipe_pix,
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        f"{meta.fps:.6f}",
        *color_flags,
        "-i",
        "pipe:0",
        "-i",
        str(input_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
        "-map_metadata",
        "1",
        "-map_chapters",
        "1",
        *audio_args,
        *enc_args,
        *color_flags,
        *container_flags,
        str(output_path),
    ]

    dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert dec_proc.stdout is not None and enc_proc.stdin is not None

    dec_err: List[str] = []
    enc_err: List[str] = []
    t_dec_err = threading.Thread(target=_drain_stream, args=(dec_proc.stderr, dec_err), daemon=True)
    t_enc_err = threading.Thread(target=_drain_stream, args=(enc_proc.stderr, enc_err), daemon=True)
    t_dec_err.start()
    t_enc_err.start()

    frame_idx = 0
    max_shift = 0.0
    cancelled = False
    used_backend = ""
    total_frames = len(precomputed_warps) if precomputed_warps is not None else max(1, meta.frame_count)
    chroma_kernel = "mitchell" if opts.chroma_noise_safe else opts.kernel
    cached_sigma: Optional[float] = None
    ofx_track_rows: List[Tuple[int, float, float, float]] = []

    try:
        with ResamplerEngine(backend=opts.backend, kernel=opts.kernel) as resampler:
            used_backend = resampler.backend_description
            while True:
                if stop_event is not None and stop_event.is_set():
                    cancelled = True
                    break
                buf = dec_proc.stdout.read(frame_nbytes)
                if not buf or len(buf) < frame_nbytes:
                    break

                mv = memoryview(buf)
                y_plane = np.frombuffer(mv[0:y_bytes], dtype=plane_dtype).reshape((yh, yw))
                u_plane = np.frombuffer(mv[y_bytes : y_bytes + uv_bytes], dtype=plane_dtype).reshape((ch_src, cw_src))
                v_plane = np.frombuffer(mv[y_bytes + uv_bytes :], dtype=plane_dtype).reshape((ch_src, cw_src))

                if gyro_solver is not None:
                    t_center = (frame_idx + 0.5) / max(1.0, meta.fps)
                    warp_y = gyro_solver.solve_frame(t_center, yh, yw)
                else:
                    assert precomputed_warps is not None
                    warp_y = precomputed_warps[min(frame_idx, len(precomputed_warps) - 1)]

                if opts.export_ofx_track_path is not None:
                    if warp_y.compact_dx is not None:
                        row_dx = np.median(warp_y.compact_dx, axis=1)
                    else:
                        row_dx = np.median(warp_y.map_x - np.arange(yw, dtype=np.float32)[None, :], axis=1)
                    yn_tr = np.linspace(-0.5, 0.5, len(row_dx), dtype=np.float64)
                    # Fit dx(yn) = c0 + skew_px * yn + quad_px * (yn^2 - 1/12)
                    A_tr = np.stack([np.ones_like(yn_tr), yn_tr, yn_tr ** 2 - (1.0 / 12.0)], axis=1)
                    coeffs, _, _, _ = np.linalg.lstsq(A_tr, row_dx.astype(np.float64), rcond=None)
                    ofx_track_rows.append((frame_idx, frame_idx / max(1.0, meta.fps), float(coeffs[1]), float(coeffs[2])))

                warp_uv = _scale_warp_for_chroma(warp_y, cw_src, ch_src, sub_x, sub_y)
                max_shift = max(max_shift, warp_y.max_displacement_px())

                if opts.kernel == "adaptive_cubic" and (cached_sigma is None or frame_idx % 15 == 0):
                    cached_sigma = estimate_noise_sigma_norm(y_plane, bit_depth=pipe_bits)

                if pipe_bits in (10, 12):
                    y_out = _remap_plane_highbit_exact(
                        resampler, y_plane, pipe_bits, warp_y, crop_box, opts.kernel, cached_sigma
                    )
                    u_out = _remap_plane_highbit_exact(
                        resampler, u_plane, pipe_bits, warp_uv, chroma_crop, chroma_kernel, 0.0
                    )
                    v_out = _remap_plane_highbit_exact(
                        resampler, v_plane, pipe_bits, warp_uv, chroma_crop, chroma_kernel, 0.0
                    )
                else:
                    y_out = resampler.remap(
                        y_plane, warp_y, crop_box=crop_box, kernel_override=opts.kernel, noise_sigma_override=cached_sigma
                    )
                    u_out = resampler.remap(
                        u_plane, warp_uv, crop_box=chroma_crop, kernel_override=chroma_kernel, noise_sigma_override=0.0
                    )
                    v_out = resampler.remap(
                        v_plane, warp_uv, crop_box=chroma_crop, kernel_override=chroma_kernel, noise_sigma_override=0.0
                    )

                enc_proc.stdin.write(np.ascontiguousarray(y_out, dtype=plane_dtype))
                enc_proc.stdin.write(np.ascontiguousarray(u_out, dtype=plane_dtype))
                enc_proc.stdin.write(np.ascontiguousarray(v_out, dtype=plane_dtype))

                frame_idx += 1
                if progress_cb:
                    base_off = total_frames if precomputed_warps is not None else 0
                    denom = total_frames * 2 if precomputed_warps is not None else total_frames
                    progress_cb(
                        base_off + frame_idx,
                        max(1, denom),
                        f"阶段 2/2 GPU 原生 YUV 渲染 ({frame_idx}/{total_frames} 帧) | {enc_label}",
                    )
    finally:
        try:
            enc_proc.stdin.close()
        except Exception:
            pass
        try:
            dec_proc.stdout.close()
        except Exception:
            pass
        dec_proc.wait(timeout=15)
        ret = enc_proc.wait(timeout=60)
        t_dec_err.join(timeout=2)
        t_enc_err.join(timeout=2)
        if ret != 0 and not cancelled:
            err_msg = "".join(enc_err).strip() or "".join(dec_err).strip()
            raise RuntimeError(f"FFmpeg 封装编码失败 (code {ret}): {err_msg}")

    if opts.export_ofx_track_path is not None and ofx_track_rows:
        tr_path = Path(opts.export_ofx_track_path)
        tr_path.parent.mkdir(parents=True, exist_ok=True)
        with open(tr_path, "w", encoding="utf-8", newline="\n") as tf:
            tf.write("# UnJello OFX Motion Track v1\n")
            tf.write("frame,time_sec,skew_px,quad_px\n")
            for f_i, t_s, sk_p, q_p in ofx_track_rows:
                tf.write(f"{f_i},{t_s:.6f},{sk_p:.4f},{q_p:.4f}\n")

    return VideoRepairResult(
        input_path=input_path,
        output_path=output_path,
        frames_processed=frame_idx,
        engine_used=engine_label,
        resampler_backend=used_backend,
        encoder_used=enc_label,
        original_size=(meta.width, meta.height),
        output_size=(out_w, out_h),
        log_profile_preserved=meta.log_profile,
        input_bit_depth=meta.bit_depth,
        output_bit_depth=pipe_bits,
        rotation_deg_preserved=meta.rotation_deg,
        max_shift_px=max_shift,
        planar_yuv_direct=True,
        codec_lossless=is_codec_lossless,
        encoder_fallback=is_fallback,
        encoder_warnings=enc_warnings,
        cancelled=cancelled,
    )
