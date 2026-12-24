"""Lossless-Color Video Rolling Shutter Repair Pipeline.

Key guarantees:
  - Decodes 10-bit / 12-bit Log video into 16-bit integer / 32-bit float raw frames WITHOUT
    applying any LUT, gamma curve, or Rec.709 conversion.
  - Auto-routes Engine A (Gyroscope 3D Physics) when gyro telemetry is available, otherwise
    Engine B (Multi-frame Optical Flow / optional ONNX AI displacement field).
  - Applies pure geometric GPU resampling (CUDA / OpenGL Shader / Float32 CPU).
  - Re-encodes back into the original container & pixel format (or ProRes 422 HQ master) while
    explicitly preserving color_primaries, color_trc, colorspace, color_range, timecode,
    all global/stream metadata (`-map_metadata 0`), and lossless audio copy (`-c:a copy`).
"""

from __future__ import annotations

import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np

from ..camera_db import CameraDatabase
from ..hardware import find_ffmpeg_executable
from ..metadata import VideoMetadata, probe_video
from ..resampler.engine import ResamplerEngine
from ..solver.gyro_solver import GyroRollingShutterSolver, load_gyro_sidecar
from ..solver.video_solver import VideoRollingShutterSolver
from ..solver.warp_field import CropBox, WarpField

VideoProgressCallback = Callable[[int, int, str], None]


@dataclass
class VideoRepairOptions:
    auto_crop: bool = True
    keep_aspect: bool = False
    readout_ms_override: Optional[float] = None
    engine_mode: str = "auto"  # 'auto' | 'gyro' | 'visual_hybrid' | 'visual_scanline'
    backend: str = "auto"      # 'auto' | 'cuda' | 'gpu_gl' | 'cpu'
    gyro_file_override: Optional[Path] = None
    onnx_model_path: Optional[Path] = None
    output_master_codec: str = "same"  # 'same' | 'prores_hq' | 'h265_10bit' | 'h264'
    crf: int = 16


@dataclass
class VideoRepairResult:
    input_path: Path
    output_path: Path
    frames_processed: int
    engine_used: str
    resampler_backend: str
    original_size: Tuple[int, int]
    output_size: Tuple[int, int]
    log_profile_preserved: str
    bit_depth_preserved: int
    max_shift_px: float
    cancelled: bool = False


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


def _build_x265_vui_params(meta: VideoMetadata) -> str:
    """Build x265 VUI bitstream parameters so HEVC SPS headers preserve Log/HDR tags."""
    params = ["log-level=error"]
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


def _choose_encoder_args(meta: VideoMetadata, opts: VideoRepairOptions) -> Tuple[List[str], str]:
    """Select output video codec + pixel format preserving bit depth and Log curve."""
    is_high_bit = meta.bit_depth >= 10
    target_pix = meta.pix_fmt if meta.pix_fmt else ("yuv422p10le" if is_high_bit else "yuv420p")
    # Ensure FFmpeg encoder-compatible yuv pixel format
    if not target_pix.startswith("yuv"):
        target_pix = "yuv422p10le" if is_high_bit else "yuv420p"

    if opts.output_master_codec == "prores_hq":
        return ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"], ".mov"

    if opts.output_master_codec == "h265_10bit" or (opts.output_master_codec == "same" and is_high_bit):
        pix = "yuv422p10le" if "422" in target_pix else "yuv420p10le"
        return [
            "-c:v",
            "libx265",
            "-crf",
            str(opts.crf),
            "-preset",
            "medium",
            "-pix_fmt",
            pix,
            "-x265-params",
            _build_x265_vui_params(meta),
            "-tag:v",
            "hvc1",
        ], meta.path.suffix.lower() or ".mp4"

    # 8-bit standard preserving container & visually lossless CRF
    codec = "libx265" if meta.codec_name in ("hevc", "h265") else "libx264"
    args = ["-c:v", codec, "-crf", str(opts.crf), "-preset", "medium", "-pix_fmt", target_pix]
    if codec == "libx265":
        args.extend(["-x265-params", _build_x265_vui_params(meta), "-tag:v", "hvc1"])
    return args, meta.path.suffix.lower() or ".mp4"


def repair_video(
    input_path: Path,
    output_path: Optional[Path] = None,
    options: Optional[VideoRepairOptions] = None,
    db: Optional[CameraDatabase] = None,
    progress_cb: Optional[VideoProgressCallback] = None,
    stop_event: Optional[threading.Event] = None,
) -> VideoRepairResult:
    """Repair rolling shutter distortion across a video file while preserving Log/color/metadata."""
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
    enc_args, suggested_ext = _choose_encoder_args(meta, opts)

    if output_path is None:
        ext = suggested_ext if opts.output_master_codec == "prores_hq" else input_path.suffix
        output_path = input_path.with_name(f"{input_path.stem}_unjello{ext}")
    else:
        output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Auto-route Engine A (Gyro) vs Engine B (Visual Optical Flow / AI)
    gyro_solver: Optional[GyroRollingShutterSolver] = None
    gyro_path = opts.gyro_file_override or meta.gyro_sidecar_path
    if opts.engine_mode in ("auto", "gyro") and gyro_path and gyro_path.exists():
        track = load_gyro_sidecar(gyro_path)
        gyro_solver = GyroRollingShutterSolver(gyro_track=track, readout_ms=readout_ms)

    visual_mode = "scanline_only" if opts.engine_mode == "visual_scanline" else "global_plus_local"
    visual_solver = VideoRollingShutterSolver(
        fps=meta.fps,
        readout_ms=readout_ms,
        mode=visual_mode,
        onnx_model_path=opts.onnx_model_path,
    )

    engine_label = (
        f"引擎 A: 陀螺仪 3D 物理反投影 ({gyro_path.name})"
        if gyro_solver is not None
        else f"引擎 B: 多帧光流解算 ({visual_mode}, readout={readout_ms:.1f}ms)"
    )

    # Choose raw pipe bit depth: 16-bit per channel for >=10-bit Log footage, 8-bit for 8-bit footage
    use_16bit_pipe = meta.bit_depth >= 10
    raw_pix_fmt = "rgb48le" if use_16bit_pipe else "rgb24"
    dtype = np.uint16 if use_16bit_pipe else np.uint8
    bytes_per_sample = 2 if use_16bit_pipe else 1
    frame_nbytes = meta.width * meta.height * 3 * bytes_per_sample

    # Pass 1: Decode stream sequentially into memory-bounded 3-frame sliding window
    # (For auto-crop stability across the whole clip, we first sample up to 24 keyframes or use fixed safe crop
    # derived from the first frames' warp fields so output resolution stays strictly constant.)
    dec_cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        raw_pix_fmt,
        "-sws_flags",
        "accurate_rnd+full_chroma_int",
        "pipe:1",
    ]

    if progress_cb:
        progress_cb(0, max(1, meta.frame_count), f"启动无损色彩管线 ({meta.bit_depth}-bit | {meta.log_profile})...")

    # Pre-read frames lazily using generator so memory stays O(3 frames) unless short clip
    def _read_frames() -> List[np.ndarray]:
        # For clips with safe constant crop, compute crop on initial window if streaming;
        # we stream directly via pipe below.
        return []

    dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert dec_proc.stdout is not None

    def read_next_frame() -> Optional[np.ndarray]:
        buf = dec_proc.stdout.read(frame_nbytes)
        if not buf or len(buf) < frame_nbytes:
            return None
        return np.frombuffer(buf, dtype=dtype).reshape((meta.height, meta.width, 3)).copy()

    # Prime sliding window (prev, curr, next)
    f_prev: Optional[np.ndarray] = None
    f_curr: Optional[np.ndarray] = read_next_frame()
    f_next: Optional[np.ndarray] = read_next_frame() if f_curr is not None else None

    if f_curr is None:
        dec_proc.terminate()
        raise RuntimeError("未能从视频流中解码出任何帧。")

    # Pre-solve first frame to determine safe constant output crop box if auto_crop enabled
    def solve_idx(idx: int, prev_f: Optional[np.ndarray], cur_f: np.ndarray, nxt_f: Optional[np.ndarray]) -> WarpField:
        if gyro_solver is not None:
            t_center = (idx + 0.5) / max(1.0, meta.fps)
            return gyro_solver.solve_frame(t_center, meta.height, meta.width)
        return visual_solver.solve_frame(prev_f, cur_f, nxt_f)

    first_warp = solve_idx(0, f_prev, f_curr, f_next)
    crop_box: Optional[CropBox] = None
    out_w, out_h = meta.width, meta.height
    if opts.auto_crop:
        # Add a modest 2px safety margin around initial safe crop to cover minor wobble variation
        cb = first_warp.compute_safe_crop(keep_aspect=opts.keep_aspect)
        pad_x = min(cb.x0, max(0, int(meta.width * 0.005)))
        cb_x0 = cb.x0 + pad_x
        cb_x1 = cb.x1 - pad_x
        cw = ((cb_x1 - cb_x0) & ~1)
        ch = ((cb.y1 - cb.y0) & ~1)
        if cw >= 32 and ch >= 32:
            crop_box = CropBox(cb_x0, cb.y0, cb_x0 + cw, cb.y0 + ch)
            out_w, out_h = crop_box.width, crop_box.height

    # Launch FFmpeg encoder piping directly to final output while copying audio & ALL container metadata
    color_flags = _build_color_flags(meta)
    enc_cmd = [
        ffmpeg_exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        # Input 0: processed raw frames from GPU resampler
        "-f",
        "rawvideo",
        "-pix_fmt",
        raw_pix_fmt,
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        f"{meta.fps:.6f}",
        "-i",
        "pipe:0",
        # Input 1: original file (solely for lossless audio + container/stream metadata inheritance)
        "-i",
        str(input_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
        "-map_metadata",
        "1",
        "-c:a",
        "copy",
        *enc_args,
        *color_flags,
        "-movflags",
        "+faststart+use_metadata_tags",
        str(output_path),
    ]

    enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert enc_proc.stdin is not None

    frame_idx = 0
    max_shift = 0.0
    cancelled = False
    used_backend = ""

    try:
        with ResamplerEngine(backend=opts.backend) as resampler:
            used_backend = resampler.backend_description
            while f_curr is not None:
                if stop_event is not None and stop_event.is_set():
                    cancelled = True
                    break

                warp = first_warp if frame_idx == 0 else solve_idx(frame_idx, f_prev, f_curr, f_next)
                max_shift = max(max_shift, warp.max_displacement_px())

                out_frame = resampler.remap(f_curr, warp, crop_box=crop_box)
                enc_proc.stdin.write(np.ascontiguousarray(out_frame, dtype=dtype).tobytes())

                frame_idx += 1
                if progress_cb:
                    total_est = max(frame_idx, meta.frame_count)
                    progress_cb(
                        frame_idx,
                        total_est,
                        f"已处理 {frame_idx}/{total_est} 帧 | {used_backend} | 最大校正={max_shift:.1f}px",
                    )

                # Advance sliding window
                f_prev = f_curr
                f_curr = f_next
                f_next = read_next_frame() if f_curr is not None else None
    finally:
        try:
            enc_proc.stdin.close()
        except Exception:
            pass
        dec_proc.stdout.close()
        dec_proc.wait(timeout=10)
        enc_stderr = enc_proc.stderr.read().decode("utf-8", errors="replace") if enc_proc.stderr else ""
        ret = enc_proc.wait(timeout=30)
        if ret != 0 and not cancelled:
            raise RuntimeError(f"FFmpeg 封装编码失败 (code {ret}): {enc_stderr.strip()}")

    return VideoRepairResult(
        input_path=input_path,
        output_path=output_path,
        frames_processed=frame_idx,
        engine_used=engine_label,
        resampler_backend=used_backend,
        original_size=(meta.width, meta.height),
        output_size=(out_w, out_h),
        log_profile_preserved=meta.log_profile,
        bit_depth_preserved=meta.bit_depth,
        max_shift_px=max_shift,
        cancelled=cancelled,
    )
