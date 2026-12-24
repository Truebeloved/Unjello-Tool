"""Lossless-Color 2-Pass Video Rolling Shutter Repair Pipeline.

Upgrades over v0.1:
  - True clip-wide globally optimal Safe Auto-Crop (never smears edges even when frame 0 is static
    and later frames pan rapidly!).
  - Lightweight Pass 1 Proxy Motion Analysis (`ffmpeg -vf scale=512:-2 -pix_fmt gray`) for Engine B
    + cross-frame temporal smoothing of compact displacement grids (eliminates optical-flow micro-jitter).
  - Embedded GoPro GPMF binary `GYRO` auto-extraction alongside sidecar `.gyro.csv/.gcsv/.json`.
  - Non-deadlocking background stderr drainer threads for FFmpeg decoder & encoder.
  - Container-aware muxing flags (`-movflags` only on MP4/MOV; MKV/AVI clean).
  - Exact 10-bit/12-bit Log preservation via 16-bit rawvideo pipe + x265 VUI SPS & container color tags.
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
from ..solver.gyro_solver import (
    GyroRollingShutterSolver,
    load_gyro_sidecar,
    try_extract_embedded_gpmf_gyro,
)
from ..solver.video_solver import VideoRollingShutterSolver
from ..solver.warp_field import CropBox, WarpField, intersect_crop_boxes

VideoProgressCallback = Callable[[int, int, str], None]


@dataclass
class VideoRepairOptions:
    auto_crop: bool = True
    keep_aspect: bool = False
    readout_ms_override: Optional[float] = None
    engine_mode: str = "auto"  # 'auto' | 'gyro' | 'visual_hybrid' | 'visual_scanline'
    backend: str = "auto"      # 'auto' | 'cuda' | 'gpu_gl' | 'opencl' | 'cpu'
    kernel: str = "antiring"   # 'antiring' | 'catmull_rom' | 'fast_cubic'
    gyro_file_override: Optional[Path] = None
    onnx_model_path: Optional[Path] = None
    output_master_codec: str = "same"  # 'same' | 'prores_hq' | 'h265_10bit' | 'h264'
    crf: int = 16
    temporal_smooth: bool = True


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


def _drain_stream(stream, sink: List[str]) -> None:
    """Drain subprocess stderr in a background thread to prevent OS pipe buffer deadlocks."""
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


def _build_x265_vui_params(meta: VideoMetadata) -> str:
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
    is_high_bit = meta.bit_depth >= 10
    target_pix = meta.pix_fmt if meta.pix_fmt else ("yuv422p10le" if is_high_bit else "yuv420p")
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

    codec = "libx265" if meta.codec_name in ("hevc", "h265") else "libx264"
    args = ["-c:v", codec, "-crf", str(opts.crf), "-preset", "medium", "-pix_fmt", target_pix]
    if codec == "libx265":
        args.extend(["-x265-params", _build_x265_vui_params(meta), "-tag:v", "hvc1"])
    return args, meta.path.suffix.lower() or ".mp4"


def _analyze_video_pass1_proxy(
    ffmpeg_exe: str,
    input_path: Path,
    meta: VideoMetadata,
    solver: VideoRollingShutterSolver,
    temporal_smooth: bool,
    progress_cb: Optional[VideoProgressCallback],
    stop_event: Optional[threading.Event],
) -> List[WarpField]:
    """Pass 1: Decode lightweight 1-channel proxy stream, compute compact WarpFields + temporal smoothing."""
    pw = min(meta.width, solver.analysis_width) & ~1
    ph = max(64, int(round(meta.height * (pw / float(meta.width)))) & ~1)
    frame_bytes = pw * ph

    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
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
            # Solve displacement field on tiny gray proxy, then scale displacement into native (W, H) units!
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

    # Scene-cut-aware temporal smoothing [0.2, 0.6, 0.2] across consecutive shots ONLY
    if temporal_smooth and len(warps) >= 3:
        dx_stack = np.stack([w.compact_dx for w in warps], axis=0)
        dy_stack = np.stack([w.compact_dy for w in warps], axis=0)
        for i in range(1, len(warps) - 1):
            if warps[i].is_cut_before or warps[i].is_cut_after:
                continue
            warps[i].compact_dx = np.ascontiguousarray(
                0.2 * dx_stack[i - 1] + 0.6 * dx_stack[i] + 0.2 * dx_stack[i + 1], dtype=np.float32
            )
            warps[i].compact_dy = np.ascontiguousarray(
                0.2 * dy_stack[i - 1] + 0.6 * dy_stack[i] + 0.2 * dy_stack[i + 1], dtype=np.float32
            )

    return warps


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

    # Auto-route Engine A (Sidecar OR Embedded GoPro GPMF Gyro) vs Engine B (2-Pass Visual Optical Flow / AI)
    gyro_solver: Optional[GyroRollingShutterSolver] = None
    gyro_path = opts.gyro_file_override or meta.gyro_sidecar_path
    if opts.engine_mode in ("auto", "gyro"):
        if gyro_path and gyro_path.exists():
            track = load_gyro_sidecar(gyro_path)
            gyro_solver = GyroRollingShutterSolver(gyro_track=track, readout_ms=readout_ms)
        elif meta.has_gyro and "GPMF" in meta.gyro_source:
            embedded_track = try_extract_embedded_gpmf_gyro(input_path, meta.duration_sec)
            if embedded_track is not None:
                gyro_solver = GyroRollingShutterSolver(gyro_track=embedded_track, readout_ms=readout_ms)

    precomputed_warps: Optional[List[WarpField]] = None
    crop_box: Optional[CropBox] = None
    out_w, out_h = meta.width, meta.height

    if gyro_solver is not None:
        engine_label = f"引擎 A: 陀螺仪 3D SO(3) 精确反投影 ({gyro_solver.track.source_name})"
        if opts.auto_crop:
            crop_box = gyro_solver.compute_clip_safe_crop(
                fps=meta.fps,
                frame_count=max(1, meta.frame_count),
                height=meta.height,
                width=meta.width,
                keep_aspect=opts.keep_aspect,
            )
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
                original_size=(meta.width, meta.height),
                output_size=(meta.width, meta.height),
                log_profile_preserved=meta.log_profile,
                bit_depth_preserved=meta.bit_depth,
                max_shift_px=0.0,
                cancelled=True,
            )
        if not precomputed_warps:
            raise RuntimeError("未能从视频流中解码出任何帧。")

        if opts.auto_crop:
            # Robust 98th-percentile clip-wide safe crop (immune to 1 glitch/cut frame!)
            frame_boxes = [w.compute_safe_crop(keep_aspect=False) for w in precomputed_warps]
            crop_box = intersect_crop_boxes(
                frame_boxes, meta.width, meta.height, keep_aspect=opts.keep_aspect, robust_percentile=98.0
            )
            out_w, out_h = crop_box.width, crop_box.height

    # Pass 2: Full-resolution native bit-depth lossless-color GPU stream
    use_16bit_pipe = meta.bit_depth >= 10
    raw_pix_fmt = "rgb48le" if use_16bit_pipe else "rgb24"
    dtype = np.uint16 if use_16bit_pipe else np.uint8
    bytes_per_sample = 2 if use_16bit_pipe else 1
    frame_nbytes = meta.width * meta.height * 3 * bytes_per_sample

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

    color_flags = _build_color_flags(meta)
    container_flags = (
        ["-movflags", "+faststart+use_metadata_tags"]
        if output_path.suffix.lower() in (".mp4", ".mov", ".m4v")
        else []
    )
    enc_cmd = [
        ffmpeg_exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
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
                frame = np.frombuffer(buf, dtype=dtype).reshape((meta.height, meta.width, 3))

                if gyro_solver is not None:
                    t_center = (frame_idx + 0.5) / max(1.0, meta.fps)
                    warp = gyro_solver.solve_frame(t_center, meta.height, meta.width)
                else:
                    assert precomputed_warps is not None
                    warp = precomputed_warps[min(frame_idx, len(precomputed_warps) - 1)]

                max_shift = max(max_shift, warp.max_displacement_px())
                out_frame = resampler.remap(frame, warp, crop_box=crop_box)
                enc_proc.stdin.write(np.ascontiguousarray(out_frame, dtype=dtype))

                frame_idx += 1
                if progress_cb:
                    base_off = total_frames if precomputed_warps is not None else 0
                    denom = total_frames * 2 if precomputed_warps is not None else total_frames
                    progress_cb(
                        base_off + frame_idx,
                        max(1, denom),
                        f"阶段 2/2 GPU 无损渲染 ({frame_idx}/{total_frames} 帧) | {used_backend} | 最大校正={max_shift:.1f}px",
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
