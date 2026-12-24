"""End-to-end physical synthetic rolling shutter verification suite.

Tests:
  1. GPU ModernGL 32-bit float shader resampler accuracy & HDR/Log dynamic range preservation
  2. Single-photo automatic rolling shutter geometric unskew + EXIF metadata preservation
  3. Burst multi-frame photo repair + Spec-compliant 16-bit Linear DNG output validation
  4. Video Engine A (Gyro 3D Physics) & Engine B (Multi-Frame Optical Flow) + Log color tag preservation
  5. Classic Native Windows GUI initialization smoke test
"""

from __future__ import annotations

import csv
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unjello.hardware import find_ffmpeg_executable
from unjello.metadata import probe_photo, probe_video
from unjello.pipeline.dng_writer import write_linear_dng
from unjello.pipeline.photo_pipe import PhotoRepairOptions, repair_photo
from unjello.pipeline.video_pipe import VideoRepairOptions, repair_video
from unjello.resampler.engine import ResamplerEngine
from unjello.solver.warp_field import WarpField


def _render_vertical_scene(w: int, h: int, shift_x: float = 0.0, shear_per_row: float = 0.0) -> np.ndarray:
    """Synthesize a crisp architectural scene with high-contrast vertical pillars & checkerboard texture."""
    img = np.full((h, w, 3), (220, 225, 232), dtype=np.uint8)
    cy = (h - 1) * 0.5
    yy = np.arange(h, dtype=np.float32)

    # Draw 6 crisp vertical pillars shifted by `shift_x + shear_per_row * (y - cy)`
    pillar_xs = [int(w * f) for f in (0.14, 0.28, 0.42, 0.58, 0.72, 0.86)]
    colors = [(30, 45, 70), (50, 80, 120), (40, 40, 40), (65, 50, 45), (30, 70, 65), (45, 45, 80)]
    for y in range(h):
        dx = shift_x + shear_per_row * (y - cy)
        for px, col in zip(pillar_xs, colors):
            x_left = int(round(px + dx - 8))
            x_right = int(round(px + dx + 8))
            if x_right > 0 and x_left < w:
                img[y, max(0, x_left) : min(w, x_right)] = col
        # Add subtle horizontal cornice bands so optical flow has 2D texture
        if (y % 48) < 4:
            img[y, :] = (img[y, :].astype(np.int32) * 3 // 4).astype(np.uint8)
    return img


def _measure_median_vertical_tilt_deg(img_rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines, _, _, _ = lsd.detect(gray)
    assert lines is not None and len(lines) > 0
    angles = []
    for seg in lines.reshape(-1, 4):
        dx = float(seg[2] - seg[0])
        dy = float(seg[3] - seg[1])
        if math.hypot(dx, dy) < img_rgb.shape[0] * 0.15 or abs(dy) < 1e-3:
            continue
        if dy < 0:
            dx, dy = -dx, -dy
        ang = math.degrees(math.atan2(dx, dy))
        if abs(ang) < 25.0:
            angles.append(ang)
    assert angles, "No vertical pillars detected"
    return float(np.median(angles))


def test_gpu_shader_float32_precision() -> None:
    h, w = 240, 320
    # Include HDR/linear values > 1.0 to verify ZERO clipping or tone mapping!
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    src = np.stack(
        [
            0.2 + 2.5 * np.sin(xx * 0.04) ** 2,
            0.5 + 1.8 * np.cos(yy * 0.05) ** 2,
            0.1 + 3.0 * ((xx + yy) / (w + h)),
        ],
        axis=-1,
    ).astype(np.float32)
    warp = WarpField.from_scanline_shear(h, w, shear_x_per_row=0.08)

    with ResamplerEngine(backend="gpu_gl") as gpu_eng, ResamplerEngine(backend="cpu") as cpu_eng:
        assert gpu_eng.active_backend == "gpu_gl", f"Expected gpu_gl, got {gpu_eng.active_backend}"
        out_gpu = gpu_eng.remap(src, warp)
        out_cpu = cpu_eng.remap(src, warp)

        # Interior comparison (avoid 2px border differences between Catmull-Rom vs Lanczos4)
        diff = np.abs(out_gpu[8:-8, 24:-24] - out_cpu[8:-8, 24:-24])
        mean_err = float(np.mean(diff))
        assert mean_err < 1e-2, f"GPU vs CPU float32 divergence too high: {mean_err}"
        assert float(np.max(out_gpu)) > 2.5, "HDR/linear values > 1.0 must NOT be clamped!"
        print(
            f"[PASS] GPU Shader Float32 Precision ({gpu_eng.backend_description}) | "
            f"mean_err={mean_err:.5f} | max_hdr={np.max(out_gpu):.2f}"
        )


def test_single_photo_unskew_and_exif() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        skew_slope = math.tan(math.radians(9.5))  # 9.5 deg rolling shutter tilt
        rs_img = _render_vertical_scene(640, 480, shear_per_row=skew_slope)

        src_path = tmp_dir / "skewed_building.jpg"
        pil_img = Image.fromarray(rs_img)
        exif = pil_img.getexif()
        exif[271] = "SONY"
        exif[272] = "ILCE-7M4"
        exif[306] = "2026:12:24 22:30:00"
        pil_img.save(src_path, format="JPEG", quality=98, exif=exif.tobytes())

        before_deg = _measure_median_vertical_tilt_deg(rs_img)
        res = repair_photo(src_path, options=PhotoRepairOptions(auto_crop=True, backend="auto"))
        assert res.output_path.exists()
        assert res.output_path.suffix.lower() == ".jpg"

        repaired_arr = np.array(Image.open(res.output_path).convert("RGB"))
        after_deg = _measure_median_vertical_tilt_deg(repaired_arr)
        assert abs(after_deg) < 1.0, f"Expected < 1.0 deg after repair, got {after_deg:.2f} deg"

        out_meta = probe_photo(res.output_path)
        assert "ILCE-7M4" in out_meta.camera_model, f"EXIF Model lost! got: {out_meta.camera_model}"
        print(
            f"[PASS] Single Photo Repair | tilt {before_deg:+.2f}° -> {after_deg:+.2f}° | "
            f"EXIF Model={out_meta.camera_model} preserved | Backend={res.resampler_backend}"
        )


def test_burst_photo_and_linear_dng() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        # Simulate horizontal camera pan at 400 px/sec with 60ms silent shutter readout, 100ms burst gap
        # RS shift across height H=480: total shift = v * T_readout = 400 * 0.06 = 24 px -> slope = 24/480 = 0.05
        v_px_per_sec = 400.0
        readout_ms = 60.0
        dt_burst = 0.1
        slope = (v_px_per_sec * (readout_ms / 1000.0)) / 480.0

        img0 = _render_vertical_scene(640, 480, shift_x=0.0, shear_per_row=slope)
        img1 = _render_vertical_scene(640, 480, shift_x=v_px_per_sec * dt_burst, shear_per_row=slope)

        p0 = tmp_dir / "burst_001.png"
        p1 = tmp_dir / "burst_002.png"
        Image.fromarray(img0).save(p0)
        Image.fromarray(img1).save(p1)

        before_deg = _measure_median_vertical_tilt_deg(img0)
        res = repair_photo(
            p0,
            options=PhotoRepairOptions(
                readout_ms_override=readout_ms,
                burst_neighbor_path=p1,
                burst_delta_t_sec=dt_burst,
                burst_mode="scanline_only",
            ),
        )
        repaired_arr = np.array(Image.open(res.output_path).convert("RGB"))
        after_deg = _measure_median_vertical_tilt_deg(repaired_arr)
        assert abs(after_deg) < abs(before_deg) * 0.35, f"Burst unskew failed: {before_deg:.2f} -> {after_deg:.2f}"

        # Verify Spec-Compliant 16-bit Linear DNG writer
        dng_path = tmp_dir / "linear_raw_out.dng"
        rgb16 = (repaired_arr.astype(np.uint16) * 257)
        write_linear_dng(dng_path, rgb16, camera_make="Sony", camera_model="ILCE-7M4")
        raw_bytes = dng_path.read_bytes()
        assert raw_bytes[:4] == b"II\x2a\x00", "Invalid TIFF/DNG little-endian header"
        # Check DNGVersion tag (50706 = 0xC612) and Photometric LinearRaw (34892 = 0x884C) exist in IFD
        assert struct.pack("<H", 50706) in raw_bytes[:1024], "Missing DNGVersion tag 50706"
        assert struct.pack("<H", 34892) in raw_bytes[:1024], "Missing LinearRaw Photometric tag 34892"
        print(
            f"[PASS] Burst Photo ({before_deg:+.2f}° -> {after_deg:+.2f}°) & "
            f"16-bit Linear DNG Writer ({dng_path.stat().st_size // 1024} KB)"
        )


def test_video_gyro_and_visual_log_preservation() -> None:
    ffmpeg_exe = find_ffmpeg_executable()
    assert ffmpeg_exe is not None

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        w, h, fps, n_frames = 384, 256, 25.0, 12
        readout_ms = 24.0  # duty cycle = 24ms / 40ms = 0.60
        vx_per_frame = 20.0  # pan speed in px/frame
        # Rolling shutter shear slope = (vx_per_frame * duty_cycle) / h
        slope = (vx_per_frame * (readout_ms / (1000.0 / fps))) / float(h)

        # Write synthetic 10-bit Log-tagged MP4 (bt2020 + arib-std-b67 HLG/Log metadata)
        src_vid = tmp_dir / "synthetic_log10bit.mp4"
        cmd = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-c:v",
            "libx265",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p10le",
            "-color_primaries",
            "bt2020",
            "-color_trc",
            "arib-std-b67",
            "-colorspace",
            "bt2020nc",
            "-x265-params",
            "log-level=error:colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc",
            "-tag:v",
            "hvc1",
            str(src_vid),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        for idx in range(n_frames):
            fr = _render_vertical_scene(w, h, shift_x=idx * vx_per_frame, shear_per_row=slope)
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        assert proc.wait(timeout=30) == 0

        # Test Engine B (Visual Multi-Frame Optical Flow) without gyro
        out_visual = tmp_dir / "repaired_visual.mp4"
        res_vis = repair_video(
            src_vid,
            output_path=out_visual,
            options=VideoRepairOptions(
                readout_ms_override=readout_ms,
                engine_mode="visual_scanline",
                backend="auto",
            ),
        )
        assert out_visual.exists()
        assert res_vis.frames_processed == n_frames
        out_meta = probe_video(out_visual)
        assert out_meta.bit_depth == 10, f"10-bit depth lost! got {out_meta.bit_depth}-bit"
        assert "bt2020" in out_meta.color_primaries.lower(), f"Color primaries lost: {out_meta.color_primaries}"
        assert "arib-std-b67" in out_meta.color_transfer.lower(), f"Transfer curve lost: {out_meta.color_transfer}"

        # Test Engine A (Gyroscope Sidecar 3D Unwarp)
        gyro_csv = tmp_dir / "synthetic_log10bit.gyro.csv"
        # Angular yaw velocity matching vx_per_frame = 20 px/frame at focal length f ~ 0.98*w
        omega_y = (vx_per_frame * fps) / (w * 0.98)
        with open(gyro_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["t", "gx", "gy", "gz"])
            for k in range(100):
                writer.writerow([f"{k * 0.01:.4f}", "0.0", f"{omega_y:.6f}", "0.0"])

        out_gyro = tmp_dir / "repaired_gyro.mp4"
        res_gyro = repair_video(
            src_vid,
            output_path=out_gyro,
            options=VideoRepairOptions(
                readout_ms_override=readout_ms,
                engine_mode="auto",  # Must auto-detect sidecar gyro and pick Engine A!
                backend="auto",
            ),
        )
        assert "引擎 A" in res_gyro.engine_used, f"Expected Auto-Route Engine A, got {res_gyro.engine_used}"
        assert out_gyro.exists()
        print(
            f"[PASS] Video 10-bit Log Pipeline | Engine B ({res_vis.resampler_backend}) & "
            f"Engine A Auto-Gyro | Preserved: {out_meta.bit_depth}-bit {out_meta.color_primaries}/{out_meta.color_transfer}"
        )


def test_gui_smoke() -> None:
    from unjello.gui.app import UnJelloApp

    app = UnJelloApp()
    app.withdraw()
    app.update()
    app.destroy()
    print("[PASS] Classic Windows Native GUI smoke test passed cleanly")


if __name__ == "__main__":
    test_gpu_shader_float32_precision()
    test_single_photo_unskew_and_exif()
    test_burst_photo_and_linear_dng()
    test_video_gyro_and_visual_log_preservation()
    test_gui_smoke()
