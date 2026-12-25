"""Comprehensive Multi-Scenario Physical Simulation & Stress Benchmark Suite for UnJello.

Quantitatively verifies BOTH accuracy (straightness & curvature residual) AND GPU throughput across:
  1. GPU Shader precision (uint8, uint16, HDR float32) + 4K GPU vs CPU benchmark on host GPU
  2. Engine A (Gyro 3D SO(3) SLERP): Exact pinhole simulation of pan + 15Hz high-frequency sinusoidal jello wobble
  3. Engine B (2-Pass 2nd-Order Multi-Frame Optical Flow): Static-start -> rapid-pan + wobble + 10-bit Log preservation
  4. Engine C (Single-Photo Keystone-Immune IRLS):
       4a. Normal wide-angle upward-tilted building (0 RS skew -> must NOT falsely skew!)
       4b. Wide-angle building + 9.0 deg RS skew -> isolates & removes ONLY the 9.0 deg RS skew!
       4c. Curved / bent pole straightened via 2-segment interactive reference guide-lines
       4d. EXIF Orientation=6 portrait photo + EXIF Model preservation
  5. Engine C (3-Frame Accelerating Burst Photo) + Spec-Compliant 16-bit Linear DNG 1.4 Writer
  6. Windows Per-Monitor HiDPI Native GUI Verification
"""

from __future__ import annotations

import csv
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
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
from unjello.solver.gyro_solver import GyroRollingShutterSolver, GyroTrack, _parse_gpmf_orin, _quat_to_matrix, _rotvec_to_quat
from unjello.solver.photo_solver import PhotoRollingShutterSolver
from unjello.solver.warp_field import WarpField


def _render_vertical_scene(
    w: int,
    h: int,
    shift_x_fn=None,
    keystone_k: float = 0.0,
) -> np.ndarray:
    """Synthesize a crisp architectural scene with high-contrast vertical pillars & texture.

    Args:
        shift_x_fn: callable(y) -> horizontal pixel offset at scanline y.
        keystone_k: wide-angle perspective convergence slope at left/right edges (x_norm = +/-1).
    """
    img = np.full((h, w, 3), (222, 226, 234), dtype=np.uint8)
    cy = (h - 1) * 0.5
    cx = (w - 1) * 0.5
    pillar_fracs = (0.14, 0.27, 0.40, 0.60, 0.73, 0.86)
    colors = [(28, 42, 68), (48, 78, 118), (38, 38, 42), (66, 48, 44), (28, 72, 64), (44, 44, 82)]

    for y in range(h):
        dy = y - cy
        base_shift = float(shift_x_fn(y)) if shift_x_fn is not None else 0.0
        for pf, col in zip(pillar_fracs, colors):
            px0 = w * pf
            x_norm = (px0 - cx) / max(1.0, cx)
            # Perspective keystone leans symmetric left/right walls inward/outward
            x_center = px0 + base_shift + (keystone_k * x_norm) * dy
            x_l = int(round(x_center - max(4, w * 0.014)))
            x_r = int(round(x_center + max(4, w * 0.014)))
            if x_r > 0 and x_l < w:
                img[y, max(0, x_l) : min(w, x_r)] = col
        if (y % max(20, h // 10)) < 3:
            img[y, :] = (img[y, :].astype(np.int32) * 3 // 4).astype(np.uint8)
    return img


def _measure_median_vertical_tilt_deg(img_rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines, _, _, _ = lsd.detect(gray)
    assert lines is not None and len(lines) > 0, "LSD detected no lines"
    angles = []
    for seg in lines.reshape(-1, 4):
        dx = float(seg[2] - seg[0])
        dy = float(seg[3] - seg[1])
        if math.hypot(dx, dy) < img_rgb.shape[0] * 0.14 or abs(dy) < 1e-3:
            continue
        if dy < 0:
            dx, dy = -dx, -dy
        ang = math.degrees(math.atan2(dx, dy))
        if abs(ang) < 28.0:
            angles.append(ang)
    assert angles, "No near-vertical pillars found"
    return float(np.median(angles))


def _measure_pillar_waviness_px(img_rgb: np.ndarray) -> float:
    """Measure peak-to-peak horizontal straightness deviation of dark pillars across image height."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    # Track centroid of the central-most dark pillar row-by-row inside [y=12%..88%]
    y0, y1 = int(h * 0.12), int(h * 0.88)
    mid_row = gray[h // 2, :]
    dark = np.where(mid_row < 110)[0]
    assert len(dark) > 0, "No dark pillar found at mid row"
    # Pick pillar closest to horizontal center
    splits = np.where(np.diff(dark) > 3)[0] + 1
    runs = np.split(dark, splits)
    best_run = min(runs, key=lambda r: abs(float(np.mean(r)) - w * 0.5))
    cx_track = float(np.mean(best_run))

    xs = []
    for y in range(y0, y1):
        lo = max(0, int(cx_track - 28))
        hi = min(w, int(cx_track + 28))
        seg = gray[y, lo:hi]
        idx = np.where(seg < 120)[0]
        if len(idx) >= 3:
            cx_track = lo + float(np.mean(idx))
            xs.append(cx_track)
    assert len(xs) > 10, "Failed to track pillar vertically"
    return float(np.max(xs) - np.min(xs))


def _read_video_frames_rgb(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def test_1_gpu_precision_and_4k_benchmark() -> None:
    h, w = 240, 320
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    src_hdr = np.stack(
        [
            0.2 + 2.5 * np.sin(xx * 0.04) ** 2,
            0.5 + 1.8 * np.cos(yy * 0.05) ** 2,
            0.1 + 3.0 * ((xx + yy) / (w + h)),
        ],
        axis=-1,
    ).astype(np.float32)
    src_u16 = np.clip(src_hdr * 18000.0, 0, 65535).astype(np.uint16)
    src_u8 = (src_u16 >> 8).astype(np.uint8)
    warp = WarpField.from_scanline_shear(h, w, shear_x_per_row=0.08)
    crop = warp.compute_safe_crop()

    with ResamplerEngine(backend="gpu_gl") as gpu_eng, ResamplerEngine(backend="cpu") as cpu_eng:
        if gpu_eng.active_backend != "gpu_gl":
            if os.environ.get("CI"):
                print(f"[SKIP 1] Headless CI has no hardware OpenGL (active={gpu_eng.active_backend})")
                return
            raise AssertionError(f"Expected gpu_gl on local hardware, got {gpu_eng.active_backend}")
        # HDR float32 precision + unclamped HDR check
        g_f32 = gpu_eng.remap(src_hdr, warp, crop_box=crop)
        c_f32 = cpu_eng.remap(src_hdr, warp, crop_box=crop)
        err_f32 = float(np.mean(np.abs(g_f32[4:-4, 4:-4] - c_f32[4:-4, 4:-4])))
        assert err_f32 < 1e-2 and float(np.max(g_f32)) > 2.4

        # uint16 (10/12-bit Log & 16-bit Linear RAW) precision check
        g_u16 = gpu_eng.remap(src_u16, warp, crop_box=crop)
        c_u16 = cpu_eng.remap(src_u16, warp, crop_box=crop)
        err_u16 = float(np.mean(np.abs(g_u16.astype(np.float32) - c_u16.astype(np.float32))))
        assert g_u16.dtype == np.uint16 and err_u16 < 35.0, f"uint16 err too high: {err_u16}"

        # uint8 native RGBA8 fast-path check
        g_u8 = gpu_eng.remap(src_u8, warp, crop_box=crop)
        c_u8 = cpu_eng.remap(src_u8, warp, crop_box=crop)
        err_u8 = float(np.mean(np.abs(g_u8.astype(np.float32) - c_u8.astype(np.float32))))
        assert g_u8.dtype == np.uint8 and err_u8 < 1.2, f"uint8 err too high: {err_u8}"

        # 4K UHD throughput benchmark (3840x2160 uint8 compact grid + GPU crop)
        img_4k = np.random.randint(0, 255, (2160, 3840, 3), dtype=np.uint8)
        warp_4k = WarpField.from_scanline_shear(2160, 3840, shear_x_per_row=0.04)
        crop_4k = warp_4k.compute_safe_crop()

        _ = gpu_eng.remap(img_4k, warp_4k, crop_box=crop_4k)  # warmup
        t0 = time.perf_counter()
        for _ in range(5):
            _ = gpu_eng.remap(img_4k, warp_4k, crop_box=crop_4k)
        ms_gpu = (time.perf_counter() - t0) * 1000.0 / 5.0

        _ = cpu_eng.remap(img_4k, warp_4k, crop_box=crop_4k)
        t1 = time.perf_counter()
        for _ in range(2):
            _ = cpu_eng.remap(img_4k, warp_4k, crop_box=crop_4k)
        ms_cpu = (time.perf_counter() - t1) * 1000.0 / 2.0

        print(
            f"[PASS 1] GPU Precision & 4K Bench ({gpu_eng.backend_description}) | "
            f"f32_err={err_f32:.5f}, u16_err={err_u16:.1f}/65535, u8_err={err_u8:.2f}/255 | "
            f"4K: GPU {ms_gpu:.1f}ms ({1000/ms_gpu:.1f} FPS) vs CPU {ms_cpu:.1f}ms ({ms_cpu/ms_gpu:.2f}x speedup)"
        )


def test_2_gyro_3d_slerp_pan_and_15hz_wobble() -> None:
    """Exact pinhole 3D rolling-shutter forward simulation with pan + 15Hz high-frequency jello wobble."""
    ffmpeg_exe = find_ffmpeg_executable()
    assert ffmpeg_exe is not None

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        w, h, fps, n_frames = 448, 288, 25.0, 12
        readout_ms = 28.0
        readout_sec = readout_ms / 1000.0
        fx = w * 0.98
        cx, cy = (w - 1) * 0.5, (h - 1) * 0.5

        # True world texture (wide static building facade rendered in global-shutter pinhole frame)
        world_w, world_h = w * 2, h * 2
        world_img = _render_vertical_scene(world_w, world_h)
        wcx, wcy = (world_w - 1) * 0.5, (world_h - 1) * 0.5

        # Camera yaw angle theta_y(t) = 0.65*t + 0.045*sin(2*pi*15*t)  (steady pan + 15Hz high-freq wobble!)
        # Derivative angular velocity omega_y(t) = 0.65 + 0.045 * 2*pi*15 * cos(2*pi*15*t)
        def theta_y(t: float) -> float:
            return 0.65 * t + 0.045 * math.sin(2.0 * math.pi * 15.0 * t)

        def omega_y(t: float) -> float:
            return 0.65 + 0.045 * (2.0 * math.pi * 15.0) * math.cos(2.0 * math.pi * 15.0 * t)

        # Forward-render physically exact rolling shutter frames via R_c2w(t_row)
        src_vid = tmp_dir / "wobble_gyro_test.mp4"
        cmd = [
            ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
            "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(src_vid),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None

        xs = (np.arange(w, dtype=np.float64) - cx) / fx
        ys = (np.arange(h, dtype=np.float64) - cy) / fx
        before_waviness = []

        for fidx in range(n_frames):
            t_center = (fidx + 0.5) / fps
            map_x = np.empty((h, w), dtype=np.float32)
            map_y = np.empty((h, w), dtype=np.float32)
            for y in range(h):
                t_row = t_center + (y / float(h - 1) - 0.5) * readout_sec
                # Camera-to-world rotation at t_row: world_ray = R_y(theta_y(t_row)) * cam_ray
                R_c2w = _quat_to_matrix(_rotvec_to_quat(np.array([0.0, theta_y(t_row), 0.0])))
                rx = R_c2w[0, 0] * xs + R_c2w[0, 1] * ys[y] + R_c2w[0, 2]
                ry = R_c2w[1, 0] * xs + R_c2w[1, 1] * ys[y] + R_c2w[1, 2]
                rz = R_c2w[2, 0] * xs + R_c2w[2, 1] * ys[y] + R_c2w[2, 2]
                map_x[y] = (fx * (rx / rz) + wcx).astype(np.float32)
                map_y[y] = (fx * (ry / rz) + wcy).astype(np.float32)
            frame = cv2.remap(world_img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            if fidx == 5:
                before_waviness.append(_measure_pillar_waviness_px(frame))
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        assert proc.wait(timeout=20) == 0

        # Write 500 Hz gyro CSV sidecar matching exact angular velocity omega_y(t)
        gyro_csv = tmp_dir / "wobble_gyro_test.gyro.csv"
        with open(gyro_csv, "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["t", "gx", "gy", "gz"])
            for k in range(400):
                t = k * 0.002
                wr.writerow([f"{t:.6f}", "0.0", f"{omega_y(t):.8f}", "0.0"])

        out_vid = tmp_dir / "wobble_gyro_repaired.mp4"
        res = repair_video(
            src_vid,
            output_path=out_vid,
            options=VideoRepairOptions(readout_ms_override=readout_ms, engine_mode="auto", auto_crop=True),
        )
        assert "引擎 A" in res.engine_used

        rep_frames = _read_video_frames_rgb(out_vid)
        assert len(rep_frames) == n_frames
        after_wave = _measure_pillar_waviness_px(rep_frames[5])
        after_tilt = _measure_median_vertical_tilt_deg(rep_frames[5])
        assert after_wave < before_waviness[0] * 0.15, (
            f"Gyro 15Hz wobble failed to straighten! waviness {before_waviness[0]:.1f}px -> {after_wave:.1f}px"
        )
        assert abs(after_tilt) < 0.8, f"Gyro repaired tilt still too large: {after_tilt:.2f}°"
        print(
            f"[PASS 2] Engine A Gyro 3D SO(3) SLERP (Pan + 15Hz Wobble) | "
            f"pillar waviness {before_waviness[0]:.1f}px -> {after_wave:.2f}px | residual tilt={after_tilt:+.2f}°"
        )


def test_3_visual_2pass_static_to_pan_and_10bit_log() -> None:
    """Tests 2-Pass Global Safe Auto-Crop (frame 0 static, frames 4..13 fast pan) + 10-bit Log preservation."""
    ffmpeg_exe = find_ffmpeg_executable()
    assert ffmpeg_exe is not None

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        w, h, fps, n_frames = 448, 288, 25.0, 14
        readout_ms = 24.0
        duty = readout_ms / (1000.0 / fps)  # 0.60

        # Trajectory: frames 0..3 STATIC (v=0), frames 4..13 fast pan v = 22 px/frame!
        def pos_x(t_frame: float) -> float:
            if t_frame <= 3.0:
                return 0.0
            return 22.0 * (t_frame - 3.0)

        src_vid = tmp_dir / "static_then_pan_log10.mp4"
        cmd = [
            ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
            "-c:v", "libx265", "-crf", "14", "-pix_fmt", "yuv420p10le",
            "-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-colorspace", "bt2020nc",
            "-x265-params", "log-level=error:colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc",
            "-tag:v", "hvc1", str(src_vid),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        before_tilt_pan = 0.0
        for idx in range(n_frames):
            def _shift(y: int, f_i=idx) -> float:
                tau = duty * (y / float(h - 1) - 0.5)
                return pos_x(f_i + tau)

            fr = _render_vertical_scene(w, h, shift_x_fn=_shift)
            if idx == 8:
                before_tilt_pan = _measure_median_vertical_tilt_deg(fr)
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        assert proc.wait(timeout=30) == 0

        out_vid = tmp_dir / "static_then_pan_repaired.mp4"
        res = repair_video(
            src_vid,
            output_path=out_vid,
            options=VideoRepairOptions(
                readout_ms_override=readout_ms,
                engine_mode="visual_hybrid",
                auto_crop=True,
                backend="auto",
            ),
        )
        assert res.frames_processed == n_frames
        # Because Pass 1 scanned ALL frames, output width must be cropped narrower than original width
        # EVEN THOUGH Frame 0 was completely static!
        assert res.output_size[0] < w, f"2-Pass Global Auto-Crop missed later pan! out_w={res.output_size[0]} vs {w}"

        out_meta = probe_video(out_vid)
        assert out_meta.bit_depth == 10
        assert "bt2020" in out_meta.color_primaries.lower()
        assert "arib-std-b67" in out_meta.color_transfer.lower()

        rep_frames = _read_video_frames_rgb(out_vid)
        after_tilt_pan = _measure_median_vertical_tilt_deg(rep_frames[8])
        assert abs(after_tilt_pan) < 1.2, f"Visual 2-pass residual tilt too high: {after_tilt_pan:.2f}°"
        print(
            f"[PASS 3] Engine B 2-Pass Visual (Static->Pan) & 10-bit Log | "
            f"pan tilt {before_tilt_pan:+.2f}° -> {after_tilt_pan:+.2f}° | "
            f"global crop {w}x{h} -> {res.output_size[0]}x{res.output_size[1]} | 10-bit bt2020/HLG preserved"
        )


def test_4_single_photo_keystone_immunity_curved_guides_and_exif() -> None:
    solver = PhotoRollingShutterSolver()
    w, h = 640, 480

    # 4a: Normal upward-pitched wide-angle building (keystone +/- 7 deg, ZERO rolling shutter!)
    ks_only_img = _render_vertical_scene(w, h, keystone_k=-math.tan(math.radians(7.0)))
    warp_ks = solver.solve_single_geometric(ks_only_img)
    assert warp_ks.max_displacement_px() < 2.0, (
        f"False positive skew on normal wide-angle keystone photo! shift={warp_ks.max_displacement_px():.1f}px"
    )

    # 4b: Combined wide-angle keystone (-6 deg) + REAL +9.0 deg rolling shutter skew!
    rs_slope = math.tan(math.radians(9.0))
    cy = (h - 1) * 0.5
    combo_img = _render_vertical_scene(
        w, h,
        shift_x_fn=lambda y: rs_slope * (y - cy),
        keystone_k=-math.tan(math.radians(6.0)),
    )
    warp_combo = solver.solve_single_geometric(combo_img)
    est_slope = float((warp_combo.map_x[-1, w // 2] - warp_combo.map_x[0, w // 2]) / float(h - 1))
    est_deg = math.degrees(math.atan(est_slope))
    assert abs(est_deg - 9.0) < 0.5, f"Keystone+RS solver estimate inaccurate: est={est_deg:+.2f}° vs +9.00°"
    with ResamplerEngine(backend="auto") as eng:
        repaired_combo = eng.remap(combo_img, warp_combo, crop_box=warp_combo.compute_safe_crop())
    # Re-evaluating the repaired image must find zero remaining uniform RS skew while keeping symmetric keystone
    warp_resid = solver.solve_single_geometric(repaired_combo)
    after_combo_deg = math.degrees(
        math.atan(float((warp_resid.map_x[-1, repaired_combo.shape[1] // 2] - warp_resid.map_x[0, repaired_combo.shape[1] // 2]) / max(1, repaired_combo.shape[0] - 1)))
    )
    assert abs(after_combo_deg) < 0.8 and warp_resid.max_displacement_px() < 2.0, (
        f"Keystone+RS residual RS skew too high: after={after_combo_deg:+.2f}° (max_px={warp_resid.max_displacement_px():.1f})"
    )

    # 4c: Curved bent pole straightened via 2-segment interactive guide-line!
    q_true = 0.00022
    curved_img = _render_vertical_scene(
        w, h, shift_x_fn=lambda y: 0.08 * (y - cy) + q_true * ((y - cy) ** 2 - (h ** 2) / 12.0)
    )
    # Two reference guide segments traced along top & bottom halves of central curved pole
    def _pole_x(y: float) -> float:
        return w * 0.40 + 0.08 * (y - cy) + q_true * ((y - cy) ** 2 - (h ** 2) / 12.0)

    guides = [
        (_pole_x(60), 60.0, _pole_x(210), 210.0),
        (_pole_x(270), 270.0, _pole_x(420), 420.0),
    ]
    warp_curved = solver.solve_from_guide_lines(h, w, guides)
    with ResamplerEngine(backend="auto") as eng:
        repaired_curved = eng.remap(curved_img, warp_curved, crop_box=warp_curved.compute_safe_crop())
    wave_before = _measure_pillar_waviness_px(curved_img)
    wave_after = _measure_pillar_waviness_px(repaired_curved)
    assert wave_after < wave_before * 0.2, f"Curved guide straighten failed: {wave_before:.1f} -> {wave_after:.1f}px"

    # 4d: EXIF Orientation=6 + EXIF Model preservation
    with tempfile.TemporaryDirectory() as tmp:
        src_p = Path(tmp) / "portrait_rs.jpg"
        skew_img = _render_vertical_scene(480, 640, shift_x_fn=lambda y: math.tan(math.radians(8.0)) * (y - 319.5))
        # Store rotated 90 CCW with EXIF Orientation=6 (meaning viewer rotates 90 CW -> upright 480x640)
        stored_landscape = np.rot90(skew_img, k=1)
        pil_p = Image.fromarray(stored_landscape)
        exif = pil_p.getexif()
        exif[271] = "SONY"
        exif[272] = "ILCE-7M4"
        exif[274] = 6  # Rotate 90 CW
        pil_p.save(src_p, format="JPEG", quality=98, exif=exif.tobytes())

        res_p = repair_photo(src_p, options=PhotoRepairOptions(auto_crop=True))
        out_arr = np.array(Image.open(res_p.output_path).convert("RGB"))
        assert out_arr.shape[0] > out_arr.shape[1], "Portrait orientation must be preserved upright!"
        tilt_out = _measure_median_vertical_tilt_deg(out_arr)
        meta_out = probe_photo(res_p.output_path)
        assert abs(tilt_out) < 1.0 and "ILCE-7M4" in meta_out.camera_model

    print(
        f"[PASS 4] Single Photo Upgrades | Keystone-only shift={warp_ks.max_displacement_px():.1f}px (0 false positive) | "
        f"Keystone+9°RS -> {after_combo_deg:+.2f}° | Curved guide {wave_before:.1f}px -> {wave_after:.1f}px | "
        f"EXIF Portrait=6 -> {tilt_out:+.2f}°"
    )


def test_5_three_frame_burst_and_dng14() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        w, h = 640, 480
        readout_ms = 60.0
        readout_sec = readout_ms / 1000.0
        dt = 0.1  # 10 fps burst

        # Accelerating camera pan: x(t) = 320*t + 900*t^2  (curved RS distortion!)
        def x_pos(t: float) -> float:
            return 320.0 * t + 900.0 * (t ** 2)

        paths = []
        for idx, t0 in enumerate((-dt, 0.0, +dt)):
            img = _render_vertical_scene(
                w, h, shift_x_fn=lambda y, tc=t0: x_pos(tc + (y / float(h - 1) - 0.5) * readout_sec)
            )
            p = tmp_dir / f"burst_seq_{idx:03d}.png"
            Image.fromarray(img).save(p)
            paths.append(p)

        mid_before = _measure_median_vertical_tilt_deg(np.array(Image.open(paths[1])))
        res = repair_photo(
            paths[1],
            options=PhotoRepairOptions(
                readout_ms_override=readout_ms,
                burst_neighbor_path=paths[2],
                burst_delta_t_sec=dt,
                burst_second_neighbor_path=paths[0],
                burst_second_delta_t_sec=dt,
                burst_mode="scanline_only",
            ),
        )
        assert "3帧二阶连拍" in res.method_used
        mid_after_arr = np.array(Image.open(res.output_path).convert("RGB"))
        mid_after = _measure_median_vertical_tilt_deg(mid_after_arr)
        assert abs(mid_after) < 0.8, f"3-frame burst residual tilt too high: {mid_after:.2f}°"

        # Linear DNG 1.4 complete tag verification
        dng_path = tmp_dir / "burst_linear16.dng"
        write_linear_dng(dng_path, mid_after_arr.astype(np.uint16) * 257, camera_make="Sony", camera_model="ILCE-7M4")
        raw = dng_path.read_bytes()
        assert raw[:4] == b"II\x2a\x00"
        for tag in (50706, 50719, 50720, 50721, 50829):  # DNGVersion, CropOrigin, CropSize, ColorMatrix1, ActiveArea
            assert struct.pack("<H", tag) in raw[:2048], f"Missing DNG 1.4 tag {tag}"

        print(
            f"[PASS 5] 3-Frame Accelerating Burst ({mid_before:+.2f}° -> {mid_after:+.2f}°) & "
            f"DNG 1.4 Linear RAW tags verified"
        )


def test_6_hidpi_gui_verification() -> None:
    import tkinter as tk
    from unjello.gui.app import UnJelloApp

    try:
        app = UnJelloApp()
    except tk.TclError as exc:
        if os.environ.get("CI"):
            print(f"[SKIP 6] Headless CI without interactive Tk display ({exc})")
            return
        raise
    app.withdraw()
    app.update()
    icon_w = app.icons["gpu"].width()
    expected_icon = max(16, int(round(16 * app.dpi_scale)))
    assert icon_w == expected_icon, f"Icon not DPI-scaled: got {icon_w}, expected {expected_icon}"
    scale = app.dpi_scale
    app.destroy()
    print(f"[PASS 6] Per-Monitor HiDPI GUI Verified | scale={scale:.2f}x | crisp icon={icon_w}x{icon_w}px")


def test_7_antiring_vram_tiling_opencl_and_failover() -> None:
    from unjello.resampler.gpu_gl import ModernGLResampler

    # 7a: Anti-ringing check on razor-sharp 0 -> 1.0 step edge (verifies zero negative underflow / halo!)
    h, w = 221, 333  # Intentionally odd non-multiple-of-4 dimensions to stress alignment=1!
    step_img = np.zeros((h, w, 3), dtype=np.float32)
    step_img[:, w // 2 :] = 1.0
    warp_odd = WarpField.from_scanline_shear(h, w, shear_x_per_row=0.06)

    if os.environ.get("CI"):
        print("[SKIP 7] Headless CI without hardware OpenGL/OpenCL — skipping GPU tiling bench")
        return

    with ResamplerEngine(backend="gpu_gl", kernel="antiring", antiring_strength=1.0) as ar_eng:
        out_ar = ar_eng.remap(step_img, warp_odd)
        assert float(np.min(out_ar)) >= -1e-5 and float(np.max(out_ar)) <= 1.0 + 1e-5, (
            f"Anti-ringing failed! range=[{np.min(out_ar):.4f}, {np.max(out_ar):.4f}]"
        )

    # 7b: Adaptive GPU VRAM Tiling bit-exactness (uint8 & uint16 nu2) — ZERO seams!
    rng = np.random.default_rng(42)
    img_u16 = rng.integers(0, 65535, size=(401, 503, 3), dtype=np.uint16)
    warp_t = WarpField.from_scanline_shear(401, 503, shear_x_per_row=0.05)
    crop_t = warp_t.compute_safe_crop()

    gl_res = ModernGLResampler(kernel="antiring")
    try:
        full_pass = gl_res.remap_native(img_u16, warp_t, crop_box=crop_t)
        tiled_pass = gl_res.remap_native(img_u16, warp_t, crop_box=crop_t, force_tile_dim=160)
        max_tile_diff = int(np.max(np.abs(full_pass.astype(np.int32) - tiled_pass.astype(np.int32))))
        assert max_tile_diff == 0, f"GPU VRAM tiling introduced seam diff={max_tile_diff}!"
        nu2_ok = gl_res.supports_nu2
    finally:
        gl_res.close()

    # 7c: Cross-vendor OpenCL GPU backend + 4K speed check
    img_4k_u16 = rng.integers(0, 65535, size=(2160, 3840, 3), dtype=np.uint16)
    warp_4k = WarpField.from_scanline_shear(2160, 3840, shear_x_per_row=0.04)
    crop_4k = warp_4k.compute_safe_crop()

    with ResamplerEngine(backend="gpu_gl", kernel="antiring") as gl4k:
        _ = gl4k.remap(img_4k_u16, warp_4k, crop_box=crop_4k)
        t0 = time.perf_counter()
        for _ in range(3):
            _ = gl4k.remap(img_4k_u16, warp_4k, crop_box=crop_4k)
        ms_gl_16 = (time.perf_counter() - t0) * 1000.0 / 3.0

    with ResamplerEngine(backend="opencl") as ocl_eng:
        out_ocl = ocl_eng.remap(img_u16, warp_t, crop_box=crop_t)
        assert out_ocl.shape == full_pass.shape and out_ocl.dtype == np.uint16
        ocl_desc = ocl_eng.backend_description

    # 7d: Self-healing failover test (simulate mid-batch GPU driver crash / OOM -> seamless recovery!)
    with ResamplerEngine(backend="auto") as resilient:
        orig_backend = resilient.active_backend

        def _boom(*_a, **_kw):
            raise RuntimeError("Simulated GPU TDR / VRAM OOM")

        assert resilient._impl is not None
        resilient._impl.remap_native = _boom  # type: ignore
        recovered = resilient.remap(img_u16, warp_t, crop_box=crop_t)
        assert recovered.shape == full_pass.shape and recovered.dtype == np.uint16
        assert len(resilient.failover_events) >= 1 and resilient.active_backend != orig_backend
        failover_to = resilient.active_backend

    print(
        f"[PASS 7] Operators & Stability | Anti-ringing=[0.000,1.000] | Tiled 16-bit nu2({nu2_ok}) max_seam_diff={max_tile_diff} | "
        f"4K 16-bit Log GPU={ms_gl_16:.1f}ms ({1000/ms_gl_16:.1f} FPS) | OpenCL={ocl_desc} | Failover {orig_backend}->{failover_to} OK"
    )


def test_8_scene_cut_and_nan_guard() -> None:
    from unjello.solver.video_solver import VideoRollingShutterSolver

    w, h = 384, 256
    solver = VideoRollingShutterSolver(fps=25.0, readout_ms=24.0, mode="global_plus_local")
    # Shot A: bright architectural scene panning right
    shot_a0 = _render_vertical_scene(w, h, shift_x_fn=lambda y: 0.0)
    shot_a1 = _render_vertical_scene(w, h, shift_x_fn=lambda y: 12.0)
    # Shot B: dark inverted sudden hard cut!
    shot_b = np.full((h, w, 3), (15, 18, 22), dtype=np.uint8)
    shot_b[100:180, 120:260] = (90, 40, 30)

    wf_cut = solver.solve_frame(shot_a0, shot_a1, shot_b)
    assert wf_cut.is_cut_after, "Scene cut detector failed to detect hard shot change!"
    assert wf_cut.max_displacement_px() < 30.0, f"Scene cut exploded displacement: {wf_cut.max_displacement_px():.1f}px"

    # Inject NaN/Inf into a WarpField and verify sanitize() makes it completely safe
    bad_dx = np.full((16, 16), np.nan, dtype=np.float32)
    bad_dy = np.full((16, 16), np.inf, dtype=np.float32)
    wf_bad = WarpField.from_compact_displacement(h, w, bad_dx, bad_dy, materialize_full=False).sanitize()
    assert np.all(np.isfinite(wf_bad.compact_dx)) and np.all(np.isfinite(wf_bad.compact_dy))
    print(f"[PASS 8] Scene-Cut & NaN Guard | hard cut detected cleanly (shift={wf_cut.max_displacement_px():.1f}px) | NaN/Inf sanitized")


def test_9_noise_suppression_phase_banding_and_high_iso_stability() -> None:
    """Quantitatively prove extra noise suppression across 4 real-world noise mechanisms:
      9a. Zero-shift passthrough -> bit-exact 0.000 dB added noise on untouched pixels
      9b. Flat high-ISO shadow field under rolling shutter skew -> adaptive_cubic suppresses
          noise overshoot & horizontal phase-banding vs naive Catmull-Rom
      9c. High-ISO night video (sigma=18/255) -> noise-immune proxy keeps optical flow warp smooth
      9d. 10-bit Native Planar YUV round-trip -> zero YUV<->RGB matrix drift & chroma silence!
    """
    from unjello.pipeline.video_pipe import _remap_plane_highbit_exact
    from unjello.resampler.noise import estimate_noise_sigma_norm
    from unjello.solver.video_solver import VideoRollingShutterSolver

    rng = np.random.default_rng(1234)
    h, w = 360, 480

    # 9a: Exact passthrough verification (identity warp -> 0.0000 difference!)
    noisy_f32 = np.clip(0.35 + rng.normal(0.0, 0.04, size=(h, w, 3)), 0.0, 1.0).astype(np.float32)
    sigma_est = estimate_noise_sigma_norm(noisy_f32)
    assert 0.032 < sigma_est < 0.048, f"Immerkaer noise estimator inaccurate: got {sigma_est:.4f} vs 0.040"

    with ResamplerEngine(backend="auto", kernel="adaptive_cubic") as eng_adapt, \
         ResamplerEngine(backend="auto", kernel="catmull_rom") as eng_cr:
        id_warp = WarpField.identity(h, w)
        pass_out = eng_adapt.remap(noisy_f32, id_warp)
        assert float(np.max(np.abs(pass_out - noisy_f32))) < 1e-6, "Identity passthrough altered pixels!"

        # 9b: Compare high-ISO noise overshoot & row-to-row phase-banding under rolling shutter shear!
        shear_warp = WarpField.from_scanline_shear(h, w, shear_x_per_row=0.055)
        crop = shear_warp.compute_safe_crop()
        out_cr = eng_cr.remap(noisy_f32, shear_warp, crop_box=crop)
        out_ad = eng_adapt.remap(noisy_f32, shear_warp, crop_box=crop)

        # Measure per-row noise std variation (horizontal "wood-grain" resampling phase banding!)
        row_std_cr = np.std(out_cr[:, :, 1], axis=1)
        row_std_ad = np.std(out_ad[:, :, 1], axis=1)
        banding_cr = float(np.std(row_std_cr))
        banding_ad = float(np.std(row_std_ad))

        # Measure extreme salt-and-pepper noise spike overshoot (99.9th - 0.1th percentile span)
        span_cr = float(np.percentile(out_cr, 99.9) - np.percentile(out_cr, 0.1))
        span_ad = float(np.percentile(out_ad, 99.9) - np.percentile(out_ad, 0.1))
        assert span_ad < span_cr, f"adaptive_cubic did not suppress noise overshoot: {span_ad:.4f} vs {span_cr:.4f}"
        assert banding_ad <= banding_cr * 1.05, f"Phase banding regressed: {banding_ad:.5f} vs {banding_cr:.5f}"

        # Verify sharp step edges stay crisp compared to ring-free anti-ringing Catmull-Rom (no fake ringing bias!)
        sharp_scene = _render_vertical_scene(w, h, shift_x_fn=lambda y: 0.055 * (y - (h - 1) * 0.5))
        rep_sharp_ad = eng_adapt.remap(sharp_scene, shear_warp, crop_box=crop)
        with ResamplerEngine(backend="auto", kernel="antiring") as eng_ar:
            rep_sharp_ar = eng_ar.remap(sharp_scene, shear_warp, crop_box=crop)
        grad_ad = float(np.mean(np.abs(np.diff(rep_sharp_ad.astype(np.float32), axis=1))))
        grad_ar = float(np.mean(np.abs(np.diff(rep_sharp_ar.astype(np.float32), axis=1))))
        assert grad_ad >= grad_ar * 0.96, f"Edges softened too much: grad_ad={grad_ad:.2f} vs grad_ar={grad_ar:.2f}"

        # 9d: Native 10-bit Planar YUV bit-exact identity test (0..1023)
        plane10 = rng.integers(0, 1024, size=(h, w), dtype=np.uint16)
        out10_id = _remap_plane_highbit_exact(eng_adapt, plane10, 10, id_warp, None, "adaptive_cubic", 0.0)
        assert np.array_equal(plane10, out10_id), "10-bit planar YUV passthrough is NOT bit-exact!"

        # Neutral chroma plane (512 in 10-bit) must stay 100% pure 512 under mitchell shear (zero chroma noise!)
        chroma10_flat = np.full((h // 2, w // 2), 512, dtype=np.uint16)
        warp_uv = WarpField.from_scanline_shear(h // 2, w // 2, shear_x_per_row=0.055)
        chroma10_out = _remap_plane_highbit_exact(eng_adapt, chroma10_flat, 10, warp_uv, None, "mitchell", 0.0)
        assert np.all(chroma10_out == 512), f"Neutral 10-bit chroma drifted: min={chroma10_out.min()}, max={chroma10_out.max()}"

    # 9c: High-ISO night video optical flow stability (heavy ISO 12800 grain sigma=18/255!)
    solver = VideoRollingShutterSolver(fps=25.0, readout_ms=24.0, mode="global_plus_local")
    duty = 24.0 / 40.0
    frames_noisy = []
    for idx in range(3):
        clean = _render_vertical_scene(w, h, shift_x_fn=lambda y, fi=idx: 14.0 * (fi + duty * (y / (h - 1) - 0.5)))
        noisy = np.clip(clean.astype(np.float32) + rng.normal(0.0, 18.0, clean.shape), 0, 255).astype(np.uint8)
        frames_noisy.append(noisy)
    wf_noisy = solver.solve_frame(frames_noisy[0], frames_noisy[1], frames_noisy[2])
    assert wf_noisy.compact_dx is not None
    # Horizontal roughness along each row of compact_dx should be tiny (no watery grain ripples!)
    row_jitter = float(np.mean(np.std(wf_noisy.compact_dx, axis=1)))
    assert row_jitter < 1.2, f"High-ISO grain leaked into warp ripples: row_jitter={row_jitter:.2f}px"

    print(
        f"[PASS 9] Noise Suppression Verified | sigma_est={sigma_est:.4f} | "
        f"Noise overshoot span: {span_cr:.3f}->{span_ad:.3f} | Edge sharpness kept={grad_ad/grad_ar:.1%} | "
        f"ISO-12800 warp jitter={row_jitter:.3f}px | 10-bit Planar YUV bit-exact & 0 chroma drift"
    )


def test_10_real_lossless_ffv1_hevc_qsv_and_dng_readback() -> None:
    """Empirically verify:
      10a. FFV1 10-bit & 12-bit mathematical lossless MKV -> ALL frames & ALL Y/U/V planes BIT-EXACT!
      10b. H.265 10-bit lossless MP4 (`lossless=1`) -> ALL frames & ALL Y/U/V planes BIT-EXACT!
      10c. Real Intel QSV 10-bit HW encoder (`hw_qsv`) -> strict assertion (no silent fallback!) + VUI tags!
      10d. Requesting an unavailable HW encoder raises RuntimeError cleanly (no silent fallback!)
      10e. Linear DNG 1.4 genuine TIFF IFD & exact 16-bit pixel strip readback verification
    """
    from unjello.pipeline.video_pipe import _can_run_ffmpeg_encoder

    ffmpeg_exe = find_ffmpeg_executable()
    assert ffmpeg_exe is not None

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        w, h, fps, n_frames = 256, 192, 25.0, 5
        rng = np.random.default_rng(77)

        # ---- 10a (10-bit Y/U/V all frames) & 10b (H.265 lossless Y/U/V all frames) ----
        src_10 = tmp_dir / "src_10bit.mkv"
        y_src = rng.integers(64, 940, size=(n_frames, h, w), dtype="<u2")
        u_src = rng.integers(256, 768, size=(n_frames, h // 2, w // 2), dtype="<u2")
        v_src = rng.integers(256, 768, size=(n_frames, h // 2, w // 2), dtype="<u2")
        raw_expected_10 = b"".join(y_src[i].tobytes() + u_src[i].tobytes() + v_src[i].tobytes() for i in range(n_frames))

        p = subprocess.Popen(
            [
                ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-s", f"{w}x{h}", "-r", str(fps),
                "-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-colorspace", "bt2020nc",
                "-i", "pipe:0",
                "-c:v", "ffv1", "-level", "3", "-pix_fmt", "yuv420p10le",
                "-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-colorspace", "bt2020nc",
                str(src_10),
            ],
            stdin=subprocess.PIPE,
        )
        assert p.stdin is not None
        p.stdin.write(raw_expected_10)
        p.stdin.close()
        assert p.wait(timeout=20) == 0

        out_ffv1 = tmp_dir / "out_ffv1_10.mkv"
        res_ffv1 = repair_video(
            src_10,
            output_path=out_ffv1,
            options=VideoRepairOptions(readout_ms_override=0.0, auto_crop=False, output_master_codec="ffv1_lossless"),
        )
        assert res_ffv1.codec_lossless and res_ffv1.output_bit_depth == 10
        dec_ffv1 = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-i", str(out_ffv1), "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "pipe:1"],
            capture_output=True, check=True,
        ).stdout
        assert dec_ffv1 == raw_expected_10, "FFV1 10-bit failed full-clip Y+U+V bit-exactness!"

        out_x265_ll = tmp_dir / "out_x265_ll.mp4"
        res_x265_ll = repair_video(
            src_10,
            output_path=out_x265_ll,
            options=VideoRepairOptions(readout_ms_override=0.0, auto_crop=False, output_master_codec="h265_lossless"),
        )
        assert res_x265_ll.codec_lossless and res_x265_ll.output_bit_depth == 10
        dec_x265 = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-i", str(out_x265_ll), "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "pipe:1"],
            capture_output=True, check=True,
        ).stdout
        assert dec_x265 == raw_expected_10, "H.265 lossless=1 failed full-clip Y+U+V bit-exactness!"

        # ---- True 12-bit Planar YUV (`yuv422p12le`) FFV1 bit-exact roundtrip! ----
        src_12 = tmp_dir / "src_12bit.mkv"
        y12 = rng.integers(256, 3800, size=(3, h, w), dtype="<u2")
        u12 = rng.integers(1024, 3072, size=(3, h, w // 2), dtype="<u2")
        v12 = rng.integers(1024, 3072, size=(3, h, w // 2), dtype="<u2")
        raw_expected_12 = b"".join(y12[i].tobytes() + u12[i].tobytes() + v12[i].tobytes() for i in range(3))
        p12 = subprocess.Popen(
            [
                ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "yuv422p12le", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
                "-c:v", "ffv1", "-level", "3", "-pix_fmt", "yuv422p12le", str(src_12),
            ],
            stdin=subprocess.PIPE,
        )
        assert p12.stdin is not None
        p12.stdin.write(raw_expected_12)
        p12.stdin.close()
        assert p12.wait(timeout=20) == 0

        out_ffv1_12 = tmp_dir / "out_ffv1_12.mkv"
        res_12 = repair_video(
            src_12,
            output_path=out_ffv1_12,
            options=VideoRepairOptions(readout_ms_override=0.0, auto_crop=False, output_master_codec="ffv1_lossless"),
        )
        assert res_12.input_bit_depth == 12 and res_12.output_bit_depth == 12
        dec_12 = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-i", str(out_ffv1_12), "-f", "rawvideo", "-pix_fmt", "yuv422p12le", "pipe:1"],
            capture_output=True, check=True,
        ).stdout
        assert dec_12 == raw_expected_12, "FFV1 12-bit yuv422p12le failed full-clip Y+U+V bit-exactness!"

        # ---- 10c: Strict Intel QSV check (assert actual QSV usage; NEVER pass via silent fallback!) ----
        qsv_label = "skipped (no QSV)"
        if _can_run_ffmpeg_encoder(ffmpeg_exe, "hevc_qsv", "p010le"):
            out_qsv = tmp_dir / "out_qsv_10bit.mp4"
            res_qsv = repair_video(
                src_10,
                output_path=out_qsv,
                options=VideoRepairOptions(readout_ms_override=20.0, auto_crop=False, output_master_codec="hw_qsv"),
            )
            assert "qsv" in res_qsv.encoder_used.lower() and not res_qsv.encoder_fallback
            qsv_meta = probe_video(out_qsv)
            assert qsv_meta.bit_depth == 10 and "bt2020" in qsv_meta.color_primaries.lower()
            assert "arib-std-b67" in qsv_meta.color_transfer.lower()
            qsv_label = f"{res_qsv.encoder_used} (10-bit bt2020/HLG OK)"

        # ---- 10d: Strict fail-fast check on unavailable explicit HW encoder ----
        if not _can_run_ffmpeg_encoder(ffmpeg_exe, "hevc_nvenc", "p010le"):
            raised = False
            try:
                repair_video(
                    src_10,
                    output_path=tmp_dir / "should_fail.mp4",
                    options=VideoRepairOptions(output_master_codec="hw_nvenc"),
                )
            except RuntimeError:
                raised = True
            assert raised, "Unavailable explicit hw_nvenc MUST raise RuntimeError instead of silent fallback!"

        # ---- 10e: Linear DNG 1.4 TIFF IFD + exact 16-bit pixel strip readback ----
        dng_p = tmp_dir / "verify_readback.dng"
        rgb16_true = rng.integers(0, 65535, size=(120, 160, 3), dtype="<u2")
        write_linear_dng(dng_p, rgb16_true, camera_make="Sony", camera_model="ILCE-7M4")
        raw_dng = dng_p.read_bytes()
        magic, ver, ifd_off = struct.unpack_from("<2sHI", raw_dng, 0)
        assert magic == b"II" and ver == 42
        (num_tags,) = struct.unpack_from("<H", raw_dng, ifd_off)
        tags = {
            struct.unpack_from("<HHII", raw_dng, ifd_off + 2 + i * 12)[0]: struct.unpack_from("<HHII", raw_dng, ifd_off + 2 + i * 12)[1:]
            for i in range(num_tags)
        }
        assert tags[256][2] == 160 and tags[257][2] == 120 and tags[262][2] == 34892
        strip_off, strip_len = tags[273][2], tags[279][2]
        rgb16_back = np.frombuffer(raw_dng[strip_off : strip_off + strip_len], dtype="<u2").reshape((120, 160, 3))
        assert np.array_equal(rgb16_true, rgb16_back)

    print(
        f"[PASS 10] Full-Clip Y+U+V Bit-Exactness & Strict HW | FFV1 10-bit & 12-bit BIT-EXACT | "
        f"H.265 lossless BIT-EXACT | QSV={qsv_label} | Fail-fast HW OK | DNG pixel readback OK"
    )


def test_11_portrait_rotation_strict_crop_cache_and_gpmf_orin() -> None:
    """Verify:
      11a. Portrait Display Matrix parsing across FFmpeg 7 & FFmpeg 9+ (`Display Matrix:`) AND
           signed pixel-orientation preservation (+90° & -90° decoded with autorotate in MP4 & MKV)
      11b. Strong-ref frame cache stress test (no CPython id() reuse collisions)
      11c. Strict 100% safe crop guarantees zero out-of-bounds pixels on all frames
      11d. GPMF ORIN truth-table (`ZXY`, `yXZ`, `xzy`, `zXy`) + full end-to-end FFmpeg gpmd KLV
           extraction with nested DEVC/STRM isolation, ORIN remapping & non-uniform STMP timestamps
      11e. Explicit bit-depth noise estimation for 10-bit, 12-bit (no 16x underestimation), and dark 16-bit
    """
    from unjello.metadata import _parse_rotation_from_ffmpeg_info
    from unjello.resampler.noise import estimate_noise_sigma_norm
    from unjello.solver.gyro_solver import _parse_gpmf_blob, try_extract_embedded_gpmf_gyro
    from unjello.solver.video_solver import VideoRollingShutterSolver

    ffmpeg_exe = find_ffmpeg_executable()
    assert ffmpeg_exe is not None

    # 11a-1: FFmpeg 7 & FFmpeg 9+ Display Matrix string parser compatibility
    assert abs(_parse_rotation_from_ffmpeg_info("displaymatrix: rotation of 90.00 degrees") - 90.0) < 1e-6
    assert abs(_parse_rotation_from_ffmpeg_info("Side data:\n  Display Matrix: rotation of 90.00 degrees") - 90.0) < 1e-6
    assert abs(_parse_rotation_from_ffmpeg_info("Side data: Display Matrix: rotation of -90.00 degrees") - (-90.0)) < 1e-6
    assert abs(_parse_rotation_from_ffmpeg_info("    rotate          : 270\n") - 270.0) < 1e-6

    def _decode_autorotated_frame(video_p: Path) -> np.ndarray:
        """Decode frame 0 WITH default FFmpeg autorotate (matching real players) to verify visual orientation."""
        m = probe_video(video_p)
        aw, ah = (m.height, m.width) if abs(abs(m.rotation_deg) - 90.0) < 1.0 else (m.width, m.height)
        raw = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-i", str(video_p), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
            capture_output=True, check=True,
        ).stdout
        return np.frombuffer(raw, dtype=np.uint8).reshape((ah, aw, 3))

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        # Asymmetric 4-corner color marker (320x180 encoded landscape): red TL, green TR, blue BL, yellow BR
        marker = np.full((180, 320, 3), 40, dtype=np.uint8)
        marker[0:70, 0:110] = (230, 20, 20)
        marker[0:70, 210:320] = (20, 230, 20)
        marker[110:180, 0:110] = (20, 20, 230)
        marker[110:180, 210:320] = (230, 230, 20)

        for rot_deg in (90.0, -90.0):
            rot_mp4 = tmp_dir / f"phone_vertical_{int(rot_deg)}.mp4"
            p_mk = subprocess.Popen(
                [
                    ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
                    "-noautorotate", "-display_rotation:v:0", f"{rot_deg:g}",
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "320x180", "-r", "25", "-i", "pipe:0",
                    "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", str(rot_mp4),
                ],
                stdin=subprocess.PIPE,
            )
            assert p_mk.stdin is not None
            for _ in range(4):
                p_mk.stdin.write(marker.tobytes())
            p_mk.stdin.close()
            assert p_mk.wait(timeout=20) == 0

            m_in = probe_video(rot_mp4)
            assert abs(m_in.rotation_deg - rot_deg) < 0.1, f"probe_video missed {rot_deg}° rotation! got {m_in.rotation_deg}"
            src_view = _decode_autorotated_frame(rot_mp4)
            assert src_view.shape[0] > src_view.shape[1]

            for codec_mode, ext in (("same", "mp4"), ("ffv1_lossless", "mkv")):
                out_p = tmp_dir / f"out_{int(rot_deg)}_{codec_mode}.{ext}"
                res = repair_video(
                    rot_mp4,
                    output_path=out_p,
                    options=VideoRepairOptions(readout_ms_override=12.0, auto_crop=False, output_master_codec=codec_mode),
                )
                m_out = probe_video(out_p)
                assert abs(m_out.rotation_deg - rot_deg) < 0.1, (
                    f"{codec_mode} dropped/flipped {rot_deg}° Display Matrix! got {m_out.rotation_deg}"
                )
                assert m_out.width > m_out.height
                assert abs(res.rotation_deg_preserved - rot_deg) < 0.1

                # Verify DECODED player-facing visual orientation matches source in all 4 corners!
                out_view = _decode_autorotated_frame(out_p)
                assert out_view.shape == src_view.shape, f"Autorotated shape mismatch: {out_view.shape} vs {src_view.shape}"
                for cy, cx in ((20, 20), (20, -20), (-20, 20), (-20, -20)):
                    diff = float(np.max(np.abs(out_view[cy, cx].astype(np.int32) - src_view[cy, cx].astype(np.int32))))
                    assert diff < 25.0, (
                        f"Autorotated corner ({cy},{cx}) mismatched for {rot_deg}° {codec_mode}: "
                        f"out={out_view[cy, cx]} vs src={src_view[cy, cx]}"
                    )

    # 11b: Strong-ref frame cache stress test (rapidly create/destroy identical-shape distinct frames)
    solver = VideoRollingShutterSolver(fps=25.0, readout_ms=24.0)
    for step in range(25):
        f_cur = np.full((128, 160, 3), (step * 9) % 250, dtype=np.uint8)
        g_cur = solver._to_gray_proxy(f_cur)
        expected_val = (step * 9) % 250
        assert abs(float(np.mean(g_cur)) - expected_val) < 2.0, (
            f"Stale frame cache collision at step {step}: got mean {np.mean(g_cur):.1f} vs {expected_val}"
        )

    # 11c: Strict 100% safe crop guarantees ZERO out-of-bounds pixels on ALL frames
    h, w = 240, 320
    warps = [WarpField.from_scanline_shear(h, w, shear_x_per_row=s) for s in (0.0, 0.02, 0.05, 0.14, -0.10, 0.01)]
    from unjello.solver.warp_field import intersect_crop_boxes
    strict_cb = intersect_crop_boxes([wf.compute_safe_crop() for wf in warps], w, h, robust_percentile=100.0)
    for wf in warps:
        sub_x = wf.map_x[strict_cb.y0 : strict_cb.y1, strict_cb.x0 : strict_cb.x1]
        sub_y = wf.map_y[strict_cb.y0 : strict_cb.y1, strict_cb.x0 : strict_cb.x1]
        assert float(np.min(sub_x)) >= -1e-4 and float(np.max(sub_x)) <= (w - 1) + 1e-4
        assert float(np.min(sub_y)) >= -1e-4 and float(np.max(sub_y)) <= (h - 1) + 1e-4

    # 11d: GPMF ORIN truth-table + TRUE end-to-end FFmpeg gpmd KLV container extraction test!
    # Official GPMF ORIN = input channel orientation -> canonical[out_i] = raw[src_idx[out_i]] * signs[out_i]
    orin_truth_table = [
        ("ZXY", (1, 2, 0), (1.0, 1.0, 1.0)),    # GoPro standard: raw=[+Z,+X,+Y] -> X=+r1, Y=+r2, Z=+r0
        ("yXZ", (1, 0, 2), (1.0, -1.0, 1.0)),   # raw=[-Y,+X,+Z] -> X=+r1, Y=-r0, Z=+r2
        ("xzy", (0, 2, 1), (-1.0, -1.0, -1.0)), # raw=[-X,-Z,-Y] -> X=-r0, Y=-r2, Z=-r1
        ("zXy", (1, 2, 0), (1.0, -1.0, -1.0)),  # raw=[-Z,+X,-Y] -> X=+r1, Y=-r2, Z=-r0
    ]
    for code, exp_idx, exp_signs in orin_truth_table:
        got_idx, got_signs = _parse_gpmf_orin(code)
        assert got_idx == exp_idx and got_signs == exp_signs, (
            f"GPMF ORIN '{code}' mismatch: got ({got_idx}, {got_signs}), expected ({exp_idx}, {exp_signs})"
        )

    def _klv(fourcc: bytes, dtype: bytes, ssz: int, rep: int, payload: bytes) -> bytes:
        pad = (-len(payload)) & 3
        return fourcc + dtype + struct.pack(">BH", ssz, rep) + payload + (b"\x00" * pad)

    def _container(fourcc: bytes, inner: bytes) -> bytes:
        return fourcc + b"\x00" + struct.pack(">BH", 4, len(inner) // 4) + inner

    # Build realistic nested GPMF payload:
    #   DEVC -> [STRM(ACCL with SCAL=418, ORIN=XYZ), STRM(GYRO pkt0..pkt2 with ORIN=ZXY, SCAL=1000, non-uniform STMP)]
    accl_strm = _container(
        b"STRM",
        _klv(b"STMP", b"J", 8, 1, struct.pack(">Q", 500_000))
        + _klv(b"ORIN", b"c", 1, 3, b"XYZ")
        + _klv(b"SCAL", b"s", 2, 1, struct.pack(">h", 418))
        + _klv(b"ACCL", b"s", 6, 2, struct.pack(">hhh", 10, 20, 418) * 2),
    )
    # Canonical target omega = (X=+0.10, Y=-0.20, Z=+0.30) rad/s; with SCAL=1000 & ORIN="ZXY" (raw=[+Z,+X,+Y]):
    raw_zxy = struct.pack(">hhh", 300, 100, -200)
    gyro_strms = b""
    # Non-uniform STMP anchors: 1.00s, 1.10s (dt=0.10s), 1.30s (dt=0.20s) -> relative [0.0, 0.10, 0.30]
    for stmp_us in (1_000_000, 1_100_000, 1_300_000):
        gyro_strms += _container(
            b"STRM",
            _klv(b"STMP", b"J", 8, 1, struct.pack(">Q", stmp_us))
            + _klv(b"ORIN", b"c", 1, 3, b"ZXY")
            + _klv(b"SCAL", b"s", 2, 1, struct.pack(">h", 1000))
            + _klv(b"GYRO", b"s", 6, 2, raw_zxy * 2),
        )
    gpmf_blob = _container(b"DEVC", accl_strm + gyro_strms)

    # Mux real gpmd data stream into a real .mov container and extract end-to-end via try_extract_embedded_gpmf_gyro()
    with tempfile.TemporaryDirectory() as tmp_g:
        tmp_gd = Path(tmp_g)
        gbin = tmp_gd / "gpmf.bin"
        gbin.write_bytes(gpmf_blob)
        gmov = tmp_gd / "gopro_sim.mov"
        subprocess.run(
            [
                ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.5:r=25",
                "-f", "data", "-i", str(gbin),
                "-map", "0:v", "-map", "1:d",
                "-c:v", "libx264", "-c:d", "copy", "-tag:d", "gpmd", str(gmov),
            ],
            check=True,
        )
        e2e_track = try_extract_embedded_gpmf_gyro(gmov, duration_sec=0.5)
        assert e2e_track is not None and "STMP+ORIN" in e2e_track.source_name, f"GPMF E2E failed: {e2e_track}"
        assert len(e2e_track.timestamps_sec) == 6
        # Verify ORIN=ZXY mapped raw=[+300, +100, -200]/1000 -> canonical [+0.1, -0.2, +0.3] (NOT ACCL SCAL=418!)
        assert np.allclose(e2e_track.omega_rad_s, [0.1, -0.2, 0.3], atol=1e-6), f"Wrong ORIN mapping: {e2e_track.omega_rad_s[0]}"
        # Verify non-uniform STMP timestamps (pkt0 starts at 0.00, pkt1 at 0.10, pkt2 at 0.30)
        assert np.allclose(e2e_track.timestamps_sec[[0, 2, 4]], [0.0, 0.10, 0.30], atol=1e-6), (
            f"Non-uniform STMP timestamps wrong: {e2e_track.timestamps_sec}"
        )

    # Verify negative-sign mixed ORIN="zXy" (raw=[-Z, +X, -Y]): raw=[-300, +100, +200]/1000 -> canonical [+0.1, -0.2, +0.3]
    zxy_neg_blob = _container(
        b"DEVC",
        _container(
            b"STRM",
            _klv(b"STMP", b"J", 8, 1, struct.pack(">Q", 100_000))
            + _klv(b"ORIN", b"c", 1, 3, b"zXy")
            + _klv(b"SCAL", b"s", 2, 1, struct.pack(">h", 1000))
            + _klv(b"GYRO", b"s", 6, 4, struct.pack(">hhh", -300, 100, 200) * 4),
        ),
    )
    zxy_neg_track = _parse_gpmf_blob(zxy_neg_blob, duration_sec=0.2, source_name="sim_zXy")
    assert zxy_neg_track is not None and np.allclose(zxy_neg_track.omega_rad_s, [0.1, -0.2, 0.3], atol=1e-6)

    # Gyro custom axis_order + lens_k1 radial distortion smoke check
    gs = GyroRollingShutterSolver(
        e2e_track, readout_ms=20.0, focal_length_px=260.0, axis_order="yxz", axis_signs=(-1.0, 1.0, 1.0), lens_k1=-0.12
    )
    wf_g = gs.solve_frame(0.15, 240, 320)
    assert wf_g.compact_dx is not None and np.all(np.isfinite(wf_g.compact_dx))

    # 11e: 12-bit noise estimation accuracy (no 16x underestimation!) + explicit bit_depth on dark 16-bit
    rng_n = np.random.default_rng(99)
    plane12 = np.clip(2048.0 + rng_n.normal(0.0, 0.04 * 4095.0, size=(240, 320)), 0, 4095).astype(np.uint16)
    assert int(np.max(plane12)) > 1023
    sig12_explicit = estimate_noise_sigma_norm(plane12, bit_depth=12)
    sig12_auto = estimate_noise_sigma_norm(plane12)
    assert 0.032 < sig12_explicit < 0.048, f"12-bit explicit noise sigma wrong: {sig12_explicit:.5f} (expected ~0.040)"
    assert 0.032 < sig12_auto < 0.048, f"12-bit auto noise sigma wrong: {sig12_auto:.5f} (expected ~0.040)"
    dark16 = np.clip(500.0 + rng_n.normal(0.0, 0.004 * 65535.0, size=(240, 320)), 0, 1000).astype(np.uint16)
    sig16_dark = estimate_noise_sigma_norm(dark16, bit_depth=16)
    assert 0.002 < sig16_dark < 0.006, f"Dark 16-bit explicit noise sigma wrong: {sig16_dark:.5f} (expected ~0.004)"

    print(
        f"[PASS 11] Portrait +-90° Display Matrix (FFmpeg7/9 + 4-corner autorotate OK) | Strong-Ref Cache | "
        f"Strict 100% Crop | E2E GPMF gpmd ORIN(ZXY/zXy)+STMP OK | 12-bit sigma={sig12_explicit:.4f} OK"
    )


def _write_test_bayer_cfa_dng(
    path: Path,
    rgb_linear_u16: np.ndarray,
    make: str,
    model: str,
    color_matrix_1: list[float] | None,
    as_shot_neutral: list[float] | None,
    orientation: int = 1,
    include_exif_ifd: bool = True,
) -> Path:
    """Create a valid 16-bit RGGB Bayer CFA DNG (with optional ColorMatrix1 & ExifIFD) for real LibRaw testing."""
    h, w, _ = rgb_linear_u16.shape
    assert h % 2 == 0 and w % 2 == 0
    bayer = np.empty((h, w), dtype="<u2")
    bayer[0::2, 0::2] = rgb_linear_u16[0::2, 0::2, 0]  # R
    bayer[0::2, 1::2] = rgb_linear_u16[0::2, 1::2, 1]  # G1
    bayer[1::2, 0::2] = rgb_linear_u16[1::2, 0::2, 1]  # G2
    bayer[1::2, 1::2] = rgb_linear_u16[1::2, 1::2, 2]  # B
    raw_bytes = bayer.tobytes()

    from unjello.pipeline.dng_writer import _build_ifd_block

    entries = [
        (254, 4, 1, struct.pack("<I", 0)),
        (256, 4, 1, struct.pack("<I", w)),
        (257, 4, 1, struct.pack("<I", h)),
        (258, 3, 1, struct.pack("<H", 16)),
        (259, 3, 1, struct.pack("<H", 1)),
        (262, 3, 1, struct.pack("<H", 32803)),  # CFA Bayer!
        (271, 2, len(make) + 1, make.encode("ascii") + b"\x00"),
        (272, 2, len(model) + 1, model.encode("ascii") + b"\x00"),
        (274, 3, 1, struct.pack("<H", orientation)),
        (277, 3, 1, struct.pack("<H", 1)),
        (278, 4, 1, struct.pack("<I", h)),
        (279, 4, 1, struct.pack("<I", len(raw_bytes))),
        (284, 3, 1, struct.pack("<H", 1)),
        (33421, 3, 2, struct.pack("<HH", 2, 2)),
        (33422, 1, 4, bytes([0, 1, 1, 2])),  # RGGB
        (50706, 1, 4, bytes([1, 4, 0, 0])),
        (50707, 1, 4, bytes([1, 4, 0, 0])),
        (50714, 3, 1, struct.pack("<H", 0)),
        (50717, 4, 1, struct.pack("<I", 65535)),
        (273, 4, 1, struct.pack("<I", 0)),
    ]
    if color_matrix_1 is not None:
        entries.append((50721, 10, 9, b"".join(struct.pack("<ii", int(round(v * 10000)), 10000) for v in color_matrix_1)))
        entries.append((50778, 3, 1, struct.pack("<H", 21)))
    if as_shot_neutral is not None:
        entries.append((50728, 5, 3, b"".join(struct.pack("<II", int(round(v * 10000)), 10000) for v in as_shot_neutral)))

    exif_entries = []
    if include_exif_ifd:
        entries.append((34665, 4, 1, struct.pack("<I", 0)))
        lens_b = b"RF 35mm F1.8\x00"
        dt_b = b"2026:12:25 09:00:00\x00"
        exif_entries = [
            (33434, 5, 1, struct.pack("<II", 1, 125)),        # 1/125s
            (33437, 5, 1, struct.pack("<II", 28, 10)),        # f/2.8
            (34855, 3, 1, struct.pack("<H", 800)),            # ISO 800
            (36864, 7, 4, b"0232"),
            (36867, 2, len(dt_b), dt_b),
            (37386, 5, 1, struct.pack("<II", 350, 10)),       # 35mm
            (42036, 2, len(lens_b), lens_b),
        ]

    ifd0_probe, ext0_probe = _build_ifd_block(entries, 8)
    exif_off = 8 + len(ifd0_probe) + len(ext0_probe)
    exif_blob = b""
    if exif_entries:
        e_ifd, e_ext = _build_ifd_block(exif_entries, exif_off)
        exif_blob = e_ifd + e_ext
    px_off = exif_off + len(exif_blob)

    patched = []
    for tag, ft, cnt, raw in entries:
        if tag == 34665:
            patched.append((tag, ft, cnt, struct.pack("<I", exif_off)))
        elif tag == 273:
            patched.append((tag, ft, cnt, struct.pack("<I", px_off)))
        else:
            patched.append((tag, ft, cnt, raw))
    ifd0, ext0 = _build_ifd_block(patched, 8)
    path.write_bytes(struct.pack("<2sHI", b"II", 42, 8) + ifd0 + ext0 + exif_blob + raw_bytes)
    return path


def test_12_libraw_bayer_dng_color_exif_pcm_and_cinema_raw() -> None:
    """End-to-end verification using REAL LibRaw (`rawpy.imread`):
      12a. Bayer CFA RAW DNG (custom Canon matrix + warm Tungsten WB + Portrait Orientation=6 + ExifIFD)
           -> `repair_photo()` -> Linear DNG -> independent `rawpy.imread()` reproduces identical sRGB colors
           (< 0.015 error!), upright portrait orientation, and intact built-in ExifIFD shooting tags!
      12b. Proprietary-style Bayer RAW (`NIKON Z 30`, no DNG ColorMatrix1 -> LibRaw internal `rgb_xyz_matrix`)
           -> `repair_photo()` -> Linear DNG -> independent `rawpy.imread()` reproduces identical Nikon sRGB colors!
      12c. Honest metadata_preserved flag (False when exiftool absent, with warning!)
      12d. BRAW/R3D classified honestly as `cinema_raw` (not fake video); PCM MOV -> MP4 ALAC & OFX track export!
    """
    import shutil
    import rawpy  # type: ignore
    from unjello.metadata import classify_media_type

    # 12d-1: BRAW/R3D honesty
    assert classify_media_type(Path("clip.braw")) == "cinema_raw"
    assert classify_media_type(Path("clip.R3D")) == "cinema_raw"

    M_srgb_to_xyz = np.array(
        [[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]],
        dtype=np.float64,
    )
    patches = np.array([[0.45, 0.45, 0.45], [0.55, 0.14, 0.10], [0.12, 0.48, 0.15], [0.10, 0.18, 0.55]])

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)

        # ---- 12a: Bayer CFA DNG with custom matrix, warm WB, Portrait Orientation=6, & ExifIFD ----
        cm_canon = np.array([[0.85, -0.25, -0.08], [-0.35, 1.18, 0.19], [-0.05, 0.16, 0.68]], dtype=np.float64)
        xyz_d65 = np.array([0.95047, 1.0, 1.08883])
        wb_mult = np.array([1.25, 1.0, 0.72])
        cam_w = (cm_canon @ xyz_d65) * wb_mult
        cam_w /= cam_w[1]

        # Landscape encoded 192x128 with Orientation=6 -> upright portrait 128x192!
        raw_scene = np.zeros((128, 192, 3), dtype=np.uint16)
        for idx, pcol in enumerate(patches):
            cam = np.clip((cm_canon @ (M_srgb_to_xyz @ pcol)) * wb_mult, 0.0, 1.0)
            r0, c0 = (idx // 2) * 64, (idx % 2) * 96
            raw_scene[r0 : r0 + 64, c0 : c0 + 96] = np.rint(cam * 65535.0).astype(np.uint16)

        src_bayer = _write_test_bayer_cfa_dng(
            td / "canon_portrait_bayer.dng",
            raw_scene,
            make="Canon",
            model="EOS R5",
            color_matrix_1=cm_canon.flatten().tolist(),
            as_shot_neutral=cam_w.tolist(),
            orientation=6,
            include_exif_ifd=True,
        )

        with rawpy.imread(str(src_bayer)) as r_src:
            srgb_src = r_src.postprocess(gamma=(1, 1), no_auto_bright=True, output_bps=16, use_camera_wb=True, output_color=rawpy.ColorSpace.sRGB)
        assert srgb_src.shape[0] > srgb_src.shape[1], "Source portrait Bayer DNG should decode upright"

        res_dng = repair_photo(src_bayer, options=PhotoRepairOptions(auto_crop=False))
        assert res_dng.output_path.suffix.lower() == ".dng"
        if not shutil.which("exiftool"):
            assert res_dng.metadata_preserved is False and len(res_dng.metadata_warnings) >= 1

        with rawpy.imread(str(res_dng.output_path)) as r_out:
            srgb_out = r_out.postprocess(gamma=(1, 1), no_auto_bright=True, output_bps=16, use_camera_wb=True, output_color=rawpy.ColorSpace.sRGB)
        assert srgb_out.shape == srgb_src.shape, f"Orientation/size mismatch: {srgb_out.shape} vs {srgb_src.shape}"

        # Compare all 4 patch interiors quantitatively in independent LibRaw sRGB output!
        h_u, w_u = srgb_src.shape[:2]
        max_patch_err = 0.0
        for ry in (h_u // 4, (3 * h_u) // 4):
            for rx in (w_u // 4, (3 * w_u) // 4):
                v_s = np.mean(srgb_src[ry - 10 : ry + 10, rx - 10 : rx + 10], axis=(0, 1)) / 65535.0
                v_o = np.mean(srgb_out[ry - 10 : ry + 10, rx - 10 : rx + 10], axis=(0, 1)) / 65535.0
                max_patch_err = max(max_patch_err, float(np.max(np.abs(v_s - v_o))))
        assert max_patch_err < 0.015, f"Linear DNG color cast detected by LibRaw! max_patch_err={max_patch_err:.4f}"

        # Verify built-in ExifIFD readback INDEPENDENTLY via LibRaw (`rawpy.RawPy.other` / `lens`)
        # AND via binary TIFF ExifIFD parser (even without external exiftool!)
        with rawpy.imread(str(res_dng.output_path)) as r_meta:
            assert abs(float(r_meta.other.shutter_speed) - (1.0 / 125.0)) < 1e-4, f"LibRaw shutter lost: {r_meta.other.shutter_speed}"
            assert abs(float(r_meta.other.aperture) - 2.8) < 0.05, f"LibRaw aperture lost: {r_meta.other.aperture}"
            assert abs(float(r_meta.other.iso_speed) - 800.0) < 1.0, f"LibRaw ISO lost: {r_meta.other.iso_speed}"
            assert abs(float(r_meta.other.focal_length) - 35.0) < 0.1, f"LibRaw focal_length lost: {r_meta.other.focal_length}"
        from unjello.metadata import extract_photo_exif_fields
        ef_back = extract_photo_exif_fields(res_dng.output_path)
        assert "RF 35mm F1.8" in str(ef_back.get("lens_model", "")), f"LensModel lost: {ef_back}"

        # ---- 12b: Nikon Z 30 internal LibRaw `rgb_xyz_matrix` path (NO embedded ColorMatrix1!) ----
        cm_z30 = np.array([[1.0339, -0.3822, -0.0890], [-0.4183, 1.2023, 0.2436], [-0.0671, 0.1638, 0.7049]])
        z30_scene = np.zeros((128, 128, 3), dtype=np.uint16)
        for idx, pcol in enumerate(patches):
            cam = np.clip(cm_z30 @ (M_srgb_to_xyz @ pcol), 0.0, 1.0)
            r0, c0 = (idx // 2) * 64, (idx % 2) * 64
            z30_scene[r0 : r0 + 64, c0 : c0 + 64] = np.rint(cam * 65535.0).astype(np.uint16)
        src_z30 = _write_test_bayer_cfa_dng(
            td / "nikon_z30_internal.dng",
            z30_scene,
            make="NIKON CORPORATION",
            model="NIKON Z 30",
            color_matrix_1=None,
            as_shot_neutral=None,
            orientation=1,
            include_exif_ifd=False,
        )
        with rawpy.imread(str(src_z30)) as r_zsrc:
            z_srgb_src = r_zsrc.postprocess(gamma=(1, 1), no_auto_bright=True, output_bps=16, use_camera_wb=True, output_color=rawpy.ColorSpace.sRGB)
        res_z30 = repair_photo(src_z30, options=PhotoRepairOptions(auto_crop=False))
        with rawpy.imread(str(res_z30.output_path)) as r_zout:
            z_srgb_out = r_zout.postprocess(gamma=(1, 1), no_auto_bright=True, output_bps=16, use_camera_wb=True, output_color=rawpy.ColorSpace.sRGB)
        z_err = float(np.max(np.abs(np.mean(z_srgb_src[16:48, 16:48], axis=(0, 1)) - np.mean(z_srgb_out[16:48, 16:48], axis=(0, 1)))) / 65535.0)
        z_red_err = float(np.max(np.abs(np.mean(z_srgb_src[16:48, 80:112], axis=(0, 1)) - np.mean(z_srgb_out[16:48, 80:112], axis=(0, 1)))) / 65535.0)
        assert max(z_err, z_red_err) < 0.015, f"Nikon Z 30 internal matrix color cast! err={max(z_err, z_red_err):.4f}"

        # ---- 12d-2: PCM audio MOV -> MP4 ALAC fallback + OFX track CSV export ----
        ffmpeg_exe = find_ffmpeg_executable()
        assert ffmpeg_exe is not None
        pcm_mov = td / "nikon_pcm_sim.mov"
        subprocess.run(
            [
                ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=size=192x128:rate=25:duration=0.2",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.2",
                "-c:v", "libx264", "-pix_fmt", "yuvj420p", "-color_range", "pc",
                "-c:a", "pcm_s16le", str(pcm_mov),
            ],
            check=True,
        )
        m_pcm = probe_video(pcm_mov)
        assert m_pcm.audio_codec == "pcm_s16le" and m_pcm.color_range == "pc"
        out_mp4 = td / "nikon_pcm_out.mp4"
        ofx_csv = td / "nikon_pcm_out.unjello_track.csv"
        res_pcm = repair_video(
            pcm_mov,
            output_path=out_mp4,
            options=VideoRepairOptions(readout_ms_override=21.0, output_master_codec="same", export_ofx_track_path=ofx_csv),
        )
        assert out_mp4.exists() and any("ALAC" in w for w in res_pcm.encoder_warnings)
        assert ofx_csv.exists() and "skew_px" in ofx_csv.read_text(encoding="utf-8")
        m_out_pcm = probe_video(out_mp4)
        assert m_out_pcm.color_range == "pc", f"Full-range pc lost! got {m_out_pcm.color_range}"

    print(
        f"[PASS 12] Real LibRaw Bayer->Linear DNG (Canon err={max_patch_err:.5f}, Nikon Z30 err={max(z_err, z_red_err):.5f}, "
        f"Portrait=6 + Built-in ExifIFD OK) | BRAW/R3D Honesty | PCM->ALAC & PC-Range & OFX Track CSV OK"
    )


if __name__ == "__main__":
    test_1_gpu_precision_and_4k_benchmark()
    test_2_gyro_3d_slerp_pan_and_15hz_wobble()
    test_3_visual_2pass_static_to_pan_and_10bit_log()
    test_4_single_photo_keystone_immunity_curved_guides_and_exif()
    test_5_three_frame_burst_and_dng14()
    test_6_hidpi_gui_verification()
    test_7_antiring_vram_tiling_opencl_and_failover()
    test_8_scene_cut_and_nan_guard()
    test_9_noise_suppression_phase_banding_and_high_iso_stability()
    test_10_real_lossless_ffv1_hevc_qsv_and_dng_readback()
    test_11_portrait_rotation_strict_crop_cache_and_gpmf_orin()
    test_12_libraw_bayer_dng_color_exif_pcm_and_cinema_raw()
