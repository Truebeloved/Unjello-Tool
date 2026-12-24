"""Engine A: Physics-based 3D Gyroscope Rolling Shutter Solver.

Uses camera IMU angular velocity telemetry (rad/s) + exact sensor readout time (ms)
to integrate camera orientation R(t) in SO(3) and compute per-scanline homographies
H(y) = K * R(t_scanline(y)) * R(t_center)^T * K^-1.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation

from .warp_field import WarpField


@dataclass
class GyroTrack:
    timestamps_sec: np.ndarray  # shape (N,), monotonically increasing
    omega_rad_s: np.ndarray     # shape (N, 3) -> [wx (pitch), wy (yaw), wz (roll)] in rad/s
    source_name: str = "Sidecar"

    @property
    def duration_sec(self) -> float:
        if len(self.timestamps_sec) < 2:
            return 0.0
        return float(self.timestamps_sec[-1] - self.timestamps_sec[0])


def load_gyro_sidecar(path: Path) -> GyroTrack:
    """Load gyroscope telemetry from .json, .csv, or Gyroflow .gcsv file.

    Supported formats:
      - JSON: {"samples": [{"t": 0.0, "gx": 0.0, "gy": 0.5, "gz": 0.0}, ...], "unit": "rad/s"|"deg/s"}
      - CSV / GCSV: columns `t,gx,gy,gz` (auto-detects Gyroflow GCSV `gscale`/`tscale` headers)
    """
    ext = path.suffix.lower()
    if ext == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        unit = str(data.get("unit", "rad/s")).lower()
        scale = math.pi / 180.0 if "deg" in unit else 1.0
        samples = data.get("samples", data if isinstance(data, list) else [])
        ts = np.array([float(s["t"]) for s in samples], dtype=np.float64)
        om = np.array(
            [[float(s["gx"]) * scale, float(s["gy"]) * scale, float(s["gz"]) * scale] for s in samples],
            dtype=np.float64,
        )
        return GyroTrack(timestamps_sec=ts, omega_rad_s=om, source_name=path.name)

    # CSV or Gyroflow GCSV
    tscale = 1.0
    gscale = 1.0
    ts_list = []
    om_list = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    data_start = 0
    for idx, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith("tscale,"):
            tscale = float(line.split(",")[1])
        elif low.startswith("gscale,"):
            gscale = float(line.split(",")[1])
        elif low.startswith("t,gx,gy,gz") or low.startswith("time,"):
            data_start = idx + 1
            break
        elif line[0].isdigit() or line[0] == "-":
            data_start = idx
            break

    reader = csv.reader(lines[data_start:])
    for row in reader:
        if len(row) < 4:
            continue
        try:
            t_val = float(row[0]) * tscale
            gx = float(row[1]) * gscale
            gy = float(row[2]) * gscale
            gz = float(row[3]) * gscale
            ts_list.append(t_val)
            om_list.append([gx, gy, gz])
        except ValueError:
            continue

    if len(ts_list) < 2:
        raise ValueError(f"陀螺仪文件 {path.name} 中未解析到足够的有效采样点")

    return GyroTrack(
        timestamps_sec=np.asarray(ts_list, dtype=np.float64),
        omega_rad_s=np.asarray(om_list, dtype=np.float64),
        source_name=path.name,
    )


class GyroRollingShutterSolver:
    """Computes exact per-scanline 3D rotational rolling shutter correction WarpFields."""

    def __init__(
        self,
        gyro_track: GyroTrack,
        readout_ms: float,
        focal_length_px: Optional[float] = None,
        time_offset_sec: float = 0.0,
    ) -> None:
        self.track = gyro_track
        self.readout_sec = max(0.0, float(readout_ms)) / 1000.0
        self.focal_length_px = focal_length_px
        self.time_offset_sec = float(time_offset_sec)

    def _sample_omega(self, t_sec: np.ndarray) -> np.ndarray:
        """Linearly interpolate 3-axis angular velocity at arbitrary timestamps."""
        ts = self.track.timestamps_sec + self.time_offset_sec
        wx = np.interp(t_sec, ts, self.track.omega_rad_s[:, 0])
        wy = np.interp(t_sec, ts, self.track.omega_rad_s[:, 1])
        wz = np.interp(t_sec, ts, self.track.omega_rad_s[:, 2])
        return np.stack([wx, wy, wz], axis=-1)

    def solve_frame(self, frame_center_time_sec: float, height: int, width: int) -> WarpField:
        """Solve exact scanline-by-scanline homography WarpField for a frame."""
        if self.readout_sec <= 1e-6:
            return WarpField.identity(height, width, method_name="引擎 A: 全局快门 (0ms)")

        # Default ~35mm full-frame equivalent FOV (~54 deg horizontal) if focal length unknown
        fx = float(self.focal_length_px) if self.focal_length_px else (width * 0.98)
        fy = fx
        cx = (width - 1) * 0.5
        cy = (height - 1) * 0.5

        rows = np.arange(height, dtype=np.float64)
        # Scanline time offset relative to frame center row
        dt_rows = ((rows / max(1.0, height - 1)) - 0.5) * self.readout_sec
        t_rows = frame_center_time_sec + dt_rows

        # Integrate angular velocity from frame center outward to each scanline
        # Using midpoint quadrature over the scanline interval for sub-pixel SO(3) accuracy
        mid_t = frame_center_time_sec + 0.5 * dt_rows
        omega_mid = self._sample_omega(mid_t)  # (H, 3)
        rot_vecs = omega_mid * dt_rows[:, None]  # (H, 3) rotation vector from center -> row y

        # Convert per-row rotation vectors to 3x3 rotation matrices R(y)
        # Destination (global shutter) ray d_gs -> Source (rolling shutter at row y) ray d_rs = R(y) * d_gs
        R_rows = Rotation.from_rotvec(rot_vecs).as_matrix()  # (H, 3, 3)

        # Project normalized camera rays for every pixel (x, y)
        xs = (np.arange(width, dtype=np.float64) - cx) / fx  # (W,)
        ys = (rows - cy) / fy                                # (H,)

        # Vectorized ray rotation:
        # For row y, ray = [x, ys[y], 1]^T
        # src_ray_x = R00*x + R01*ys[y] + R02
        # src_ray_y = R10*x + R11*ys[y] + R12
        # src_ray_z = R20*x + R21*ys[y] + R22
        r00 = R_rows[:, 0, 0][:, None]
        r01 = R_rows[:, 0, 1][:, None]
        r02 = R_rows[:, 0, 2][:, None]
        r10 = R_rows[:, 1, 0][:, None]
        r11 = R_rows[:, 1, 1][:, None]
        r12 = R_rows[:, 1, 2][:, None]
        r20 = R_rows[:, 2, 0][:, None]
        r21 = R_rows[:, 2, 1][:, None]
        r22 = R_rows[:, 2, 2][:, None]

        x_grid = xs[None, :]
        y_col = ys[:, None]

        rx = r00 * x_grid + r01 * y_col + r02
        ry = r10 * x_grid + r11 * y_col + r12
        rz = np.maximum(1e-4, r20 * x_grid + r21 * y_col + r22)

        map_x = (fx * (rx / rz) + cx).astype(np.float32)
        map_y = (fy * (ry / rz) + cy).astype(np.float32)

        return WarpField(
            map_x=map_x,
            map_y=map_y,
            method_name=f"引擎 A: 陀螺仪 3D 物理反投影 ({self.track.source_name})",
            confidence=0.99,
            notes=f"readout={self.readout_sec * 1000:.1f}ms, f={fx:.0f}px",
        )
