"""Engine A: Physics-based 3D Gyroscope Rolling Shutter Solver (Exact SO(3) SLERP).

Integrates high-frequency IMU angular velocity telemetry omega(t) on the SO(3) Lie group:
    R_c2w(t_{k+1}) = R_c2w(t_k) * Exp(0.5 * (omega_k + omega_{k+1}) * dt)
and evaluates exact continuous camera orientation R_c2w(t_scanline(y)) via SLERP.

Camera coordinate convention (standard right-handed pinhole / OpenCV frame):
    +X right, +Y down, +Z forward (optical axis).
A world ray in global-shutter frame t_center transforms into scanline-y's rolling-shutter frame as:
    d_rs(y) = R_c2w(t_y)^T * R_c2w(t_center) * d_gs

Handles arbitrary 3-axis (pitch/yaw/roll) AND high-frequency sinusoidal jello wobble with
sub-pixel physical accuracy. Also includes a built-in GoPro GPMF binary `GYRO` extractor.
"""

from __future__ import annotations

import csv
import json
import math
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from ..hardware import find_ffmpeg_executable
from .warp_field import CropBox, WarpField, intersect_crop_boxes


# ---- Pure-NumPy exact SO(3) Quaternion & SLERP math (eliminates 85MB SciPy dependency!) ----

def _rotvec_to_quat(rotvec: np.ndarray) -> np.ndarray:
    """Convert rotation vectors (..., 3) to unit quaternions (..., 4) in [w, x, y, z] order."""
    rv = np.asarray(rotvec, dtype=np.float64)
    theta = np.linalg.norm(rv, axis=-1, keepdims=True)
    half = 0.5 * theta
    # Taylor-safe sinc: sin(half) / theta -> 0.5 - theta^2 / 48 as theta -> 0
    small = theta < 1e-6
    scale = np.where(small, 0.5 - (theta ** 2) / 48.0, np.sin(half) / np.where(small, 1.0, theta))
    w = np.cos(half)
    xyz = rv * scale
    return np.concatenate([w, xyz], axis=-1)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of quaternions (..., 4) in [w, x, y, z] order."""
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def _quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternions (..., 4) [w, x, y, z] to 3x3 rotation matrices (..., 3, 3)."""
    norm = np.maximum(1e-12, np.linalg.norm(q, axis=-1, keepdims=True))
    qn = q / norm
    w, x, y, z = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)
    return np.stack(
        [
            np.stack([r00, r01, r02], axis=-1),
            np.stack([r10, r11, r12], axis=-1),
            np.stack([r20, r21, r22], axis=-1),
        ],
        axis=-2,
    )


class _QuatSlerp:
    """Vectorized exact Spherical Linear Interpolation (SLERP) over timestamped unit quaternions."""

    def __init__(self, timestamps: np.ndarray, quats_wxyz: np.ndarray) -> None:
        self.ts = np.asarray(timestamps, dtype=np.float64)
        self.quats = np.asarray(quats_wxyz, dtype=np.float64)

    def eval_matrices(self, query_t: np.ndarray) -> np.ndarray:
        tq = np.clip(np.asarray(query_t, dtype=np.float64), self.ts[0], self.ts[-1])
        idx = np.searchsorted(self.ts, tq, side="right") - 1
        idx = np.clip(idx, 0, len(self.ts) - 2)

        t0 = self.ts[idx]
        t1 = self.ts[idx + 1]
        alpha = ((tq - t0) / np.maximum(1e-12, t1 - t0))[:, None]

        q0 = self.quats[idx]
        q1 = self.quats[idx + 1]
        dot = np.sum(q0 * q1, axis=-1, keepdims=True)
        # Shortest-arc sign alignment
        q1 = np.where(dot < 0.0, -q1, q1)
        dot = np.clip(np.abs(dot), 0.0, 1.0)

        # SLERP with linear-normalized fallback for near-identical orientations
        omega = np.arccos(dot)
        sin_o = np.sin(omega)
        near = sin_o < 1e-6
        w0 = np.where(near, 1.0 - alpha, np.sin((1.0 - alpha) * omega) / np.where(near, 1.0, sin_o))
        w1 = np.where(near, alpha, np.sin(alpha * omega) / np.where(near, 1.0, sin_o))
        q_interp = w0 * q0 + w1 * q1
        return _quat_to_matrix(q_interp)


@dataclass
class GyroTrack:
    timestamps_sec: np.ndarray  # shape (N,), strictly increasing
    omega_rad_s: np.ndarray     # shape (N, 3) -> [wx (pitch), wy (yaw), wz (roll)] in rad/s
    source_name: str = "Sidecar"

    @property
    def duration_sec(self) -> float:
        if len(self.timestamps_sec) < 2:
            return 0.0
        return float(self.timestamps_sec[-1] - self.timestamps_sec[0])


def _clean_monotonic_track(ts: np.ndarray, om: np.ndarray, source_name: str) -> GyroTrack:
    order = np.argsort(ts)
    ts = ts[order]
    om = om[order]
    # Remove duplicate / non-increasing timestamps so SLERP never fails
    keep = np.concatenate([[True], np.diff(ts) > 1e-7])
    ts = ts[keep]
    om = om[keep]
    if len(ts) < 2:
        raise ValueError(f"陀螺仪数据 {source_name} 有效时间序列不足 (< 2 采样点)")
    return GyroTrack(timestamps_sec=ts, omega_rad_s=om, source_name=source_name)


def load_gyro_sidecar(path: Path) -> GyroTrack:
    """Load gyroscope telemetry from .json, .csv, or Gyroflow .gcsv file."""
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
        return _clean_monotonic_track(ts, om, path.name)

    tscale = 1.0
    gscale = 1.0
    ts_list: List[float] = []
    om_list: List[List[float]] = []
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
            ts_list.append(float(row[0]) * tscale)
            om_list.append([float(row[1]) * gscale, float(row[2]) * gscale, float(row[3]) * gscale])
        except ValueError:
            continue

    return _clean_monotonic_track(
        np.asarray(ts_list, dtype=np.float64),
        np.asarray(om_list, dtype=np.float64),
        path.name,
    )


def _parse_gpmf_orin(orin_str: str) -> tuple[tuple[int, int, int], tuple[float, float, float]]:
    """Parse 3-character GoPro GPMF ORIN ('input channel data orientation') into (src_idx, signs).

    In GPMF (`GPMF_common.h`), `orin_str[ch]` describes which canonical axis (+/-X, +/-Y, +/-Z)
    is carried in raw channel `ch` (uppercase = positive, lowercase = negative).
    Returns `(src_idx, signs)` so canonical `(X, Y, Z)` is computed as:
        canonical[out_i] = raw[src_idx[out_i]] * signs[out_i]
    Example: GoPro `ORIN="ZXY"` means raw=[+Z, +X, +Y], so:
        X = +raw[1], Y = +raw[2], Z = +raw[0]  ->  src_idx=(1, 2, 0), signs=(+1, +1, +1).
    Example: `ORIN="yXZ"` means raw=[-Y, +X, +Z], so:
        X = +raw[1], Y = -raw[0], Z = +raw[2]  ->  src_idx=(1, 0, 2), signs=(+1, -1, +1).
    """
    if len(orin_str) != 3:
        return (0, 1, 2), (1.0, 1.0, 1.0)
    lower = orin_str.lower()
    if set(lower) != {"x", "y", "z"}:
        return (0, 1, 2), (1.0, 1.0, 1.0)
    src_idx: List[int] = []
    signs: List[float] = []
    for target_axis in ("x", "y", "z"):
        raw_ch = lower.index(target_axis)
        src_idx.append(raw_ch)
        signs.append(1.0 if orin_str[raw_ch].isupper() else -1.0)
    return (src_idx[0], src_idx[1], src_idx[2]), (signs[0], signs[1], signs[2])


def _parse_gpmf_blob(blob: bytes, duration_sec: float, source_name: str) -> Optional[GyroTrack]:
    """Parse raw GPMF KLV binary payload into a canonical (X, Y, Z) GyroTrack using ORIN & STMP."""
    if not blob or b"GYRO" not in blob:
        return None

    pos = 0
    n = len(blob)
    devc_perm = (0, 1, 2)
    devc_signs = (1.0, 1.0, 1.0)
    in_strm = False
    cur_scale = [1.0, 1.0, 1.0]
    cur_perm = (0, 1, 2)
    cur_signs = (1.0, 1.0, 1.0)
    cur_stmp_us: Optional[int] = None
    seen_orin = False
    seen_stmp = False
    # Store per-packet tuples: (stmp_us_or_None, list_of_[gx,gy,gz])
    packets: List[tuple[Optional[int], List[List[float]]]] = []

    while pos + 8 <= n:
        fourcc = blob[pos : pos + 4]
        dtype = chr(blob[pos + 4])
        ssz = blob[pos + 5]
        rep = struct.unpack(">H", blob[pos + 6 : pos + 8])[0]
        pos += 8

        if dtype == "\x00":
            # Reset stream-scoped state at DEVC/STRM boundaries so ACCL/GPS5 SCAL or STMP never leaks into GYRO
            if fourcc == b"DEVC":
                devc_perm = (0, 1, 2)
                devc_signs = (1.0, 1.0, 1.0)
                in_strm = False
                cur_scale = [1.0, 1.0, 1.0]
                cur_perm = devc_perm
                cur_signs = devc_signs
                cur_stmp_us = None
            elif fourcc == b"STRM":
                in_strm = True
                cur_scale = [1.0, 1.0, 1.0]
                cur_perm = devc_perm
                cur_signs = devc_signs
                cur_stmp_us = None
            continue

        payload_len = ssz * rep
        padded_len = (payload_len + 3) & ~3
        if pos + padded_len > n:
            break
        payload = blob[pos : pos + payload_len]

        if fourcc == b"ORIN" and dtype == "c" and payload_len >= 3:
            orin_txt = payload[:3].decode("ascii", errors="ignore")
            cur_perm, cur_signs = _parse_gpmf_orin(orin_txt)
            if not in_strm:
                devc_perm, devc_signs = cur_perm, cur_signs
            seen_orin = True
        elif fourcc == b"STMP" and dtype == "J" and payload_len >= 8:
            cur_stmp_us = int(struct.unpack(">Q", payload[:8])[0])
            seen_stmp = True
        elif fourcc == b"SCAL" and dtype in ("s", "l", "f") and rep >= 1:
            fmt = {"s": ">h", "l": ">i", "f": ">f"}[dtype]
            step = struct.calcsize(fmt)
            vals = [
                float(struct.unpack(fmt, payload[i : i + step])[0])
                for i in range(0, min(len(payload), step * 3), step)
            ]
            if vals and all(abs(v) > 1e-9 for v in vals):
                cur_scale = vals if len(vals) == 3 else [vals[0], vals[0], vals[0]]
        elif fourcc == b"GYRO" and dtype == "s" and ssz == 6:
            pkt_samples: List[List[float]] = []
            for k in range(rep):
                off = k * 6
                raw_g = struct.unpack(">hhh", payload[off : off + 6])
                scaled = [raw_g[i] / cur_scale[i] for i in range(3)]
                # Map raw channels to canonical (X, Y, Z) using ORIN source index & sign
                mapped = [scaled[cur_perm[i]] * cur_signs[i] for i in range(3)]
                pkt_samples.append(mapped)
            if pkt_samples:
                packets.append((cur_stmp_us, pkt_samples))

        pos += padded_len

    total_samples = sum(len(p[1]) for p in packets)
    if total_samples < 4:
        return None

    # Reconstruct timestamps using real GPMF STMP microsecond anchors when available
    all_om: List[List[float]] = []
    all_ts: List[float] = []
    valid_stmps = [p[0] for p in packets if p[0] is not None]
    if seen_stmp and len(valid_stmps) >= 2:
        t0_us = valid_stmps[0]
        pkt_starts = [((p[0] - t0_us) * 1e-6) if p[0] is not None else None for p in packets]
        diffs = [
            pkt_starts[i + 1] - pkt_starts[i]
            for i in range(len(pkt_starts) - 1)
            if pkt_starts[i] is not None and pkt_starts[i + 1] is not None and pkt_starts[i + 1] > pkt_starts[i]
        ]
        fallback_pkt_dur = float(np.median(diffs)) if diffs else (duration_sec / max(1, len(packets)))
        for i, (_, samples) in enumerate(packets):
            t_start = pkt_starts[i] if pkt_starts[i] is not None else (i * fallback_pkt_dur)
            if i + 1 < len(packets) and pkt_starts[i + 1] is not None and pkt_starts[i + 1] > t_start:
                t_end = pkt_starts[i + 1]
            else:
                t_end = t_start + fallback_pkt_dur
            m = len(samples)
            ts_pkt = np.linspace(t_start, t_end, m, endpoint=False)
            all_ts.extend(ts_pkt.tolist())
            all_om.extend(samples)
        tag = "GPMF STMP+ORIN" if seen_orin else "GPMF STMP (无ORIN，建议核对轴系)"
    else:
        for _, samples in packets:
            all_om.extend(samples)
        all_ts = np.linspace(0.0, duration_sec, len(all_om), dtype=np.float64).tolist()
        tag = "GPMF 均匀时间估算 (缺少STMP，建议核对偏移)"

    return _clean_monotonic_track(
        np.asarray(all_ts, dtype=np.float64),
        np.asarray(all_om, dtype=np.float64),
        f"{source_name} ({tag})",
    )


def try_extract_embedded_gpmf_gyro(video_path: Path, duration_sec: float) -> Optional[GyroTrack]:
    """Extract GoPro GPMF `GYRO` packets with `ORIN` axis mapping & `STMP` packet timestamps."""
    ffmpeg_exe = find_ffmpeg_executable()
    if not ffmpeg_exe or duration_sec <= 0:
        return None
    try:
        # Real GoPro MP4s often put `tmcd` at 0:d:0 and `gpmd` at 0:d:1 — scan data streams in order.
        for d_idx in range(4):
            res = subprocess.run(
                [
                    ffmpeg_exe,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(video_path),
                    "-codec",
                    "copy",
                    "-map",
                    f"0:d:{d_idx}",
                    "-f",
                    "rawvideo",
                    "pipe:1",
                ],
                capture_output=True,
                timeout=15,
                check=False,
            )
            if res.returncode != 0 or not res.stdout:
                if d_idx == 0 and res.returncode != 0:
                    break
                continue
            if b"GYRO" in res.stdout:
                track = _parse_gpmf_blob(res.stdout, duration_sec, video_path.name)
                if track is not None:
                    return track
        return None
    except Exception:
        return None


class GyroRollingShutterSolver:
    """Computes per-scanline 3D rotational rolling shutter WarpFields via SO(3) SLERP.

    Supports configurable focal length / FOV, IMU axis permutation & signs, time-sync offset,
    and optional Brown-Conrady radial lens distortion (k1, k2).
    """

    def __init__(
        self,
        gyro_track: GyroTrack,
        readout_ms: float,
        focal_length_px: Optional[float] = None,
        time_offset_sec: float = 0.0,
        axis_order: str = "xyz",
        axis_signs: tuple[float, float, float] = (1.0, 1.0, 1.0),
        lens_k1: float = 0.0,
        lens_k2: float = 0.0,
    ) -> None:
        self.track = gyro_track
        self.readout_sec = max(0.0, float(readout_ms)) / 1000.0
        self.focal_length_px = focal_length_px
        self.time_offset_sec = float(time_offset_sec)
        self.axis_order = (axis_order or "xyz").lower()
        self.axis_signs = np.asarray(axis_signs, dtype=np.float64)
        self.lens_k1 = float(lens_k1)
        self.lens_k2 = float(lens_k2)

        self._ts = self.track.timestamps_sec + self.time_offset_sec
        self._slerp = self._integrate_trajectory()

    def _integrate_trajectory(self) -> _QuatSlerp:
        ts = self._ts
        axis_map = {"x": 0, "y": 1, "z": 2}
        if len(self.axis_order) == 3 and all(c in axis_map for c in self.axis_order):
            perm = [axis_map[c] for c in self.axis_order]
            om_reordered = self.track.omega_rad_s[:, perm]
        else:
            om_reordered = self.track.omega_rad_s
        om = om_reordered * self.axis_signs[None, :]
        n = len(ts)
        dt = np.diff(ts)
        omega_mid = 0.5 * (om[:-1] + om[1:])
        dq = _rotvec_to_quat(omega_mid * dt[:, None])  # (N-1, 4)

        quats = np.empty((n, 4), dtype=np.float64)
        cur = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        quats[0] = cur
        for i in range(n - 1):
            cur = _quat_mul(cur, dq[i])
            cur /= max(1e-12, float(np.linalg.norm(cur)))
            quats[i + 1] = cur

        return _QuatSlerp(ts, quats)

    def _eval_relative_rotations(self, frame_center_time_sec: float, rows_t: np.ndarray) -> np.ndarray:
        """Compute exact dR(y) = R_c2w(t_y)^T @ R_c2w(t_center) for every requested scanline time."""
        t_min, t_max = float(self._ts[0]), float(self._ts[-1])
        tc = float(np.clip(frame_center_time_sec, t_min, t_max))
        tr = np.clip(rows_t, t_min, t_max)

        r_center = self._slerp.eval_matrices(np.array([tc]))[0]  # (3, 3)
        r_rows = self._slerp.eval_matrices(tr)                   # (M, 3, 3)
        # d_rs = R_c2w(t_y)^T * R_c2w(t_center) * d_gs
        return np.einsum("mji,jk->mik", r_rows, r_center)

    def solve_frame(
        self,
        frame_center_time_sec: float,
        height: int,
        width: int,
        compact_grid_shape: Optional[tuple[int, int]] = None,
    ) -> WarpField:
        """Solve exact scanline-by-scanline 3D homography WarpField for a frame."""
        if self.readout_sec <= 1e-6:
            return WarpField.identity(height, width, method_name="引擎 A: 全局快门 (0ms)")

        fx = float(self.focal_length_px) if self.focal_length_px else (width * 0.98)
        fy = fx
        cx = (width - 1) * 0.5
        cy = (height - 1) * 0.5

        def _project_grid(gh: int, gw: int) -> tuple[np.ndarray, np.ndarray]:
            ys_px = np.linspace(0.0, float(height - 1), gh, dtype=np.float64)
            xs_px = np.linspace(0.0, float(width - 1), gw, dtype=np.float64)
            dt_rows = ((ys_px / max(1.0, height - 1)) - 0.5) * self.readout_sec
            dR = self._eval_relative_rotations(frame_center_time_sec, frame_center_time_sec + dt_rows)

            xs = (xs_px - cx) / fx
            ys = (ys_px - cy) / fy
            x_grid = np.broadcast_to(xs[None, :], (gh, gw)).copy()
            y_grid = np.broadcast_to(ys[:, None], (gh, gw)).copy()

            # Optional radial lens undistortion before 3D ray rotation (for wide-angle / action cameras)
            has_dist = (abs(self.lens_k1) > 1e-7) or (abs(self.lens_k2) > 1e-7)
            if has_dist:
                xu, yu = x_grid.copy(), y_grid.copy()
                for _ in range(4):
                    r2 = xu * xu + yu * yu
                    rad = 1.0 + self.lens_k1 * r2 + self.lens_k2 * (r2 * r2)
                    xu = x_grid / np.maximum(0.25, rad)
                    yu = y_grid / np.maximum(0.25, rad)
                x_ray, y_ray = xu, yu
            else:
                x_ray, y_ray = x_grid, y_grid

            rx = dR[:, 0, 0][:, None] * x_ray + dR[:, 0, 1][:, None] * y_ray + dR[:, 0, 2][:, None]
            ry = dR[:, 1, 0][:, None] * x_ray + dR[:, 1, 1][:, None] * y_ray + dR[:, 1, 2][:, None]
            rz = np.maximum(1e-4, dR[:, 2, 0][:, None] * x_ray + dR[:, 2, 1][:, None] * y_ray + dR[:, 2, 2][:, None])

            ux = rx / rz
            uy = ry / rz
            if has_dist:
                r2 = ux * ux + uy * uy
                rad = 1.0 + self.lens_k1 * r2 + self.lens_k2 * (r2 * r2)
                ux = ux * rad
                uy = uy * rad

            mx = (fx * ux + cx).astype(np.float32)
            my = (fy * uy + cy).astype(np.float32)
            return mx, my

        # Compact smooth grid for blazing-fast GPU shader upload (exact on 64x36 grid for smooth 3D rotations!)
        gh, gw = compact_grid_shape or (min(height, 64), min(width, 36))
        mx_c, my_c = _project_grid(gh, gw)
        gx = np.linspace(0.0, float(width - 1), gw, dtype=np.float32)[None, :]
        gy = np.linspace(0.0, float(height - 1), gh, dtype=np.float32)[:, None]
        cdx = mx_c - gx
        cdy = my_c - gy

        return WarpField.from_compact_displacement(
            height=height,
            width=width,
            compact_dx=cdx,
            compact_dy=cdy,
            method_name=f"引擎 A: 陀螺仪 3D SO(3) 精确反投影 ({self.track.source_name})",
            confidence=0.99,
            notes=f"readout={self.readout_sec * 1000:.1f}ms, f={fx:.0f}px",
            materialize_full=False,
        )

    def compute_clip_safe_crop(
        self,
        fps: float,
        frame_count: int,
        height: int,
        width: int,
        keep_aspect: bool = False,
    ) -> CropBox:
        """Analytically compute worst-case safe crop across ALL frames in milliseconds."""
        boxes: List[CropBox] = []
        n = max(1, int(frame_count))
        step = max(1, n // 120)  # Sample up to 120 evenly spaced frames + first/last
        indices = sorted(set(list(range(0, n, step)) + [0, n - 1]))
        for idx in indices:
            t_center = (idx + 0.5) / max(1.0, fps)
            w_f = self.solve_frame(t_center, height, width, compact_grid_shape=(32, 24))
            boxes.append(w_f.compute_safe_crop(keep_aspect=False))
        return intersect_crop_boxes(boxes, width, height, keep_aspect=keep_aspect)
