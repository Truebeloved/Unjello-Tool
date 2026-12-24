"""Hardware auto-routing and camera readout database verification tests."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unjello.camera_db import CameraDatabase
from unjello.hardware import probe_hardware


def test_hardware_probe() -> None:
    prof = probe_hardware()
    assert prof.cpu_count >= 1
    assert prof.ffmpeg_path is not None, "FFmpeg should be resolved (system or bundled imageio-ffmpeg)"
    assert prof.gl_available, "ModernGL GPU context should be available on this machine"
    assert len(prof.to_rows()) >= 10
    print(f"[PASS] Hardware Probe -> Primary GPU: {prof.primary_gpu_name} | Resampler: {prof.selected_resampler}")


def test_camera_database() -> None:
    db = CameraDatabase()
    assert len(db.cameras) >= 20

    ms, src = db.get_video_readout_ms("ILCE-7M4", width=3840, height=2160, fps=24)
    assert abs(ms - 26.8) < 0.1, f"Unexpected A7M4 4K readout: {ms}"
    assert "Alpha 7 IV" in src

    ms_fx3, _ = db.get_video_readout_ms("ILME-FX3", width=3840, height=2160, fps=24)
    assert abs(ms_fx3 - 8.7) < 0.1

    ms_gs, _ = db.get_video_readout_ms("ILCE-9M3", width=3840, height=2160, fps=60)
    assert ms_gs == 0.0, "Sony A9 III is Global Shutter (0.0ms)"

    ms_photo, _ = db.get_photo_readout_ms("Canon EOS R5", silent_shutter=True)
    assert abs(ms_photo - 16.3) < 0.1
    print(f"[PASS] Camera Readout DB ({len(db.cameras)} cameras verified)")


if __name__ == "__main__":
    test_hardware_probe()
    test_camera_database()
