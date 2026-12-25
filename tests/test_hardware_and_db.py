"""Hardware auto-routing, expanded camera readout DB, XML sidecar & fuzzy alias collision tests."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unjello.camera_db import CameraDatabase
from unjello.hardware import probe_hardware
from unjello.metadata import _parse_sony_xavc_xml_sidecar


def test_hardware_probe() -> None:
    prof = probe_hardware()
    assert prof.cpu_count >= 1
    assert prof.ffmpeg_path is not None, "FFmpeg should be resolved (system or bundled imageio-ffmpeg)"
    if not os.environ.get("CI"):
        assert prof.gl_available, "ModernGL GPU context should be available on local hardware"
    assert len(prof.to_rows()) >= 10
    print(f"[PASS] Hardware Probe -> Primary GPU: {prof.primary_gpu_name} | Resampler: {prof.selected_resampler}")


def test_camera_database_expanded_and_collision_safe() -> None:
    db = CameraDatabase()
    assert len(db.cameras) >= 100, f"Expected expanded DB (>=100 profiles), got {len(db.cameras)}"
    assert len(db.brands) >= 20, f"Expected >=20 brands, got {len(db.brands)}: {db.brands}"
    valid_bases = {"published_benchmark", "global_shutter_spec", "shared_sensor_group", "approximate_estimate"}
    for c in db.cameras:
        assert c.basis in valid_bases, f"Invalid basis on {c.id}: {c.basis}"
        assert c.source_ref, f"Missing source_ref on {c.id}"

    # Multi-FPS & Multi-Resolution accuracy (Sony A7M4 4K24 FF vs 4K60 APS-C crop)
    ms_24, src_24 = db.get_video_readout_ms("ILCE-7M4", width=3840, height=2160, fps=24)
    ms_60, src_60 = db.get_video_readout_ms("ILCE-7M4", width=3840, height=2160, fps=60)
    assert abs(ms_24 - 26.8) < 0.1 and "Alpha 7 IV" in src_24
    assert abs(ms_60 - 12.9) < 0.1 and "4K 60p" in src_60

    # High-frame-rate FX3 4K 120p vs 4K 24p
    ms_fx3_24, _ = db.get_video_readout_ms("ILME-FX3", width=3840, height=2160, fps=24)
    ms_fx3_120, _ = db.get_video_readout_ms("ILME-FX3", width=3840, height=2160, fps=120)
    assert abs(ms_fx3_24 - 8.7) < 0.1 and abs(ms_fx3_120 - 4.4) < 0.1

    # Global Shutter cameras (0.0ms)
    for gs_name in ("ILCE-9M3", "RED KOMODO 6K", "V-RAPTOR [X]"):
        ms_gs, _ = db.get_video_readout_ms(gs_name, width=3840, height=2160, fps=60)
        assert ms_gs == 0.0, f"{gs_name} should be Global Shutter 0.0ms, got {ms_gs}"

    # Alias collision safety: Canon EOS R5 vs EOS R50 vs EOS R5 Mark II vs EOS R5 C!
    assert db.match_camera("Canon EOS R5").id == "canon_r5"  # type: ignore
    assert db.match_camera("Canon EOS R50").id == "canon_r50"  # type: ignore
    assert db.match_camera("Canon EOS R5 Mark II").id == "canon_r5m2"  # type: ignore
    assert db.match_camera("Canon EOS R5 C").id == "canon_r5c"  # type: ignore

    # Cross-brand coverage check (Nikon, Fuji, Panasonic, Blackmagic, ARRI, DJI, GoPro, Apple, Leica, Hasselblad, Ricoh)
    for model_str, expected_brand in [
        ("NIKON Z 6_3", "Nikon"),
        ("FUJIFILM X-H2S", "Fujifilm"),
        ("DC-S5M2X", "Panasonic"),
        ("Blackmagic PYXIS 6K", "Blackmagic"),
        ("ARRI ALEXA 35", "ARRI"),
        ("DJI OsmoPocket3", "DJI"),
        ("HERO13 Black", "GoPro"),
        ("iPhone 16 Pro Max", "Apple"),
        ("LEICA Q3", "Leica"),
        ("X2D 100C", "Hasselblad"),
        ("RICOH GR IIIx", "Ricoh"),
        ("Xiaomi 15 Ultra", "Xiaomi"),
        ("HUAWEI Pura 70 Ultra", "Huawei"),
    ]:
        matched = db.match_camera(model_str)
        assert matched is not None and matched.brand == expected_brand, (
            f"Failed matching {model_str}: got {matched}"
        )

    # Search & Brand filtering
    assert len(db.search(brand="Sony")) >= 20
    assert any(c.id == "dji_pocket3" for c in db.search(query="pocket3"))

    # User custom camera JSON overlay test
    with tempfile.TemporaryDirectory() as tmp:
        custom_p = Path(tmp) / "custom_cameras.json"
        custom_p.write_text(
            json.dumps(
                {
                    "cameras": [
                        {
                            "id": "custom_cine_9k",
                            "brand": "CustomLab",
                            "model": "CinePro 9K",
                            "aliases": ["CINEPRO-9K"],
                            "photo_silent_ms": 9.9,
                            "video_modes": {"default": 7.7},
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        db2 = CameraDatabase(custom_db_path=custom_p)
        ms_c, _ = db2.get_video_readout_ms("CINEPRO-9K", 3840, 2160, 24)
        assert abs(ms_c - 7.7) < 1e-3

        # Sony XAVC XML sidecar parsing test
        mp4_fake = Path(tmp) / "C0042.MP4"
        mp4_fake.write_bytes(b"")
        xml_sidecar = Path(tmp) / "C0042M01.XML"
        xml_sidecar.write_text(
            '<NonRealTimeMeta><Device manufacturer="Sony" modelName="ILME-FX3"/>'
            '<Item name="CaptureGammaEquation" value="s-log3-cine"/></NonRealTimeMeta>',
            encoding="utf-8",
        )
        parsed = _parse_sony_xavc_xml_sidecar(mp4_fake)
        assert parsed["model"] == "ILME-FX3" and parsed["gamma"] == "s-log3-cine"

    print(
        f"[PASS] Expanded Camera Readout DB Verified | {len(db.cameras)} profiles across "
        f"{len(db.brands)} brands ({', '.join(db.brands[:8])}...) + Sony XML & custom JSON overlay OK"
    )


def test_cli_help_commands() -> None:
    import io
    from contextlib import redirect_stdout
    from unjello.cli import main as cli_main

    for argv in (["--help"], ["repair", "--help"], ["probe", "--help"], ["cameras", "--help"]):
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                cli_main(argv)
        except SystemExit as exc:
            assert exc.code == 0, f"CLI {argv} exited with {exc.code}"
        assert "usage:" in buf.getvalue().lower()
    print("[PASS] CLI Help Smoke Test Verified (all subcommands render without argparse format errors)")


if __name__ == "__main__":
    test_hardware_probe()
    test_camera_database_expanded_and_collision_safe()
    test_cli_help_commands()
