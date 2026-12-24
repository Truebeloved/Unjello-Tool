"""Camera Sensor Readout Time database lookup engine."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class CameraProfile:
    id: str
    brand: str
    model: str
    aliases: List[str]
    gyro_embedded: bool
    gyro_format: str
    photo_silent_ms: float
    photo_mechanical_ms: float
    video_modes: Dict[str, float]


class CameraDatabase:
    """Loads `data/camera_readout_db.json` and resolves sensor readout time (ms)."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        if db_path is None:
            # Resolve relative to repository root or package location
            candidates = [
                Path(__file__).resolve().parents[2] / "data" / "camera_readout_db.json",
                Path.cwd() / "data" / "camera_readout_db.json",
            ]
            for c in candidates:
                if c.exists():
                    db_path = c
                    break
        self.db_path = db_path
        self.defaults: Dict[str, float] = {
            "video_default_ms": 18.0,
            "photo_silent_default_ms": 30.0,
            "photo_mechanical_default_ms": 4.0,
        }
        self.cameras: List[CameraProfile] = []
        if db_path and db_path.exists():
            self._load(db_path)

    def _load(self, path: Path) -> None:
        raw = json.loads(path.read_text(encoding="utf-8"))
        self.defaults.update(raw.get("defaults", {}))
        self.cameras = [
            CameraProfile(
                id=item["id"],
                brand=item["brand"],
                model=item["model"],
                aliases=list(item.get("aliases", [])),
                gyro_embedded=bool(item.get("gyro_embedded", False)),
                gyro_format=str(item.get("gyro_format", "None")),
                photo_silent_ms=float(item.get("photo_silent_ms", self.defaults["photo_silent_default_ms"])),
                photo_mechanical_ms=float(
                    item.get("photo_mechanical_ms", self.defaults["photo_mechanical_default_ms"])
                ),
                video_modes={k: float(v) for k, v in item.get("video_modes", {}).items()},
            )
            for item in raw.get("cameras", [])
        ]

    def match_camera(self, model_text: Optional[str]) -> Optional[CameraProfile]:
        """Fuzzy match EXIF/container camera model string against known aliases."""
        if not model_text:
            return None
        needle = model_text.strip().lower()
        if not needle:
            return None

        # Exact alias / model match first
        for cam in self.cameras:
            tokens = [cam.model.lower(), cam.id.lower(), *[a.lower() for a in cam.aliases]]
            if needle in tokens:
                return cam

        # Substring match (prefer longest alias match to avoid 'A7' matching 'A7S3' wrongly)
        best: Optional[CameraProfile] = None
        best_len = 0
        for cam in self.cameras:
            tokens = [cam.model.lower(), *[a.lower() for a in cam.aliases]]
            for tok in tokens:
                if len(tok) >= 3 and (tok in needle or needle in tok):
                    if len(tok) > best_len:
                        best = cam
                        best_len = len(tok)
        return best

    def get_video_readout_ms(
        self,
        model_text: Optional[str],
        width: int = 0,
        height: int = 0,
        fps: float = 0.0,
    ) -> tuple[float, str]:
        """Return (readout_ms, source_description)."""
        cam = self.match_camera(model_text)
        if cam is None:
            return self.defaults["video_default_ms"], "默认通用传感器估算"

        modes = cam.video_modes
        if width >= 7000 and "8k" in modes:
            return modes["8k"], f"{cam.brand} {cam.model} (8K)"
        if width >= 5500 and "6k" in modes:
            return modes["6k"], f"{cam.brand} {cam.model} (6K)"
        if fps >= 100 and "4k_120p" in modes:
            return modes["4k_120p"], f"{cam.brand} {cam.model} (4K 120p)"
        if width >= 3600:
            for key in ("4k_ff", "4k", "4k_apsc"):
                if key in modes:
                    return modes[key], f"{cam.brand} {cam.model} ({key})"
        if height <= 1100 and "1080p" in modes:
            return modes["1080p"], f"{cam.brand} {cam.model} (1080p)"

        val = modes.get("default", self.defaults["video_default_ms"])
        return val, f"{cam.brand} {cam.model} (默认视频模式)"

    def get_photo_readout_ms(
        self,
        model_text: Optional[str],
        silent_shutter: bool = True,
    ) -> tuple[float, str]:
        cam = self.match_camera(model_text)
        if cam is None:
            key = "photo_silent_default_ms" if silent_shutter else "photo_mechanical_default_ms"
            mode = "电子/静音快门默认" if silent_shutter else "机械快门默认"
            return self.defaults[key], mode

        if silent_shutter:
            return cam.photo_silent_ms, f"{cam.brand} {cam.model} (电子静音快门)"
        return cam.photo_mechanical_ms, f"{cam.brand} {cam.model} (机械快门)"
