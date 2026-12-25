"""Camera Sensor Readout Time database lookup engine with fuzzy matching & user custom DB support."""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


def _norm_token(text: str) -> str:
    """Normalize camera identifiers by lowercasing and collapsing spaces/hyphens/underscores."""
    return re.sub(r"[\s\-_/]+", "", (text or "").strip().lower())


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
    sensor: str = ""
    basis: str = "approximate_estimate"
    source_ref: str = ""

    @property
    def display_name(self) -> str:
        return f"{self.brand} {self.model}"

    @property
    def basis_label(self) -> str:
        return {
            "published_benchmark": "公开实测参考",
            "global_shutter_spec": "全局快门规格",
            "shared_sensor_group": "同传感器族估算",
            "approximate_estimate": "经验近似初值",
        }.get(self.basis, self.basis)

    def video_modes_summary(self) -> str:
        parts = [f"{k}:{v:.1f}ms" for k, v in self.video_modes.items() if k != "default"]
        if not parts:
            parts = [f"默认:{self.video_modes.get('default', 18.0):.1f}ms"]
        return " | ".join(parts)


class CameraDatabase:
    """Loads `data/camera_readout_db.json` + optional user `custom_cameras.json` overlays."""

    def __init__(self, db_path: Optional[Path] = None, custom_db_path: Optional[Path] = None) -> None:
        if db_path is None:
            candidates = []
            if getattr(sys, "frozen", False):
                meipass = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
                candidates.append(meipass / "data" / "camera_readout_db.json")
                candidates.append(Path(sys.executable).parent / "data" / "camera_readout_db.json")
            candidates.extend(
                [
                    Path(__file__).resolve().parents[2] / "data" / "camera_readout_db.json",
                    Path.cwd() / "data" / "camera_readout_db.json",
                ]
            )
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
        self._by_id: Dict[str, CameraProfile] = {}

        if db_path and db_path.exists():
            self._load_file(db_path)

        # Auto-merge user custom camera profiles (project data/ or ~/.unjello/custom_cameras.json)
        custom_candidates = []
        if custom_db_path is not None:
            custom_candidates.append(custom_db_path)
        if db_path is not None:
            custom_candidates.append(db_path.parent / "custom_cameras.json")
        custom_candidates.append(Path.home() / ".unjello" / "custom_cameras.json")

        for cp in custom_candidates:
            if cp.exists() and cp.is_file():
                try:
                    self._load_file(cp)
                except Exception:
                    pass

    def _load_file(self, path: Path) -> None:
        raw = json.loads(path.read_text(encoding="utf-8"))
        self.defaults.update(raw.get("defaults", {}))
        for item in raw.get("cameras", []):
            prof = CameraProfile(
                id=str(item["id"]),
                brand=str(item["brand"]),
                model=str(item["model"]),
                sensor=str(item.get("sensor", "")),
                basis=str(item.get("basis", "approximate_estimate")),
                source_ref=str(item.get("source_ref", "")),
                aliases=list(item.get("aliases", [])),
                gyro_embedded=bool(item.get("gyro_embedded", False)),
                gyro_format=str(item.get("gyro_format", "None")),
                photo_silent_ms=float(item.get("photo_silent_ms", self.defaults["photo_silent_default_ms"])),
                photo_mechanical_ms=float(
                    item.get("photo_mechanical_ms", self.defaults["photo_mechanical_default_ms"])
                ),
                video_modes={k: float(v) for k, v in item.get("video_modes", {}).items()},
            )
            if prof.id in self._by_id:
                idx = next(i for i, c in enumerate(self.cameras) if c.id == prof.id)
                self.cameras[idx] = prof
            else:
                self.cameras.append(prof)
            self._by_id[prof.id] = prof

    @property
    def brands(self) -> List[str]:
        return sorted({c.brand for c in self.cameras})

    def search(self, query: str = "", brand: str = "") -> List[CameraProfile]:
        """Filter cameras by brand and/or free-text query across model, aliases, sensor, gyro."""
        q = (query or "").strip().lower()
        q_norm = _norm_token(query)
        b = (brand or "").strip().lower()
        out: List[CameraProfile] = []
        for c in self.cameras:
            if b and b != "全部" and c.brand.lower() != b:
                continue
            if not q:
                out.append(c)
                continue
            hay = " ".join([c.brand, c.model, c.sensor, c.gyro_format, *c.aliases]).lower()
            hay_norm = _norm_token(hay)
            if q in hay or (q_norm and q_norm in hay_norm):
                out.append(c)
        return out

    def get_by_id(self, cam_id: str) -> Optional[CameraProfile]:
        return self._by_id.get(cam_id)

    def match_camera(self, model_text: Optional[str]) -> Optional[CameraProfile]:
        """Robust normalized match against EXIF/QuickTime/XAVC/container camera identifiers.

        Prefers exact normalized alias match first, then longest boundary-safe substring match
        so short codes like 'R5' never collide falsely with 'R50' or 'R5 Mark II'!
        """
        if not model_text:
            return None
        raw_needle = model_text.strip().lower()
        norm_needle = _norm_token(model_text)
        if not norm_needle:
            return None

        # Pass 1: Exact normalized match
        for cam in self.cameras:
            tokens = [cam.id, cam.model, f"{cam.brand} {cam.model}", *cam.aliases]
            for tok in tokens:
                if _norm_token(tok) == norm_needle:
                    return cam

        # Pass 2: Longest token match (respecting alphanumeric token boundaries when possible!)
        best: Optional[CameraProfile] = None
        best_score = (0, 0)  # (boundary_match_flag, normalized_token_length)
        for cam in self.cameras:
            tokens = [cam.model, f"{cam.brand} {cam.model}", *cam.aliases]
            for tok in tokens:
                t_raw = tok.strip().lower()
                t_norm = _norm_token(tok)
                if len(t_norm) < 2:
                    continue
                # Word-boundary regex match on raw text (prevents 'r5' matching 'r50' or 'a7' matching 'a7s3')
                pattern = r"(?<![a-z0-9])" + re.escape(t_raw) + r"(?![a-z0-9])"
                if re.search(pattern, raw_needle):
                    score = (2, len(t_norm))
                    if score > best_score:
                        best = cam
                        best_score = score
                elif len(t_norm) >= 4 and (t_norm in norm_needle or norm_needle in t_norm):
                    score = (1, len(t_norm))
                    if score > best_score:
                        best = cam
                        best_score = score
        return best

    def get_video_readout_ms(
        self,
        model_text: Optional[str],
        width: int = 0,
        height: int = 0,
        fps: float = 0.0,
    ) -> tuple[float, str]:
        """Resolve exact readout_ms using camera model + resolution (12K/8K/6K/5.3K/4K/1080p) + FPS."""
        cam = self.match_camera(model_text)
        if cam is None:
            return self.defaults["video_default_ms"], "默认通用传感器估算"

        modes = cam.video_modes
        long_edge = max(int(width), int(height))

        if long_edge >= 11000 and "12k" in modes:
            return modes["12k"], f"{cam.display_name} (12K)"
        if long_edge >= 7000 and "8k" in modes:
            return modes["8k"], f"{cam.display_name} (8K)"
        if long_edge >= 5800 and "6k" in modes:
            return modes["6k"], f"{cam.display_name} (6K)"
        if long_edge >= 5000:
            for key in ("5.7k", "5.3k", "5.1k", "5k", "6k"):
                if key in modes:
                    return modes[key], f"{cam.display_name} ({key.upper()})"
        if long_edge >= 3500:
            if fps >= 95 and "4k_120p" in modes:
                return modes["4k_120p"], f"{cam.display_name} (4K 120p)"
            if 48 <= fps < 95 and "4k_60p" in modes:
                return modes["4k_60p"], f"{cam.display_name} (4K 60p)"
            for key in ("4k_ff", "4k", "4k_apsc"):
                if key in modes:
                    return modes[key], f"{cam.display_name} ({key})"
        if 2400 <= long_edge < 3500 and "2.7k" in modes:
            return modes["2.7k"], f"{cam.display_name} (2.7K)"
        if 0 < long_edge <= 2100:
            if fps >= 95 and "1080p_120p" in modes:
                return modes["1080p_120p"], f"{cam.display_name} (1080p 120p)"
            if "1080p" in modes:
                return modes["1080p"], f"{cam.display_name} (1080p)"

        val = modes.get("default", self.defaults["video_default_ms"])
        return val, f"{cam.display_name} (默认视频模式)"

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
            return cam.photo_silent_ms, f"{cam.display_name} (电子静音快门)"
        return cam.photo_mechanical_ms, f"{cam.display_name} (机械快门)"
