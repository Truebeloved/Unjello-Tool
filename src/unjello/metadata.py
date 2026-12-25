"""Media inspection, Log/Color/Gyro telemetry detection, Burst grouping, and metadata preservation."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import ExifTags, Image

from .camera_db import CameraDatabase
from .hardware import find_ffmpeg_executable

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mxf", ".mkv", ".avi", ".mts", ".m2ts"}
PROPRIETARY_CINEMA_RAW_EXTENSIONS = {".braw", ".r3d"}
STANDARD_PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}
RAW_PHOTO_EXTENSIONS = {
    ".dng",
    ".arw",
    ".cr2",
    ".cr3",
    ".nef",
    ".nrw",
    ".raf",
    ".rw2",
    ".orf",
    ".pef",
    ".srw",
    ".iiq",
}
PHOTO_EXTENSIONS = STANDARD_PHOTO_EXTENSIONS | RAW_PHOTO_EXTENSIONS


def classify_media_type(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in PROPRIETARY_CINEMA_RAW_EXTENSIONS:
        return "cinema_raw"
    if ext in VIDEO_EXTENSIONS:
        return "video"
    if ext in RAW_PHOTO_EXTENSIONS:
        return "raw_photo"
    if ext in STANDARD_PHOTO_EXTENSIONS:
        return "photo"
    return "unknown"


@dataclass
class VideoMetadata:
    path: Path
    width: int = 0
    height: int = 0
    fps: float = 30.0
    duration_sec: float = 0.0
    frame_count: int = 0
    codec_name: str = ""
    pix_fmt: str = ""
    bit_depth: int = 8
    rotation_deg: float = 0.0
    color_space: str = ""
    color_transfer: str = ""
    color_primaries: str = ""
    color_range: str = ""
    log_profile: str = "标准 / Rec.709"
    has_audio: bool = False
    audio_codec: str = ""
    camera_model: str = ""
    has_gyro: bool = False
    gyro_source: str = "无"
    gyro_sidecar_path: Optional[Path] = None
    readout_ms: float = 18.0
    readout_source: str = ""
    recommended_engine: str = "引擎 B: 多帧视觉光流 / AI"
    raw_info_text: str = ""


@dataclass
class PhotoMetadata:
    path: Path
    is_raw: bool = False
    is_proprietary_raw: bool = False
    format_name: str = ""
    width: int = 0
    height: int = 0
    camera_make: str = ""
    camera_model: str = ""
    focal_length_mm: Optional[float] = None
    exposure_time: str = ""
    timestamp_sec: Optional[float] = None
    datetime_str: str = ""
    readout_ms: float = 30.0
    readout_source: str = ""
    burst_group_id: Optional[str] = None
    burst_neighbors: List[Path] = field(default_factory=list)
    recommended_engine: str = "单图几何 / AI 位移场"
    output_extension: str = ""
    exif_summary: Dict[str, str] = field(default_factory=dict)


def _detect_sidecar_gyro(video_path: Path) -> Optional[Path]:
    """Look for companion gyro files (e.g. clip.gyro.csv, clip.csv, clip.gcsv, clip.gyro.json)."""
    stem = video_path.with_suffix("")
    candidates = [
        Path(f"{stem}.gyro.json"),
        Path(f"{stem}.gyro.csv"),
        Path(f"{stem}.gcsv"),
        Path(f"{stem}.csv"),
        Path(f"{stem}_gyro.json"),
    ]
    for c in candidates:
        if c.exists() and c.is_file():
            return c
    return None


def _parse_sony_xavc_xml_sidecar(video_path: Path) -> Dict[str, str]:
    """Parse Sony XAVC companion XML sidecar (e.g. C0001M01.XML next to C0001.MP4)."""
    info: Dict[str, str] = {}
    candidates = [
        video_path.with_name(f"{video_path.stem}M01.XML"),
        video_path.with_name(f"{video_path.stem}M01.xml"),
        video_path.with_suffix(".XML"),
        video_path.with_suffix(".xml"),
    ]
    for xml_p in candidates:
        if not xml_p.exists() or not xml_p.is_file():
            continue
        try:
            text = xml_p.read_text(encoding="utf-8", errors="ignore")
            m_dev = re.search(r'modelName\s*=\s*"([^"]+)"', text)
            if m_dev:
                info["model"] = m_dev.group(1).strip()
            m_mfg = re.search(r'manufacturer\s*=\s*"([^"]+)"', text)
            if m_mfg:
                info["make"] = m_mfg.group(1).strip()
            m_gamma = re.search(r'name\s*=\s*"CaptureGammaEquation"\s+value\s*=\s*"([^"]+)"', text)
            if m_gamma:
                info["gamma"] = m_gamma.group(1).strip()
            m_prim = re.search(r'name\s*=\s*"CaptureColorPrimaries"\s+value\s*=\s*"([^"]+)"', text)
            if m_prim:
                info["primaries"] = m_prim.group(1).strip()
            if info:
                return info
        except Exception:
            continue
    return info


def _scan_container_camera_model(video_path: Path) -> str:
    """Scan MP4/MOV/MXF header & tail metadata atoms for embedded camera model identifiers."""
    patterns = [
        rb'modelName="([A-Za-z0-9\-\s_]{3,40})"',
        rb"\b(ILCE-[A-Za-z0-9]{2,8}|ILME-[A-Za-z0-9]{2,8}|PXW-FX\d+[A-Z]?|ZV-E\d+(?:M\d)?)\b",
        rb"\b(HERO\d{1,2}\s+Black)\b",
        rb"\b(Canon\s+EOS\s+[A-Za-z0-9\s]{1,18}|EOS\s+R\d+[A-Za-z0-9\s]{0,10}|EOS\s+C\d{2,3})\b",
        rb"\b(NIKON\s+Z\s*[0-9f_]{1,6})\b",
        rb"\b(DC-(?:S5M2X?|S1H?|S9|GH[567]M?\d?|G9M2|BS1H|BGH1))\b",
        rb"\b(FUJIFILM\s+X-[A-Za-z0-9]{2,6}|GFX100[A-Za-z0-9\s]{0,6})\b",
        rb"\b(Blackmagic\s+(?:Pocket\s+Cinema\s+Camera|Cinema\s+Camera|PYXIS|URSA)[^\\x00]{0,24})",
        rb"\b(DJI\s*(?:Osmo\s*Pocket\s*\d|OsmoPocket\d|Osmo\s*Action\s*\d(?:\s*Pro)?|Mavic\s*\d(?:\s*Pro)?|Mini\s*\d\s*Pro|Air\s*\dS?|Avata\s*\d?))\b",
        rb"\b(Insta360\s+(?:Ace\s+Pro\s*2?|X[345]|GO\s*3S?))\b",
        rb"\b(iPhone\s+\d{2}\s+Pro(?:\s+Max)?)\b",
    ]
    try:
        size = video_path.stat().st_size
        chunks: List[bytes] = []
        with open(video_path, "rb") as f:
            chunks.append(f.read(min(size, 512 * 1024)))
            if size > 1024 * 1024:
                f.seek(max(0, size - 512 * 1024))
                chunks.append(f.read(512 * 1024))
        blob = b"".join(chunks)
        for pat in patterns:
            m = re.search(pat, blob)
            if m:
                found = m.group(1).decode("utf-8", errors="ignore").strip(" \x00\r\n")
                if len(found) >= 3:
                    return found
    except Exception:
        pass
    return ""


def _scan_container_gyro_tags(video_path: Path) -> Tuple[bool, str]:
    """Scan container header/tail bytes for well-known embedded IMU telemetry FourCC tags."""
    markers = [
        (b"rtmd", "Sony RTMD 陀螺仪轨"),
        (b"gpmd", "GoPro GPMF 陀螺仪轨"),
        (b"djmd", "DJI IMU 陀螺仪轨"),
        (b"camm", "CAMM 相机运动元数据轨"),
        (b"Gyro", "内嵌 Gyro 元数据"),
    ]
    try:
        size = video_path.stat().st_size
        chunks: List[bytes] = []
        with open(video_path, "rb") as f:
            chunks.append(f.read(min(size, 512 * 1024)))
            if size > 1024 * 1024:
                f.seek(max(0, size - 512 * 1024))
                chunks.append(f.read(512 * 1024))
        blob = b"".join(chunks)
        for sig, label in markers:
            if sig in blob:
                return True, label
    except Exception:
        pass
    return False, "无"


def _infer_log_profile(
    stderr_text: str,
    color_trc: str,
    color_primaries: str,
    pix_fmt: str,
) -> str:
    lower = stderr_text.lower()
    if "slog3" in lower or "s-log3" in lower:
        return "Sony S-Log3"
    if "slog2" in lower or "s-log2" in lower:
        return "Sony S-Log2"
    if "clog3" in lower or "c-log3" in lower:
        return "Canon Log 3"
    if "clog" in lower or "c-log" in lower:
        return "Canon Log"
    if "v-log" in lower or "vlog" in lower:
        return "Panasonic V-Log"
    if "n-log" in lower or "nlog" in lower:
        return "Nikon N-Log"
    if "f-log2" in lower:
        return "Fujifilm F-Log2"
    if "f-log" in lower or "flog" in lower:
        return "Fujifilm F-Log"
    if "d-log" in lower or "dlog" in lower:
        return "DJI D-Log"
    if "arib-std-b67" in color_trc.lower():
        return "HLG (Rec.2100)"
    if "smpte2084" in color_trc.lower():
        return "PQ / HDR10 (ST.2084)"
    if "10le" in pix_fmt or "10be" in pix_fmt or "12le" in pix_fmt:
        if "bt2020" in color_primaries.lower():
            return "10-bit 广色域 (BT.2020 / 疑似 Log)"
        return "10-bit 高动态范围"
    return "标准 / Rec.709"


def _bit_depth_from_pix_fmt(pix_fmt: str) -> int:
    if "12" in pix_fmt or "16" in pix_fmt:
        return 12 if "12" in pix_fmt else 16
    if "10" in pix_fmt or "p010" in pix_fmt:
        return 10
    return 8


def _parse_rotation_from_ffmpeg_info(info: str) -> float:
    """Parse stream Display Matrix / legacy rotate angle across FFmpeg 4..9 output formats.

    Matches both FFmpeg <=7 (`displaymatrix: rotation of 90.00 degrees`) and
    FFmpeg 8/9+ (`Side data: Display Matrix: rotation of 90.00 degrees`).
    """
    m_dm = re.search(
        r"display\s*matrix\s*:\s*rotation\s+of\s+([-+]?\d+(?:\.\d+)?)\s+degrees",
        info,
        re.IGNORECASE,
    )
    if m_dm:
        return float(m_dm.group(1))
    m_rot = re.search(r"(?im)^\s*rotate\s*:\s*([-+]?\d+(?:\.\d+)?)\s*$", info)
    if m_rot:
        return float(m_rot.group(1))
    return 0.0


def probe_video(path: Path, db: Optional[CameraDatabase] = None) -> VideoMetadata:
    """Inspect video stream, Log/Color tags, bit depth, gyro metadata, and sensor readout time."""
    db = db or CameraDatabase()
    meta = VideoMetadata(path=path)
    ffmpeg_exe = find_ffmpeg_executable()

    if ffmpeg_exe:
        res = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-i", str(path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
        info = res.stderr or ""
        meta.raw_info_text = info

        # Duration: 00:00:12.34
        m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", info)
        if m_dur:
            meta.duration_sec = int(m_dur.group(1)) * 3600 + int(m_dur.group(2)) * 60 + float(m_dur.group(3))

        # Camera / encoder / model metadata lines (QuickTime, XAVC, GoPro, DJI, Canon, Nikon, Apple)
        for pattern in [
            r"(?im)^\s*(?:com\.apple\.quicktime\.model|model|camera_model|DeviceModelName|ModelName|com\.panasonic\.model)\s*:\s*(.+)$",
            r"(?im)^\s*(?:com\.apple\.quicktime\.make|make|manufacturer)\s*:\s*(.+)$",
            r"(?im)^\s*(?:encoder|firmware|comment|handler_name)\s*:\s*(.+)$",
        ]:
            m_cam = re.search(pattern, info)
            if m_cam:
                val = m_cam.group(1).strip()
                if val and val.lower() not in ("lavf", "videohandler", "core media video") and val not in meta.camera_model:
                    # Only append encoder/handler when it matches a real camera brand/alias
                    if "encoder" in pattern and db.match_camera(val) is None:
                        continue
                    meta.camera_model = f"{meta.camera_model} {val}".strip()

        # Video stream line
        m_vid = re.search(r"Stream #\d+:\d+[^\n]*Video:\s*([^\n]+)", info)
        if m_vid:
            vline = m_vid.group(1)
            parts = [p.strip() for p in vline.split(",")]
            if parts:
                meta.codec_name = parts[0].split(" ")[0]
            # Resolution WxH
            m_wh = re.search(r"\b(\d{3,5})x(\d{3,5})\b", vline)
            if m_wh:
                meta.width = int(m_wh.group(1))
                meta.height = int(m_wh.group(2))
            # FPS
            m_fps = re.search(r"(\d+(?:\.\d+)?)\s*fps", vline)
            if m_fps:
                meta.fps = float(m_fps.group(1))
            # Pixel format & color space inside parentheses e.g. yuv422p10le(tv, bt2020nc/bt2020/arib-std-b67)
            m_pix = re.search(
                r"\b(yuv[a-z0-9]+|rgb[a-z0-9]*|gbrp[a-z0-9]*|nv12|p010le)(?:\(([^)]*)\))?",
                vline,
            )
            if m_pix:
                meta.pix_fmt = m_pix.group(1)
                meta.bit_depth = _bit_depth_from_pix_fmt(meta.pix_fmt)
                if meta.pix_fmt.lower().startswith("yuvj"):
                    meta.color_range = "pc"
                color_paren = m_pix.group(2) or ""
                ctoks = [t.strip() for t in color_paren.split(",") if t.strip()]
                for tok in ctoks:
                    if tok in ("tv", "pc"):
                        meta.color_range = tok
                    elif "/" in tok:
                        cparts = tok.split("/")
                        if len(cparts) >= 3:
                            meta.color_space = cparts[0]
                            meta.color_primaries = cparts[1]
                            meta.color_transfer = cparts[2]
                    elif any(k in tok for k in ("bt709", "bt2020", "smpte")):
                        meta.color_space = tok

        # Parse Display Matrix / legacy stream rotation (compatible with FFmpeg 4..9+)
        meta.rotation_deg = _parse_rotation_from_ffmpeg_info(info)

        m_aud = re.search(r"Stream #\d+:\d+[^\n]*Audio:\s*([a-zA-Z0-9_]+)", info)
        meta.has_audio = bool(m_aud)
        if m_aud:
            meta.audio_codec = m_aud.group(1).lower()
        meta.log_profile = _infer_log_profile(info, meta.color_transfer, meta.color_primaries, meta.pix_fmt)

        if re.search(r"Data:\s*bin_data\s*\((?:rtmd|gpmd|djmd|camm)", info, re.IGNORECASE):
            meta.has_gyro = True
            meta.gyro_source = "视频内嵌陀螺仪数据轨"

    # Fallback via OpenCV if FFmpeg couldn't parse width/height/fps
    if meta.width == 0 or meta.height == 0:
        try:
            import cv2

            cap = cv2.VideoCapture(str(path))
            if cap.isOpened():
                meta.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                meta.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = float(cap.get(cv2.CAP_PROP_FPS))
                if fps > 0:
                    meta.fps = fps
                meta.frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if meta.duration_sec <= 0 and meta.fps > 0 and meta.frame_count > 0:
                    meta.duration_sec = meta.frame_count / meta.fps
                cap.release()
        except Exception:
            pass

    if meta.frame_count == 0 and meta.duration_sec > 0 and meta.fps > 0:
        meta.frame_count = max(1, int(round(meta.duration_sec * meta.fps)))

    # Sidecar gyro check first, then container FourCC scan
    sidecar = _detect_sidecar_gyro(path)
    if sidecar is not None:
        meta.has_gyro = True
        meta.gyro_sidecar_path = sidecar
        meta.gyro_source = f"伴随陀螺仪文件 ({sidecar.name})"
    elif not meta.has_gyro:
        found, label = _scan_container_gyro_tags(path)
        if found:
            meta.has_gyro = True
            meta.gyro_source = label

    # Sony XAVC companion XML sidecar (`C0001M01.XML`) & container binary camera model fallback
    xml_info = _parse_sony_xavc_xml_sidecar(path)
    if xml_info.get("model") and db.match_camera(meta.camera_model) is None:
        meta.camera_model = f"{xml_info.get('make', '')} {xml_info['model']}".strip()
    if xml_info.get("gamma") and "rec.709" in meta.log_profile.lower():
        g_low = xml_info["gamma"].lower()
        if "s-log3" in g_low or "slog3" in g_low:
            meta.log_profile = f"Sony S-Log3 ({xml_info['gamma']})"
        elif "s-log2" in g_low or "slog2" in g_low:
            meta.log_profile = f"Sony S-Log2 ({xml_info['gamma']})"

    if db.match_camera(meta.camera_model) is None:
        scanned_model = _scan_container_camera_model(path)
        if scanned_model:
            meta.camera_model = scanned_model

    meta.readout_ms, meta.readout_source = db.get_video_readout_ms(
        meta.camera_model, width=meta.width, height=meta.height, fps=meta.fps
    )

    if meta.has_gyro:
        meta.recommended_engine = "引擎 A: 陀螺仪物理 3D 解算 (自动命中)"
    else:
        meta.recommended_engine = "引擎 B: 多帧光流 / AI 位移场 (自动降级)"

    return meta


def _parse_exif_timestamp(dt_str: str, subsec: str = "") -> Optional[float]:
    if not dt_str:
        return None
    cleaned = dt_str.strip().replace("\x00", "")
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            dt = datetime.strptime(cleaned, fmt)
            frac = 0.0
            sub = re.sub(r"\D", "", subsec or "")
            if sub:
                frac = float(f"0.{sub}")
            return dt.timestamp() + frac
        except ValueError:
            continue
    return None


def probe_photo(path: Path, db: Optional[CameraDatabase] = None) -> PhotoMetadata:
    """Inspect standard photo or RAW/DNG photo EXIF, camera model, and readout time."""
    db = db or CameraDatabase()
    ext = path.suffix.lower()
    is_raw = ext in RAW_PHOTO_EXTENSIONS
    is_prop_raw = is_raw and ext != ".dng"

    meta = PhotoMetadata(
        path=path,
        is_raw=is_raw,
        is_proprietary_raw=is_prop_raw,
        format_name=ext.lstrip(".").upper(),
        output_extension=".dng" if is_prop_raw else ext,
    )

    # Read dimensions & EXIF via Pillow (works for JPG/PNG/TIFF and many TIFF-based DNG/RAW headers)
    try:
        with Image.open(path) as img:
            meta.width, meta.height = img.size
            meta.format_name = img.format or meta.format_name
            exif = img.getexif()
            if exif:
                tag_map = {ExifTags.TAGS.get(k, str(k)): v for k, v in exif.items()}
                # Also extract ExifIFD sub-tags
                try:
                    sub_ifd = exif.get_ifd(ExifTags.IFD.Exif)
                    for k, v in sub_ifd.items():
                        tag_map[ExifTags.TAGS.get(k, str(k))] = v
                except Exception:
                    pass

                meta.camera_make = str(tag_map.get("Make", "")).strip("\x00 ")
                meta.camera_model = str(tag_map.get("Model", "")).strip("\x00 ")
                dt_str = str(tag_map.get("DateTimeOriginal", tag_map.get("DateTime", ""))).strip("\x00 ")
                subsec = str(tag_map.get("SubsecTimeOriginal", tag_map.get("SubSecTimeOriginal", ""))).strip("\x00 ")
                meta.datetime_str = f"{dt_str}.{subsec}" if (dt_str and subsec) else dt_str
                meta.timestamp_sec = _parse_exif_timestamp(dt_str, subsec)

                fl = tag_map.get("FocalLength")
                if fl is not None:
                    try:
                        meta.focal_length_mm = float(fl)
                    except Exception:
                        pass

                exp = tag_map.get("ExposureTime")
                if exp is not None:
                    try:
                        val = float(exp)
                        meta.exposure_time = f"1/{int(round(1.0 / val))}s" if 0 < val < 1 else f"{val:.2f}s"
                    except Exception:
                        meta.exposure_time = str(exp)

                for key in ("Make", "Model", "LensModel", "ISOSpeedRatings", "FNumber", "ExposureTime", "FocalLength"):
                    if key in tag_map:
                        meta.exif_summary[key] = str(tag_map[key]).strip("\x00 ")
    except Exception:
        # Proprietary RAW fallback via rawpy if installed
        if is_raw:
            try:
                import rawpy  # type: ignore

                with rawpy.imread(str(path)) as raw:
                    meta.height, meta.width = raw.sizes.height, raw.sizes.width
            except Exception:
                pass

    full_model = f"{meta.camera_make} {meta.camera_model}".strip()
    meta.readout_ms, meta.readout_source = db.get_photo_readout_ms(full_model or meta.camera_model, silent_shutter=True)
    return meta


def detect_burst_groups(
    photos: List[PhotoMetadata],
    max_gap_sec: float = 0.6,
) -> Dict[str, List[PhotoMetadata]]:
    """Cluster photos into Burst groups using sub-second EXIF timestamps (or filename sequence)."""
    # First reset burst tags
    for p in photos:
        p.burst_group_id = None
        p.burst_neighbors = []

    groups: Dict[str, List[PhotoMetadata]] = {}

    # Bucket by directory + camera model
    buckets: Dict[Tuple[Path, str], List[PhotoMetadata]] = {}
    for p in photos:
        key = (p.path.parent, (p.camera_model or "generic").lower())
        buckets.setdefault(key, []).append(p)

    group_counter = 1
    for _, items in buckets.items():
        timed = [p for p in items if p.timestamp_sec is not None]
        timed.sort(key=lambda x: (x.timestamp_sec or 0.0, x.path.name))

        cur_cluster: List[PhotoMetadata] = []
        for p in timed:
            if not cur_cluster:
                cur_cluster = [p]
            else:
                prev = cur_cluster[-1]
                assert p.timestamp_sec is not None and prev.timestamp_sec is not None
                if abs(p.timestamp_sec - prev.timestamp_sec) <= max_gap_sec:
                    cur_cluster.append(p)
                else:
                    if len(cur_cluster) >= 2:
                        gid = f"BURST-{group_counter:02d}"
                        group_counter += 1
                        groups[gid] = list(cur_cluster)
                    cur_cluster = [p]
        if len(cur_cluster) >= 2:
            gid = f"BURST-{group_counter:02d}"
            group_counter += 1
            groups[gid] = list(cur_cluster)

        # Also support explicit burst naming e.g. burst_001.jpg, burst_002.jpg when EXIF missing
        untimed = [p for p in items if p.timestamp_sec is None]
        burst_named: Dict[str, List[PhotoMetadata]] = {}
        for p in untimed:
            m = re.match(r"^(.+?)[_-]?(\d{2,5})$", p.path.stem)
            if m and ("burst" in p.path.stem.lower() or "seq" in p.path.stem.lower()):
                burst_named.setdefault(m.group(1), []).append(p)
        for prefix, seq_items in burst_named.items():
            if len(seq_items) >= 2:
                seq_items.sort(key=lambda x: x.path.name)
                gid = f"BURST-{group_counter:02d}"
                group_counter += 1
                groups[gid] = seq_items

    # Assign burst metadata back onto PhotoMetadata objects
    for gid, members in groups.items():
        paths = [m.path for m in members]
        for m in members:
            m.burst_group_id = gid
            m.burst_neighbors = [p for p in paths if p != m.path]
            m.recommended_engine = f"连拍多帧求解器 ({gid}, 共 {len(members)} 张)"

    return groups


def _clean_exif_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bytes):
        text = val.decode("utf-8", errors="ignore")
    else:
        text = str(val)
    return text.replace("\x00", "").strip()


def _to_float_or_none(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        if isinstance(val, tuple) and len(val) == 2 and float(val[1]) != 0.0:
            return float(val[0]) / float(val[1])
        f = float(val)
        return f if (f == f and abs(f) < 1e12) else None
    except Exception:
        return None


def _read_tiff_exif_ifd_raw(path: Path) -> Dict[str, Any]:
    """Pure-Python TIFF/DNG IFD0 + ExifIFD (tag 34665) reader (works on .DNG/.NEF/.ARW/.CR2 even when PIL refuses CFA/LinearRaw)."""
    import struct

    fields: Dict[str, Any] = {}
    try:
        with open(path, "rb") as f:
            data = f.read(2 * 1024 * 1024)  # EXIF/IFD headers always reside near start of TIFF/RAW
    except Exception:
        return fields
    if len(data) < 8:
        return fields
    bo = data[:2]
    if bo == b"II":
        end = "<"
    elif bo == b"MM":
        end = ">"
    else:
        return fields
    magic, ifd0_off = struct.unpack_from(end + "HI", data, 2)
    if magic not in (42, 0x4F52):  # Standard TIFF 42 or Olympus ORF
        return fields

    type_sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8}

    def _parse_ifd(offset: int) -> Dict[int, Any]:
        out: Dict[int, Any] = {}
        if offset <= 0 or offset + 2 > len(data):
            return out
        (count,) = struct.unpack_from(end + "H", data, offset)
        pos = offset + 2
        for _ in range(min(count, 512)):
            if pos + 12 > len(data):
                break
            tag, ftype, cnt = struct.unpack_from(end + "HHI", data, pos)
            val_bytes = data[pos + 8 : pos + 12]
            pos += 12
            tsz = type_sizes.get(ftype, 0)
            if tsz == 0 or cnt <= 0:
                continue
            total = tsz * cnt
            if total <= 4:
                raw = val_bytes[:total]
            else:
                (voff,) = struct.unpack_from(end + "I", val_bytes, 0)
                if voff + total > len(data):
                    continue
                raw = data[voff : voff + total]
            if ftype == 2:
                out[tag] = raw.decode("ascii", errors="ignore").replace("\x00", "").strip()
            elif ftype == 3:
                vals = struct.unpack_from(end + f"{cnt}H", raw, 0)
                out[tag] = vals[0] if cnt == 1 else vals
            elif ftype == 4:
                vals = struct.unpack_from(end + f"{cnt}I", raw, 0)
                out[tag] = vals[0] if cnt == 1 else vals
            elif ftype == 5 and cnt >= 1:
                num, den = struct.unpack_from(end + "II", raw, 0)
                out[tag] = (float(num) / float(den)) if den else None
            elif ftype == 10 and cnt >= 1:
                num, den = struct.unpack_from(end + "ii", raw, 0)
                out[tag] = (float(num) / float(den)) if den else None
        return out

    ifd0 = _parse_ifd(ifd0_off)
    if not ifd0:
        return fields
    if ifd0.get(306):
        fields["datetime_original"] = _clean_exif_str(ifd0[306])[:19]
    exif_ptr = ifd0.get(34665)
    if isinstance(exif_ptr, int) and exif_ptr > 0:
        eifd = _parse_ifd(exif_ptr)
        exp = _to_float_or_none(eifd.get(33434))
        if exp and exp > 0:
            fields["exposure_time"] = exp
        fn = _to_float_or_none(eifd.get(33437))
        if fn and fn > 0:
            fields["f_number"] = fn
        iso_raw = eifd.get(34855) or eifd.get(34866)
        if isinstance(iso_raw, (list, tuple)) and iso_raw:
            iso_raw = iso_raw[0]
        iso_f = _to_float_or_none(iso_raw)
        if iso_f and iso_f > 0:
            fields["iso"] = int(round(iso_f))
        fl = _to_float_or_none(eifd.get(37386))
        if fl and fl > 0:
            fields["focal_length"] = fl
        fl35 = _to_float_or_none(eifd.get(41989))
        if fl35 and fl35 > 0:
            fields["focal_length_35mm"] = int(round(fl35))
        dto = _clean_exif_str(eifd.get(36867))
        if dto:
            fields["datetime_original"] = dto[:19]
        sub = _clean_exif_str(eifd.get(37521) or eifd.get(37520))
        if sub:
            fields["subsec_original"] = sub[:8]
        lmake = _clean_exif_str(eifd.get(42035))
        if lmake:
            fields["lens_make"] = lmake
        lmodel = _clean_exif_str(eifd.get(42036))
        if lmodel:
            fields["lens_model"] = lmodel
    return fields


def extract_photo_exif_fields(path: Path) -> Dict[str, Any]:
    """Extract standard EXIF shooting parameters (exposure, aperture, ISO, lens, focal length)
    without requiring external exiftool (handles TIFF-based RAW/DNG directly + JPEG via Pillow)."""
    fields = _read_tiff_exif_ifd_raw(path)
    if fields:
        return fields
    try:
        with Image.open(path) as img:
            ex = img.getexif()
            if not ex:
                return fields
            ifd = ex.get_ifd(0x8769) or {}
            exp = _to_float_or_none(ifd.get(33434))
            if exp and exp > 0:
                fields["exposure_time"] = exp
            fn = _to_float_or_none(ifd.get(33437))
            if fn and fn > 0:
                fields["f_number"] = fn
            iso_raw = ifd.get(34855) or ifd.get(34866)
            if isinstance(iso_raw, (list, tuple)) and iso_raw:
                iso_raw = iso_raw[0]
            iso_f = _to_float_or_none(iso_raw)
            if iso_f and iso_f > 0:
                fields["iso"] = int(round(iso_f))
            fl = _to_float_or_none(ifd.get(37386))
            if fl and fl > 0:
                fields["focal_length"] = fl
            fl35 = _to_float_or_none(ifd.get(41989))
            if fl35 and fl35 > 0:
                fields["focal_length_35mm"] = int(round(fl35))
            dto = _clean_exif_str(ifd.get(36867) or ex.get(306))
            if dto:
                fields["datetime_original"] = dto[:19]
            sub = _clean_exif_str(ifd.get(37521) or ifd.get(37520))
            if sub:
                fields["subsec_original"] = sub[:8]
            lmake = _clean_exif_str(ifd.get(42035))
            if lmake:
                fields["lens_make"] = lmake
            lmodel = _clean_exif_str(ifd.get(42036))
            if lmodel:
                fields["lens_model"] = lmodel
    except Exception:
        pass
    return fields


def copy_metadata_exiftool(src: Path, dst: Path) -> bool:
    """Copy EXIF/XMP/IPTC/MakerNotes from src to dst if ExifTool is installed.

    For Linear DNG destinations, explicitly protects structural DNG/TIFF pixel, CFA,
    crop, orientation, and color calibration tags so the written DNG is never corrupted.
    """
    exiftool = shutil.which("exiftool")
    if not exiftool:
        return False
    try:
        if dst.suffix.lower() == ".dng":
            cmd = [
                exiftool,
                "-overwrite_original",
                "-TagsFromFile",
                str(src),
                "-EXIF:all",
                "-XMP:all",
                "-IPTC:all",
                "-GPS:all",
                "--ImageWidth",
                "--ImageLength",
                "--BitsPerSample",
                "--Compression",
                "--PhotometricInterpretation",
                "--SamplesPerPixel",
                "--RowsPerStrip",
                "--StripOffsets",
                "--StripByteCounts",
                "--PlanarConfiguration",
                "--Orientation",
                "--CFARepeatPatternDim",
                "--CFAPattern",
                "--ActiveArea",
                "--DefaultCropOrigin",
                "--DefaultCropSize",
                "--BlackLevel",
                "--WhiteLevel",
                "--ColorMatrix1",
                "--ColorMatrix2",
                "--AsShotNeutral",
                "--CalibrationIlluminant1",
                "--DNGVersion",
                "--DNGBackwardVersion",
                str(dst),
            ]
        else:
            cmd = [
                exiftool,
                "-overwrite_original",
                "-TagsFromFile",
                str(src),
                "-all:all>all:all",
                "-Orientation=1",
                str(dst),
            ]
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False
