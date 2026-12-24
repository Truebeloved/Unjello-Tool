"""Lossless-metadata Photo Rolling Shutter Repair Pipeline.

Preserves original format & EXIF/ICC/XMP metadata for JPG/PNG/TIFF/DNG.
For proprietary encrypted RAW (.ARW/.CR3/.NEF/.RAF), decodes to camera-native 16-bit
linear space via LibRaw/rawpy, applies pure geometric GPU resampling, and outputs
industry-standard 16-bit Linear DNG with full metadata inheritance.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from ..camera_db import CameraDatabase
from ..metadata import (
    PhotoMetadata,
    copy_metadata_exiftool,
    detect_burst_groups,
    probe_photo,
)
from ..resampler.engine import ResamplerEngine
from ..solver.photo_solver import GuideLine, PhotoRollingShutterSolver
from ..solver.warp_field import CropBox, WarpField
from .dng_writer import write_linear_dng

ProgressCallback = Callable[[float, str], None]


@dataclass
class PhotoRepairOptions:
    auto_crop: bool = True
    keep_aspect: bool = False
    readout_ms_override: Optional[float] = None
    backend: str = "auto"  # 'auto' | 'cuda' | 'gpu_gl' | 'cpu'
    guide_lines: Optional[List[GuideLine]] = None
    burst_neighbor_path: Optional[Path] = None
    burst_delta_t_sec: float = 0.1
    burst_mode: str = "global_plus_local"
    onnx_model_path: Optional[Path] = None
    jpeg_quality: int = 97


@dataclass
class PhotoRepairResult:
    input_path: Path
    output_path: Path
    method_used: str
    resampler_backend: str
    original_size: Tuple[int, int]
    output_size: Tuple[int, int]
    max_shift_px: float
    metadata_preserved: bool
    notes: str = ""


def load_photo_native(path: Path) -> Tuple[np.ndarray, dict]:
    """Load photo preserving native bit depth & color domain (16-bit linear for RAW, native for JPG/PNG/TIFF)."""
    ext = path.suffix.lower()
    extra: dict = {"is_linear_raw": False, "exif_bytes": None, "icc_profile": None, "color_matrix": None, "neutral": None}

    if ext in {".arw", ".cr2", ".cr3", ".nef", ".nrw", ".raf", ".rw2", ".orf", ".pef", ".srw", ".iiq", ".dng"}:
        # Try rawpy first for true 16-bit camera-native linear RAW decoding
        try:
            import rawpy  # type: ignore

            with rawpy.imread(str(path)) as raw:
                rgb16 = raw.postprocess(
                    gamma=(1, 1),
                    no_auto_bright=True,
                    output_bps=16,
                    use_camera_wb=False,
                    user_wb=[1.0, 1.0, 1.0, 1.0],
                    output_color=rawpy.ColorSpace.raw,
                    demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
                )
                extra["is_linear_raw"] = True
                try:
                    wb = raw.camera_whitebalance
                    if wb is not None and len(wb) >= 3 and wb[1] > 0:
                        extra["neutral"] = [float(wb[1] / max(1e-6, wb[0])), 1.0, float(wb[1] / max(1e-6, wb[2]))]
                except Exception:
                    pass
                return np.ascontiguousarray(rgb16, dtype=np.uint16), extra
        except ImportError:
            if ext != ".dng":
                raise RuntimeError(
                    f"读取厂商私有 RAW ({ext}) 需要安装 rawpy (LibRaw)：请运行 `pip install rawpy`。"
                )

    # Standard photo (JPG / PNG / TIFF / uncompressed DNG readable via Pillow)
    with Image.open(path) as img:
        extra["exif_bytes"] = img.info.get("exif")
        extra["icc_profile"] = img.info.get("icc_profile")
        extra["pil_format"] = img.format

        if img.mode in ("I;16", "I;16L", "I;16B"):
            arr = np.array(img, dtype=np.uint16)
        elif img.mode == "RGBA":
            arr = np.array(img, dtype=np.uint8)
        else:
            arr = np.array(img.convert("RGB"), dtype=np.uint8)
        return np.ascontiguousarray(arr), extra


def _save_photo_lossless_meta(
    src_path: Path,
    dst_path: Path,
    image: np.ndarray,
    meta: PhotoMetadata,
    extra: dict,
    jpeg_quality: int = 97,
) -> bool:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    out_ext = dst_path.suffix.lower()

    if out_ext == ".dng" or extra.get("is_linear_raw"):
        rgb16 = image if image.dtype == np.uint16 else (image.astype(np.uint16) * 257)
        if rgb16.ndim == 2:
            rgb16 = np.stack([rgb16, rgb16, rgb16], axis=-1)
        elif rgb16.shape[2] == 4:
            rgb16 = rgb16[:, :, :3]
        write_linear_dng(
            dst_path,
            rgb16,
            camera_make=meta.camera_make or "Unknown",
            camera_model=meta.camera_model or "Linear DNG",
            datetime_str=meta.datetime_str,
            color_matrix_1=extra.get("color_matrix"),
            as_shot_neutral=extra.get("neutral"),
        )
        # Copy full vendor EXIF/XMP if exiftool is present
        copy_metadata_exiftool(src_path, dst_path)
        return True

    # Standard format: keep original format & embed EXIF + ICC profile
    pil_img = Image.fromarray(image)
    save_kwargs = {}
    if extra.get("exif_bytes"):
        save_kwargs["exif"] = extra["exif_bytes"]
    if extra.get("icc_profile"):
        save_kwargs["icc_profile"] = extra["icc_profile"]

    if out_ext in (".jpg", ".jpeg"):
        save_kwargs["quality"] = jpeg_quality
        save_kwargs["subsampling"] = 0
        pil_img.save(dst_path, format="JPEG", **save_kwargs)
    elif out_ext == ".png":
        pil_img.save(dst_path, format="PNG", **save_kwargs)
    elif out_ext in (".tif", ".tiff"):
        pil_img.save(dst_path, format="TIFF", compression="none", **save_kwargs)
    elif out_ext == ".webp":
        save_kwargs["quality"] = jpeg_quality
        pil_img.save(dst_path, format="WEBP", **save_kwargs)
    else:
        pil_img.save(dst_path, **save_kwargs)

    # Enhance with full ExifTool tag copy when available (MakerNotes, XMP, IPTC)
    copied = copy_metadata_exiftool(src_path, dst_path)
    return bool(copied or extra.get("exif_bytes") is not None)


def repair_photo(
    input_path: Path,
    output_path: Optional[Path] = None,
    options: Optional[PhotoRepairOptions] = None,
    db: Optional[CameraDatabase] = None,
    progress_cb: Optional[ProgressCallback] = None,
) -> PhotoRepairResult:
    """Repair rolling shutter distortion on a single photo or burst frame."""
    opts = options or PhotoRepairOptions()
    db = db or CameraDatabase()
    input_path = Path(input_path)

    if progress_cb:
        progress_cb(0.05, f"解析照片元数据: {input_path.name}")

    meta = probe_photo(input_path, db=db)
    readout_ms = opts.readout_ms_override if opts.readout_ms_override is not None else meta.readout_ms

    # Determine output path preserving extension (except proprietary RAW -> .dng)
    if output_path is None:
        out_ext = meta.output_extension or input_path.suffix
        output_path = input_path.with_name(f"{input_path.stem}_unjello{out_ext}")
    else:
        output_path = Path(output_path)

    # Auto-detect sibling burst photo if not explicitly provided and no manual guide lines
    neighbor_path = opts.burst_neighbor_path
    delta_t = opts.burst_delta_t_sec
    neighbor_is_after = True

    if neighbor_path is None and not opts.guide_lines:
        siblings = [
            p
            for p in input_path.parent.iterdir()
            if p.is_file() and p.suffix.lower() == input_path.suffix.lower()
        ]
        if 2 <= len(siblings) <= 200:
            metas = [probe_photo(p, db=db) for p in siblings]
            detect_burst_groups(metas)
            cur_meta = next((m for m in metas if m.path.resolve() == input_path.resolve()), None)
            if cur_meta and cur_meta.burst_neighbors:
                # Pick temporally closest neighbor
                meta_by_path = {m.path: m for m in metas}
                best_nb = None
                best_dt = 1e9
                for nb_p in cur_meta.burst_neighbors:
                    nb_m = meta_by_path.get(nb_p)
                    if cur_meta.timestamp_sec is not None and nb_m and nb_m.timestamp_sec is not None:
                        dt_val = nb_m.timestamp_sec - cur_meta.timestamp_sec
                        if 1e-4 < abs(dt_val) < best_dt:
                            best_dt = abs(dt_val)
                            best_nb = nb_p
                            neighbor_is_after = dt_val > 0
                    elif best_nb is None:
                        best_nb = nb_p
                        best_dt = opts.burst_delta_t_sec
                        neighbor_is_after = nb_p.name > input_path.name
                if best_nb is not None:
                    neighbor_path = best_nb
                    delta_t = best_dt

    if progress_cb:
        progress_cb(0.20, "加载原始图像数据 (保持原生位深与色域)...")

    img, extra = load_photo_native(input_path)
    h, w = img.shape[:2]

    solver = PhotoRollingShutterSolver(readout_ms=readout_ms, onnx_model_path=opts.onnx_model_path)

    if progress_cb:
        progress_cb(0.45, "求解果冻效应位移场...")

    if opts.guide_lines:
        warp = solver.solve_from_guide_lines(h, w, opts.guide_lines)
    elif neighbor_path is not None and neighbor_path.exists():
        nb_img, _ = load_photo_native(neighbor_path)
        if nb_img.shape[:2] == (h, w):
            warp = solver.solve_burst(
                img, nb_img, delta_t_sec=delta_t, neighbor_is_after=neighbor_is_after, mode=opts.burst_mode
            )
        else:
            warp = solver.solve_single_geometric(img)
    else:
        warp = solver.solve_single_geometric(img)

    crop_box: Optional[CropBox] = None
    if opts.auto_crop:
        crop_box = warp.compute_safe_crop(keep_aspect=opts.keep_aspect)

    if progress_cb:
        progress_cb(0.70, "GPU 原数据域高精度重采样...")

    with ResamplerEngine(backend=opts.backend) as resampler:
        repaired = resampler.remap(img, warp, crop_box=crop_box)
        used_backend = resampler.backend_description

    if progress_cb:
        progress_cb(0.90, f"无损元数据封装输出: {output_path.name}")

    meta_ok = _save_photo_lossless_meta(
        src_path=input_path,
        dst_path=output_path,
        image=repaired,
        meta=meta,
        extra=extra,
        jpeg_quality=opts.jpeg_quality,
    )

    if progress_cb:
        progress_cb(1.0, "照片修复完成")

    out_h, out_w = repaired.shape[:2]
    return PhotoRepairResult(
        input_path=input_path,
        output_path=output_path,
        method_used=warp.method_name,
        resampler_backend=used_backend,
        original_size=(w, h),
        output_size=(out_w, out_h),
        max_shift_px=warp.max_displacement_px(),
        metadata_preserved=meta_ok,
        notes=warp.notes,
    )
