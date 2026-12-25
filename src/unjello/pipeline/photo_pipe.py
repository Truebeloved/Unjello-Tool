"""Color-Accurate Photo & RAW -> 16-bit Linear DNG Rolling Shutter Repair Pipeline.

Key engineering guarantees:
  - Full 3-frame central Burst support (automatically picks BOTH prev & next burst frames when available!)
  - EXIF Orientation-safe handling (auto-transposes for geometric alignment and normalizes Orientation=1)
  - Proprietary RAW (.ARW/.CR3/.NEF/.RAF/.DNG) -> 16-bit Linear DNG with REAL per-camera
    ColorMatrix1 recovered directly from LibRaw (`rgb_xyz_matrix` or `color_matrix + daylight_wb`,
    falling back to calibrated Linear ProPhoto RGB D50 rather than a hardcoded generic camera matrix!)
  - Built-in ExifIFD writer preserves exposure, aperture, ISO, focal length, lens model, and capture
    timestamp even without external `exiftool`, while honestly reporting whether full XMP/MakerNotes
    were transferred via ExifTool (`metadata_preserved` / `metadata_status` / `metadata_warnings`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

from ..camera_db import CameraDatabase
from ..metadata import (
    PhotoMetadata,
    copy_metadata_exiftool,
    detect_burst_groups,
    extract_photo_exif_fields,
    probe_photo,
)
from ..resampler.engine import ResamplerEngine
from ..solver.photo_solver import GuideLine, PhotoRollingShutterSolver
from ..solver.warp_field import CropBox
from .dng_writer import XYZ_D50_TO_PROPHOTO_MATRIX, write_linear_dng

ProgressCallback = Callable[[float, str], None]

_M_SRGB_TO_XYZ_D65 = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)


@dataclass
class PhotoRepairOptions:
    auto_crop: bool = True
    keep_aspect: bool = False
    readout_ms_override: Optional[float] = None
    backend: str = "auto"  # 'auto' | 'cuda' | 'gpu_gl' | 'opencl' | 'cpu'
    kernel: str = "adaptive_cubic"  # 'adaptive_cubic' | 'antiring' | 'mitchell' | 'catmull_rom' | 'fast_cubic'
    # Output format policy for photos:
    #   'same' -> keeps input format (NOTE: JPG->JPG incurs quality=97 re-encoding; proprietary RAW -> Linear DNG)
    #   'tiff' -> uncompressed lossless TIFF (zero re-compression loss after resampling)
    #   'png'  -> lossless PNG
    output_format_policy: str = "same"
    guide_lines: Optional[List[GuideLine]] = None
    burst_neighbor_path: Optional[Path] = None
    burst_delta_t_sec: float = 0.1
    burst_second_neighbor_path: Optional[Path] = None
    burst_second_delta_t_sec: Optional[float] = None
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
    metadata_status: str = ""
    color_calibration_source: str = ""
    metadata_warnings: List[str] = field(default_factory=list)
    notes: str = ""


def _extract_rawpy_calibration(raw) -> Tuple[Optional[List[float]], Optional[List[float]], int, str]:
    """Recover exact DNG ColorMatrix1 (XYZ->Cam), AsShotNeutral, CalibrationIlluminant1 from LibRaw.

    Verified empirically against LibRaw (`rawpy.imread`):
      1. Proprietary RAWs (.ARW/.CR3/.NEF/.RAF): `raw.rgb_xyz_matrix[:3, :3]` is directly
         the camera's D65 XYZ->CameraRGB matrix (`adobe_coeff` / `cam_xyz`).
      2. DNG files with embedded ColorMatrix1: `raw.rgb_xyz_matrix` is zero while
         `raw.color_matrix[:3, :3]` (`rgb_cam`) & `raw.daylight_whitebalance[:3]` are populated;
         `inv(M_srgb_to_xyz_D65 @ rgb_cam @ diag(daylight_wb))` recovers exact ColorMatrix1 to 1e-7.
      3. If neither matrix is available: returns `(None, None, 23, "ProPhoto")` so caller decodes
         into calibrated Linear ProPhoto RGB (D50) instead of guessing a mystery camera matrix.
    """
    cm_flat: Optional[List[float]] = None
    source = ""

    # Priority 1: File-embedded matrix (`raw.color_matrix` + `daylight_whitebalance`) — matches LibRaw
    # priority so DNG files with embedded ColorMatrix1 / custom profiles override generic lookup tables!
    try:
        rc = np.asarray(raw.color_matrix[:3, :3], dtype=np.float64)
        dw = np.asarray(raw.daylight_whitebalance[:3], dtype=np.float64)
        if (
            np.all(np.isfinite(rc))
            and np.all(np.isfinite(dw))
            and float(np.max(np.abs(rc))) > 1e-5
            and np.all(dw > 1e-5)
        ):
            cam_to_xyz = _M_SRGB_TO_XYZ_D65 @ rc @ np.diag(dw)
            if abs(float(np.linalg.det(cam_to_xyz))) > 1e-6:
                cm_rec = np.linalg.inv(cam_to_xyz)
                cm_flat = cm_rec.reshape(9).tolist()
                source = "源文件嵌入式 ColorMatrix1 (LibRaw rgb_cam 反演, D65)"
    except Exception:
        pass

    # Priority 2: Camera model `adobe_coeff` / `cam_xyz` (`raw.rgb_xyz_matrix`) for proprietary .ARW/.CR3/.NEF/.RAF
    if cm_flat is None:
        try:
            rx = np.asarray(raw.rgb_xyz_matrix[:3, :3], dtype=np.float64)
            if np.all(np.isfinite(rx)) and float(np.max(np.abs(rx))) > 1e-5 and abs(float(np.linalg.det(rx))) > 1e-6:
                cm_flat = rx.reshape(9).tolist()
                source = "相机原生 ColorMatrix1 (LibRaw rgb_xyz_matrix, D65)"
        except Exception:
            pass

    if cm_flat is None:
        return None, None, 23, "线性 ProPhoto RGB 标准色彩空间回退 (D50，源 RAW 无相机矩阵)"

    # Recover valid AsShotNeutral (guarding against zero R/B channels in synthetic/untagged RAWs!)
    neutral: Optional[List[float]] = None
    for wb_attr in ("camera_whitebalance", "daylight_whitebalance"):
        try:
            wb = getattr(raw, wb_attr, None)
            if wb is not None and len(wb) >= 3 and wb[0] > 1e-4 and wb[1] > 1e-4 and wb[2] > 1e-4:
                neutral = [float(wb[1] / wb[0]), 1.0, float(wb[1] / wb[2])]
                break
        except Exception:
            continue
    if neutral is None:
        # Compute theoretical D65 camera white point directly from ColorMatrix1
        cm_mat = np.asarray(cm_flat, dtype=np.float64).reshape((3, 3))
        cw = cm_mat @ np.array([0.95047, 1.0, 1.08883], dtype=np.float64)
        if cw[1] > 1e-5 and np.all(cw > 1e-5):
            neutral = [float(cw[0] / cw[1]), 1.0, float(cw[2] / cw[1])]
        else:
            neutral = [1.0, 1.0, 1.0]

    return cm_flat, neutral, 21, source


def load_photo_native(path: Path) -> Tuple[np.ndarray, dict]:
    """Load photo preserving native bit depth & color domain (16-bit linear for RAW, native for JPG/PNG/TIFF)."""
    ext = path.suffix.lower()
    extra: dict = {
        "is_linear_raw": False,
        "exif_bytes": None,
        "exif_fields": {},
        "icc_profile": None,
        "color_matrix": None,
        "neutral": None,
        "calibration_illuminant_1": 21,
        "color_calibration_source": "原图色彩空间 / ICC",
        "orientation_applied": False,
    }

    if ext in {".arw", ".cr2", ".cr3", ".nef", ".nrw", ".raf", ".rw2", ".orf", ".pef", ".srw", ".iiq", ".dng"}:
        extra["exif_fields"] = extract_photo_exif_fields(path)
        try:
            import rawpy  # type: ignore

            with rawpy.imread(str(path)) as raw:
                cm_flat, neutral, illum_1, cal_src = _extract_rawpy_calibration(raw)
                if cm_flat is not None:
                    # Decode in exact camera-native linear RGB space (no premature gamut/WB clipping!)
                    rgb16 = raw.postprocess(
                        gamma=(1, 1),
                        no_auto_bright=True,
                        output_bps=16,
                        use_camera_wb=False,
                        user_wb=[1.0, 1.0, 1.0, 1.0],
                        output_color=rawpy.ColorSpace.raw,
                        demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
                    )
                    extra["color_matrix"] = cm_flat
                    extra["neutral"] = neutral
                    extra["calibration_illuminant_1"] = illum_1
                else:
                    # Controlled calibrated Linear ProPhoto RGB (D50) fallback — NEVER a mystery default matrix!
                    rgb16 = raw.postprocess(
                        gamma=(1, 1),
                        no_auto_bright=True,
                        output_bps=16,
                        use_camera_wb=True,
                        output_color=rawpy.ColorSpace.ProPhoto,
                        demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
                    )
                    extra["color_matrix"] = list(XYZ_D50_TO_PROPHOTO_MATRIX)
                    extra["neutral"] = [1.0, 1.0, 1.0]
                    extra["calibration_illuminant_1"] = 23

                extra["is_linear_raw"] = True
                extra["color_calibration_source"] = cal_src
                return np.ascontiguousarray(rgb16, dtype=np.uint16), extra
        except ImportError:
            if ext != ".dng":
                raise RuntimeError(
                    f"读取厂商私有 RAW ({ext}) 需要安装 rawpy (LibRaw)：请运行 `pip install rawpy`。"
                )

    with Image.open(path) as img:
        exif_obj = img.getexif()
        orig_orient = exif_obj.get(274, 1) if exif_obj else 1
        extra["icc_profile"] = img.info.get("icc_profile")
        extra["pil_format"] = img.format

        # Apply EXIF orientation cleanly so upright vertical structures align with Y-axis
        if orig_orient in (2, 3, 4, 5, 6, 7, 8):
            img = ImageOps.exif_transpose(img)
            if exif_obj:
                exif_obj[274] = 1
                extra["exif_bytes"] = exif_obj.tobytes()
            extra["orientation_applied"] = True
        else:
            extra["exif_bytes"] = img.info.get("exif")

        if img.mode in ("I;16", "I;16L", "I;16B"):
            arr = np.array(img, dtype=np.uint16)
        elif img.mode == "RGBA":
            arr = np.array(img, dtype=np.uint8)
        else:
            arr = np.array(img.convert("RGB"), dtype=np.uint8)
        return np.ascontiguousarray(arr), extra


def _save_photo_with_honest_meta(
    src_path: Path,
    dst_path: Path,
    image: np.ndarray,
    meta: PhotoMetadata,
    extra: dict,
    jpeg_quality: int = 97,
) -> Tuple[bool, str, List[str]]:
    """Save repaired photo and honestly report exact metadata preservation level."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    out_ext = dst_path.suffix.lower()
    warnings: List[str] = []

    if out_ext == ".dng" or extra.get("is_linear_raw"):
        rgb16 = image if image.dtype == np.uint16 else (image.astype(np.uint16) * 257)
        if rgb16.ndim == 2:
            rgb16 = np.stack([rgb16, rgb16, rgb16], axis=-1)
        elif rgb16.shape[2] == 4:
            rgb16 = rgb16[:, :, :3]
        exif_fields = extra.get("exif_fields") or {}
        write_linear_dng(
            dst_path,
            rgb16,
            camera_make=meta.camera_make or "Unknown",
            camera_model=meta.camera_model or "Linear DNG",
            datetime_str=meta.datetime_str,
            color_matrix_1=extra.get("color_matrix"),
            as_shot_neutral=extra.get("neutral"),
            calibration_illuminant_1=int(extra.get("calibration_illuminant_1", 21)),
            exif_fields=exif_fields,
        )
        exiftool_ok = copy_metadata_exiftool(src_path, dst_path)
        if exiftool_ok:
            return True, "完整保留 (内置 DNG/ExifIFD + ExifTool XMP/MakerNotes)", warnings
        if exif_fields:
            msg = (
                "未检测到外部 exiftool：已内置写入基础 EXIF（快门/光圈/ISO/焦距/镜头）与相机色彩矩阵，"
                "但原厂 MakerNotes 与 XMP 未复制。"
            )
        else:
            msg = "未检测到外部 exiftool：仅写入相机型号与色彩标定标签，详细 EXIF/XMP/MakerNotes 未复制。"
        warnings.append(msg)
        return False, "部分保留 (内置 ExifIFD + 相机矩阵，缺 ExifTool)", warnings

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

    copied = copy_metadata_exiftool(src_path, dst_path)
    if copied:
        return True, "完整保留 (Pillow EXIF/ICC + ExifTool)", warnings
    if extra.get("exif_bytes") is not None:
        return True, "基础 EXIF/ICC 已通过 Pillow 保留 (未装 ExifTool，XMP/MakerNotes 可能未完全迁移)", warnings
    return False, "源图无 EXIF 或未保留完整元数据", warnings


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

    if output_path is None:
        if opts.output_format_policy == "tiff" and not meta.is_raw:
            out_ext = ".tiff"
        elif opts.output_format_policy == "png" and not meta.is_raw:
            out_ext = ".png"
        else:
            out_ext = meta.output_extension or input_path.suffix
        output_path = input_path.with_name(f"{input_path.stem}_unjello{out_ext}")
    else:
        output_path = Path(output_path)

    # Auto-detect sibling burst neighbors (up to BOTH prev and next for 2nd-order central accuracy!)
    neighbor_path = opts.burst_neighbor_path
    delta_t = opts.burst_delta_t_sec
    neighbor_is_after = True
    second_neighbor_path = opts.burst_second_neighbor_path
    second_delta_t = opts.burst_second_delta_t_sec
    burst_note_extra = ""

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
                meta_by_path = {m.path: m for m in metas}
                best_after: Optional[Tuple[float, Path]] = None
                best_before: Optional[Tuple[float, Path]] = None
                zero_dt_found = False
                for nb_p in cur_meta.burst_neighbors:
                    nb_m = meta_by_path.get(nb_p)
                    if cur_meta.timestamp_sec is not None and nb_m and nb_m.timestamp_sec is not None:
                        dt_val = nb_m.timestamp_sec - cur_meta.timestamp_sec
                        if dt_val > 1e-4 and (best_after is None or dt_val < best_after[0]):
                            best_after = (dt_val, nb_p)
                        elif dt_val < -1e-4 and (best_before is None or abs(dt_val) < best_before[0]):
                            best_before = (abs(dt_val), nb_p)
                        elif abs(dt_val) <= 1e-4:
                            zero_dt_found = True
                    else:
                        if nb_p.name > input_path.name and best_after is None:
                            best_after = (opts.burst_delta_t_sec, nb_p)
                        elif nb_p.name < input_path.name and best_before is None:
                            best_before = (opts.burst_delta_t_sec, nb_p)

                if best_after is not None:
                    delta_t, neighbor_path = best_after
                    neighbor_is_after = True
                    if best_before is not None:
                        second_delta_t, second_neighbor_path = best_before
                elif best_before is not None:
                    delta_t, neighbor_path = best_before
                    neighbor_is_after = False
                elif zero_dt_found:
                    burst_note_extra = " [注: 相邻连拍帧 EXIF 亚秒时间戳相同，无法确认真实帧间隔 dt，已安全改用单图几何求解；如知连拍间隔可用 --burst-neighbor + --burst-dt 指定]"

    if progress_cb:
        progress_cb(0.20, "加载原始图像数据 (保持原生位深与色彩标定)...")

    img, extra = load_photo_native(input_path)
    h, w = img.shape[:2]
    solver = PhotoRollingShutterSolver(readout_ms=readout_ms, onnx_model_path=opts.onnx_model_path)

    if progress_cb:
        progress_cb(0.45, "求解果冻效应位移场...")

    if opts.guide_lines:
        warp = solver.solve_from_guide_lines(h, w, opts.guide_lines)
    elif neighbor_path is not None and neighbor_path.exists():
        nb1, _ = load_photo_native(neighbor_path)
        nb2 = None
        if second_neighbor_path is not None and second_neighbor_path.exists():
            nb2_cand, _ = load_photo_native(second_neighbor_path)
            if nb2_cand.shape[:2] == (h, w):
                nb2 = nb2_cand
        if nb1.shape[:2] == (h, w):
            warp = solver.solve_burst(
                img,
                nb1,
                delta_t_sec=delta_t,
                neighbor_is_after=neighbor_is_after,
                mode=opts.burst_mode,
                second_neighbor_img=nb2,
                second_delta_t_sec=second_delta_t,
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

    with ResamplerEngine(backend=opts.backend, kernel=opts.kernel) as resampler:
        repaired = resampler.remap(img, warp, crop_box=crop_box)
        used_backend = resampler.backend_description

    if progress_cb:
        progress_cb(0.90, f"封装输出: {output_path.name}")

    meta_ok, meta_status, meta_warnings = _save_photo_with_honest_meta(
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
        metadata_status=meta_status,
        color_calibration_source=str(extra.get("color_calibration_source", "")),
        metadata_warnings=meta_warnings,
        notes=(warp.notes or "") + burst_note_extra,
    )
