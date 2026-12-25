"""Spec-compliant 16-bit Linear DNG (Adobe DNG 1.4 / TIFF-EP) writer with ExifIFD support.

Writes uncompressed 16-bit linear RGB data with accurate per-camera DNG 1.4 tags:
  - PhotometricInterpretation = 34892 (LinearRaw)
  - DNGVersion (50706) = 1.4.0.0, DNGBackwardVersion (50707) = 1.4.0.0
  - UniqueCameraModel (50708), ActiveArea (50829), DefaultCropOrigin/Size (50719/50720)
  - ColorMatrix1 (50721), CalibrationIlluminant1 (50778 = D65/D50), AsShotNeutral (50728)
  - BlackLevel (50714), WhiteLevel (50717), BaselineExposure (50730)
  - Built-in ExifIFD (tag 34665): ExposureTime, FNumber, ISO, FocalLength, LensModel, DateTimeOriginal
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_TYPE_BYTE = 1
_TYPE_ASCII = 2
_TYPE_SHORT = 3
_TYPE_LONG = 4
_TYPE_RATIONAL = 5
_TYPE_UNDEFINED = 7
_TYPE_SRATIONAL = 10

# Exact mathematical CIE XYZ (D65) -> Linear sRGB matrix (used ONLY when input was decoded to Linear sRGB)
XYZ_D65_TO_SRGB_MATRIX = (
    3.2404542, -1.5371385, -0.4985314,
    -0.9692660, 1.8760108, 0.0415560,
    0.0556434, -0.2040259, 1.0572252,
)

# Exact mathematical CIE XYZ (D50) -> Linear ProPhoto RGB matrix (CalibrationIlluminant1 = 23 D50)
XYZ_D50_TO_PROPHOTO_MATRIX = (
    1.3459433, -0.2556075, -0.0511118,
    -0.5445989, 1.5081673, 0.0205351,
    0.0000000, 0.0000000, 1.2118128,
)


def _to_rational(val: float, denom: int = 10000) -> Tuple[int, int]:
    return int(round(float(val) * denom)), denom


def _to_exposure_rational(exp_sec: float) -> Tuple[int, int]:
    """Represent shutter speed cleanly as exact fraction (e.g. 1/80s -> (1, 80), 0.5s -> (5, 10))."""
    if exp_sec <= 0:
        return 0, 1
    if exp_sec < 0.5:
        inv = int(round(1.0 / exp_sec))
        if inv > 0 and abs(1.0 / inv - exp_sec) / exp_sec < 0.02:
            return 1, inv
    return max(1, int(round(exp_sec * 10000))), 10000


def _build_ifd_block(
    entries: List[Tuple[int, int, int, bytes]],
    base_offset: int,
    patch_tag: Optional[int] = None,
    patch_value: int = 0,
) -> Tuple[bytes, bytes]:
    """Serialize a sorted TIFF IFD + its out-of-line value area starting at `base_offset`."""
    sorted_entries = sorted(entries, key=lambda item: item[0])
    ifd_size = 2 + len(sorted_entries) * 12 + 4
    extra_base = base_offset + ifd_size
    extra_data = bytearray()

    packed: List[Tuple[int, int, int, bytes]] = []
    for tag, ftype, count, raw in sorted_entries:
        if patch_tag is not None and tag == patch_tag:
            packed.append((tag, ftype, count, struct.pack("<I", patch_value)))
        elif len(raw) <= 4:
            packed.append((tag, ftype, count, raw.ljust(4, b"\x00")))
        else:
            off = extra_base + len(extra_data)
            extra_data.extend(raw)
            if len(extra_data) % 2 != 0:
                extra_data.append(0)
            packed.append((tag, ftype, count, struct.pack("<I", off)))

    while (extra_base + len(extra_data)) % 4 != 0:
        extra_data.append(0)

    ifd_buf = bytearray(struct.pack("<H", len(packed)))
    for tag, ftype, count, val_field in packed:
        ifd_buf.extend(struct.pack("<HHI", tag, ftype, count))
        ifd_buf.extend(val_field)
    ifd_buf.extend(struct.pack("<I", 0))  # Next IFD = 0
    return bytes(ifd_buf), bytes(extra_data)


def write_linear_dng(
    output_path: Path,
    rgb_u16: np.ndarray,
    camera_make: str = "UnJello",
    camera_model: str = "UnJello Linear RAW",
    datetime_str: str = "",
    color_matrix_1: Optional[Sequence[float]] = None,
    as_shot_neutral: Optional[Sequence[float]] = None,
    calibration_illuminant_1: int = 21,
    exif_fields: Optional[Dict[str, Any]] = None,
    software: str = "UnJello Rolling Shutter Repair",
) -> Path:
    """Write a valid Little-Endian 16-bit Linear DNG file from an (H, W, 3) uint16 array."""
    if rgb_u16.ndim != 3 or rgb_u16.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) uint16 array, got {rgb_u16.shape}")
    arr = np.ascontiguousarray(rgb_u16, dtype="<u2")
    height, width, _ = arr.shape
    pixel_bytes = arr.tobytes()

    cm = list(color_matrix_1) if color_matrix_1 and len(color_matrix_1) == 9 else list(XYZ_D65_TO_SRGB_MATRIX)
    neutral = list(as_shot_neutral) if as_shot_neutral and len(as_shot_neutral) == 3 else [1.0, 1.0, 1.0]

    entries: List[Tuple[int, int, int, bytes]] = []

    def add_short(dst: List[Tuple[int, int, int, bytes]], tag: int, values: Sequence[int]) -> None:
        dst.append((tag, _TYPE_SHORT, len(values), b"".join(struct.pack("<H", int(v) & 0xFFFF) for v in values)))

    def add_long(dst: List[Tuple[int, int, int, bytes]], tag: int, values: Sequence[int]) -> None:
        dst.append((tag, _TYPE_LONG, len(values), b"".join(struct.pack("<I", int(v) & 0xFFFFFFFF) for v in values)))

    def add_byte(dst: List[Tuple[int, int, int, bytes]], tag: int, values: Sequence[int]) -> None:
        dst.append((tag, _TYPE_BYTE, len(values), bytes(int(v) & 0xFF for v in values)))

    def add_ascii(dst: List[Tuple[int, int, int, bytes]], tag: int, text: str) -> None:
        raw = text.encode("ascii", errors="replace") + b"\x00"
        dst.append((tag, _TYPE_ASCII, len(raw), raw))

    def add_rational(dst: List[Tuple[int, int, int, bytes]], tag: int, values: Sequence[float]) -> None:
        raw = b"".join(struct.pack("<II", *_to_rational(max(0.0, float(v)), 10000)) for v in values)
        dst.append((tag, _TYPE_RATIONAL, len(values), raw))

    def add_srational(dst: List[Tuple[int, int, int, bytes]], tag: int, values: Sequence[float]) -> None:
        raw = b"".join(struct.pack("<ii", *_to_rational(float(v), 10000)) for v in values)
        dst.append((tag, _TYPE_SRATIONAL, len(values), raw))

    # Build optional ExifIFD (tag 34665) so Lightroom/ACR/Explorer display real exposure & lens metadata
    exif_entries: List[Tuple[int, int, int, bytes]] = []
    if exif_fields:
        exif_entries.append((36864, _TYPE_UNDEFINED, 4, b"0232"))  # ExifVersion 2.32
        if exif_fields.get("exposure_time"):
            num, den = _to_exposure_rational(float(exif_fields["exposure_time"]))
            exif_entries.append((33434, _TYPE_RATIONAL, 1, struct.pack("<II", num, den)))
        if exif_fields.get("f_number"):
            add_rational(exif_entries, 33437, [float(exif_fields["f_number"])])
        if exif_fields.get("iso"):
            add_short(exif_entries, 34855, [min(65535, max(1, int(exif_fields["iso"])))])
        if exif_fields.get("datetime_original"):
            add_ascii(exif_entries, 36867, str(exif_fields["datetime_original"])[:19])
        if exif_fields.get("subsec_original"):
            add_ascii(exif_entries, 37521, str(exif_fields["subsec_original"])[:8])
        if exif_fields.get("focal_length"):
            add_rational(exif_entries, 37386, [float(exif_fields["focal_length"])])
        if exif_fields.get("focal_length_35mm"):
            add_short(exif_entries, 41989, [min(65535, max(1, int(exif_fields["focal_length_35mm"])))])
        if exif_fields.get("lens_make"):
            add_ascii(exif_entries, 42035, str(exif_fields["lens_make"]))
        if exif_fields.get("lens_model"):
            add_ascii(exif_entries, 42036, str(exif_fields["lens_model"]))

    unique_model = (
        f"{camera_make} {camera_model}".strip()
        if (camera_make and camera_model and camera_make.lower() not in camera_model.lower())
        else (camera_model or "UnJello Linear RAW")
    )

    add_long(entries, 254, [0])                      # NewSubfileType = full-resolution image
    add_long(entries, 256, [width])                  # ImageWidth
    add_long(entries, 257, [height])                 # ImageLength
    add_short(entries, 258, [16, 16, 16])            # BitsPerSample
    add_short(entries, 259, [1])                     # Compression = None (lossless)
    add_short(entries, 262, [34892])                 # PhotometricInterpretation = LinearRaw
    if camera_make:
        add_ascii(entries, 271, camera_make)         # Make
    if camera_model:
        add_ascii(entries, 272, camera_model)        # Model
    add_short(entries, 274, [1])                     # Orientation = TopLeft (upright)
    add_short(entries, 277, [3])                     # SamplesPerPixel = 3
    add_long(entries, 278, [height])                 # RowsPerStrip
    add_long(entries, 279, [len(pixel_bytes)])       # StripByteCounts
    add_short(entries, 284, [1])                     # PlanarConfiguration = Chunky
    add_ascii(entries, 305, software)                # Software
    if datetime_str:
        add_ascii(entries, 306, datetime_str[:19])
    if exif_entries:
        entries.append((34665, _TYPE_LONG, 1, struct.pack("<I", 0)))  # ExifIFDPointer placeholder
    add_byte(entries, 50706, [1, 4, 0, 0])           # DNGVersion = 1.4.0.0
    add_byte(entries, 50707, [1, 4, 0, 0])           # DNGBackwardVersion = 1.4.0.0
    add_ascii(entries, 50708, unique_model)          # UniqueCameraModel
    add_short(entries, 50714, [0, 0, 0])             # BlackLevel
    add_long(entries, 50717, [65535, 65535, 65535])  # WhiteLevel
    add_long(entries, 50719, [0, 0])                 # DefaultCropOrigin
    add_long(entries, 50720, [width, height])        # DefaultCropSize
    add_srational(entries, 50721, cm)                # ColorMatrix1
    add_rational(entries, 50728, neutral)            # AsShotNeutral
    add_srational(entries, 50730, [0.0])             # BaselineExposure
    add_short(entries, 50778, [int(calibration_illuminant_1)])  # CalibrationIlluminant1 (21=D65, 23=D50)
    add_long(entries, 50829, [0, 0, height, width])  # ActiveArea (top, left, bottom, right)
    entries.append((273, _TYPE_LONG, 1, struct.pack("<I", 0)))  # StripOffsets placeholder

    # Two-pass layout: IFD0 -> IFD0 extra -> ExifIFD (+ extra) -> Pixel Strip
    ifd0_offset = 8
    ifd0_probe, extra0_probe = _build_ifd_block(entries, ifd0_offset)
    exif_offset = ifd0_offset + len(ifd0_probe) + len(extra0_probe)

    exif_blob = b""
    if exif_entries:
        exif_ifd, exif_extra = _build_ifd_block(exif_entries, exif_offset)
        exif_blob = exif_ifd + exif_extra

    pixel_offset = exif_offset + len(exif_blob)

    # Patch ExifIFD pointer & StripOffsets into final IFD0
    final_entries: List[Tuple[int, int, int, bytes]] = []
    for tag, ftype, count, raw in entries:
        if tag == 34665:
            final_entries.append((tag, ftype, count, struct.pack("<I", exif_offset)))
        elif tag == 273:
            final_entries.append((tag, ftype, count, struct.pack("<I", pixel_offset)))
        else:
            final_entries.append((tag, ftype, count, raw))

    final_ifd0, final_extra0 = _build_ifd_block(final_entries, ifd0_offset)
    header = struct.pack("<2sHI", b"II", 42, ifd0_offset)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(header)
        f.write(final_ifd0)
        f.write(final_extra0)
        f.write(exif_blob)
        f.write(pixel_bytes)
    return output_path
