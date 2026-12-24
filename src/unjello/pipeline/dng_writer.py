"""Spec-compliant 16-bit Linear DNG (Adobe DNG 1.4 / TIFF-EP) writer.

Writes true uncompressed 16-bit linear sensor RGB data with standard DNG tags:
  - PhotometricInterpretation = 34892 (LinearRaw)
  - DNGVersion (50706) = 1.4.0.0
  - DNGBackwardVersion (50707) = 1.4.0.0
  - UniqueCameraModel (50708)
  - ColorMatrix1 (50721) & CalibrationIlluminant1 (50778 = D65)
  - AsShotNeutral (50728), BlackLevel (50714), WhiteLevel (50717)
Readable natively by Adobe Lightroom, Camera Raw, Capture One, Darktable, and RawTherapee.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

# TIFF field types
_TYPE_BYTE = 1
_TYPE_ASCII = 2
_TYPE_SHORT = 3
_TYPE_LONG = 4
_TYPE_RATIONAL = 5
_TYPE_SRATIONAL = 10


def _to_rational(val: float, denom: int = 10000) -> Tuple[int, int]:
    num = int(round(float(val) * denom))
    return num, denom


def write_linear_dng(
    output_path: Path,
    rgb_u16: np.ndarray,
    camera_make: str = "UnJello",
    camera_model: str = "UnJello Linear RAW",
    datetime_str: str = "",
    color_matrix_1: Optional[Sequence[float]] = None,
    as_shot_neutral: Optional[Sequence[float]] = None,
    software: str = "UnJello Rolling Shutter Repair",
) -> Path:
    """Write a valid Little-Endian 16-bit Linear DNG file from an (H, W, 3) uint16 array."""
    if rgb_u16.ndim != 3 or rgb_u16.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) uint16 array, got {rgb_u16.shape}")
    arr = np.ascontiguousarray(rgb_u16, dtype="<u2")
    height, width, _ = arr.shape
    pixel_bytes = arr.tobytes()

    # Identity-like sRGB-to-XYZ D65 fallback matrix if camera matrix unavailable
    cm = list(color_matrix_1) if color_matrix_1 and len(color_matrix_1) == 9 else [
        0.6722, -0.0635, -0.0963,
        -0.4287, 1.2460, 0.2028,
        -0.0908, 0.2162, 0.5668,
    ]
    neutral = list(as_shot_neutral) if as_shot_neutral and len(as_shot_neutral) == 3 else [1.0, 1.0, 1.0]

    # Build IFD entries: list of (tag_id, field_type, count, raw_value_bytes)
    entries: List[Tuple[int, int, int, bytes]] = []

    def add_short(tag: int, values: Sequence[int]) -> None:
        raw = b"".join(struct.pack("<H", int(v)) for v in values)
        entries.append((tag, _TYPE_SHORT, len(values), raw))

    def add_long(tag: int, values: Sequence[int]) -> None:
        raw = b"".join(struct.pack("<I", int(v)) for v in values)
        entries.append((tag, _TYPE_LONG, len(values), raw))

    def add_byte(tag: int, values: Sequence[int]) -> None:
        raw = bytes(int(v) & 0xFF for v in values)
        entries.append((tag, _TYPE_BYTE, len(values), raw))

    def add_ascii(tag: int, text: str) -> None:
        raw = text.encode("ascii", errors="replace") + b"\x00"
        entries.append((tag, _TYPE_ASCII, len(raw), raw))

    def add_rational(tag: int, values: Sequence[float]) -> None:
        raw = b""
        for v in values:
            n, d = _to_rational(max(0.0, float(v)), 10000)
            raw += struct.pack("<II", n, d)
        entries.append((tag, _TYPE_RATIONAL, len(values), raw))

    def add_srational(tag: int, values: Sequence[float]) -> None:
        raw = b""
        for v in values:
            n, d = _to_rational(float(v), 10000)
            raw += struct.pack("<ii", n, d)
        entries.append((tag, _TYPE_SRATIONAL, len(values), raw))

    # Core TIFF/EP + DNG LinearRaw tags
    add_long(254, [0])                   # NewSubfileType = full-resolution image
    add_long(256, [width])               # ImageWidth
    add_long(257, [height])              # ImageLength
    add_short(258, [16, 16, 16])         # BitsPerSample
    add_short(259, [1])                  # Compression = None (lossless)
    add_short(262, [34892])              # PhotometricInterpretation = LinearRaw
    if camera_make:
        add_ascii(271, camera_make)      # Make
    if camera_model:
        add_ascii(272, camera_model)     # Model
    add_short(274, [1])                  # Orientation = TopLeft
    add_short(277, [3])                  # SamplesPerPixel = 3
    add_long(278, [height])              # RowsPerStrip
    add_long(279, [len(pixel_bytes)])    # StripByteCounts
    add_short(284, [1])                  # PlanarConfiguration = Chunky
    add_ascii(305, software)             # Software
    if datetime_str:
        add_ascii(306, datetime_str[:19])
    add_byte(50706, [1, 4, 0, 0])        # DNGVersion = 1.4.0.0
    add_byte(50707, [1, 4, 0, 0])        # DNGBackwardVersion = 1.4.0.0
    add_ascii(50708, camera_model or "UnJello Linear RAW")  # UniqueCameraModel
    add_short(50714, [0, 0, 0])          # BlackLevel
    add_long(50717, [65535, 65535, 65535])  # WhiteLevel
    add_srational(50721, cm)             # ColorMatrix1
    add_rational(50728, neutral)         # AsShotNeutral
    add_short(50778, [21])               # CalibrationIlluminant1 = D65

    # Placeholder StripOffsets (tag 273) — resolved once IFD size & payload offsets are known
    strip_offset_placeholder_idx = len(entries)
    entries.append((273, _TYPE_LONG, 1, struct.pack("<I", 0)))

    # TIFF spec requires IFD entries sorted strictly by ascending tag ID
    entries.sort(key=lambda item: item[0])

    # Layout:
    # [0..8)                  TIFF Header ('II', 42, ifd_offset=8)
    # [8 .. 8 + 2 + 12*N + 4) IFD table + next_ifd_offset(0)
    # [...]                   Out-of-line tag payloads (aligned to 2 bytes)
    # [pixel_offset .. end)   Raw uncompressed 16-bit RGB image strip
    num_entries = len(entries)
    ifd_offset = 8
    ifd_size = 2 + num_entries * 12 + 4
    extra_data = bytearray()
    extra_base = ifd_offset + ifd_size

    # First pass: compute exact extra_data size (excluding StripOffsets which fits inline)
    packed_entries: List[Tuple[int, int, int, bytes]] = []
    for tag, ftype, count, raw in entries:
        if len(raw) <= 4:
            val_field = raw.ljust(4, b"\x00")
            packed_entries.append((tag, ftype, count, val_field))
        else:
            offset = extra_base + len(extra_data)
            extra_data.extend(raw)
            if len(extra_data) % 2 != 0:
                extra_data.append(0)
            packed_entries.append((tag, ftype, count, struct.pack("<I", offset)))

    # Align pixel strip on 4-byte boundary
    while (extra_base + len(extra_data)) % 4 != 0:
        extra_data.append(0)
    pixel_offset = extra_base + len(extra_data)

    # Patch StripOffsets (tag 273)
    final_ifd_bytes = bytearray(struct.pack("<H", num_entries))
    for tag, ftype, count, val_field in packed_entries:
        if tag == 273:
            val_field = struct.pack("<I", pixel_offset)
        final_ifd_bytes.extend(struct.pack("<HHI", tag, ftype, count))
        final_ifd_bytes.extend(val_field)
    final_ifd_bytes.extend(struct.pack("<I", 0))  # Next IFD = 0

    header = struct.pack("<2sHI", b"II", 42, ifd_offset)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(header)
        f.write(final_ifd_bytes)
        f.write(extra_data)
        f.write(pixel_bytes)

    return output_path
