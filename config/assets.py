"""Validation and metadata helpers for uploaded Hero Carousel assets."""

from __future__ import annotations

import hashlib
import os
import struct
import uuid
from dataclasses import dataclass
from typing import Optional

MAX_HERO_ASSET_BYTES = 650 * 1024
MIN_HERO_WIDTH = 320
MAX_HERO_WIDTH = 4096
MIN_HERO_HEIGHT = 160
MAX_HERO_HEIGHT = 4096

ALLOWED_HERO_MIME_BY_FORMAT = {
    "png": "image/png",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
}

ALLOWED_HERO_EXTENSIONS_BY_FORMAT = {
    "png": {".png"},
    "jpeg": {".jpg", ".jpeg"},
    "webp": {".webp"},
}


class HeroAssetValidationError(ValueError):
    """Raised when an uploaded hero graphic fails format, size, or dimension checks."""


@dataclass(frozen=True)
class ValidatedHeroAsset:
    asset_id: str
    content_type: str
    image_format: str
    width: int
    height: int
    size_bytes: int
    sha256: str
    filename: str
    data: bytes


def _parse_png_dimensions(data: bytes) -> tuple[int, int]:
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        raise HeroAssetValidationError("Invalid PNG header.")
    width, height = struct.unpack(">II", data[16:24])
    return width, height


def _parse_jpeg_dimensions(data: bytes) -> tuple[int, int]:
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        raise HeroAssetValidationError("Invalid JPEG header.")
    index = 2
    length = len(data)
    sof_markers = {
        0xC0,
        0xC1,
        0xC2,
        0xC3,
        0xC5,
        0xC6,
        0xC7,
        0xC9,
        0xCA,
        0xCB,
        0xCD,
        0xCE,
        0xCF,
    }
    while index < length:
        while index < length and data[index] == 0xFF:
            index += 1
        if index >= length:
            break
        marker = data[index]
        index += 1
        if marker in (0xD8, 0xD9, 0x00) or (0xD0 <= marker <= 0xD7):
            continue
        if index + 2 > length:
            break
        segment_len = struct.unpack(">H", data[index : index + 2])[0]
        if segment_len < 2 or index + segment_len > length:
            raise HeroAssetValidationError("Corrupt JPEG segment length.")
        if marker in sof_markers:
            if segment_len < 7 or index + 7 > length:
                raise HeroAssetValidationError("Truncated JPEG frame header.")
            height, width = struct.unpack(">HH", data[index + 3 : index + 7])
            return width, height
        index += segment_len
    raise HeroAssetValidationError("Could not determine JPEG pixel dimensions.")


def _parse_webp_dimensions(data: bytes) -> tuple[int, int]:
    if len(data) < 30 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        raise HeroAssetValidationError("Invalid WebP RIFF header.")
    chunk_type = data[12:16]
    if chunk_type == b"VP8 ":
        if len(data) < 30 or data[23:26] != b"\x9d\x01\x2a":
            raise HeroAssetValidationError("Invalid WebP VP8 keyframe header.")
        raw_w, raw_h = struct.unpack("<HH", data[26:30])
        return raw_w & 0x3FFF, raw_h & 0x3FFF
    if chunk_type == b"VP8L":
        if len(data) < 25 or data[20] != 0x2F:
            raise HeroAssetValidationError("Invalid WebP VP8L header.")
        bits = struct.unpack("<I", data[21:25])[0]
        width = (bits & 0x3FFF) + 1
        height = ((bits >> 14) & 0x3FFF) + 1
        return width, height
    if chunk_type == b"VP8X":
        if len(data) < 30:
            raise HeroAssetValidationError("Truncated WebP VP8X header.")
        width = int.from_bytes(data[24:27], "little") + 1
        height = int.from_bytes(data[27:30], "little") + 1
        return width, height
    raise HeroAssetValidationError("Unsupported WebP chunk layout.")


def detect_hero_image_format(data: bytes) -> tuple[str, int, int]:
    """Detect image format by magic bytes and extract pixel width and height."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        width, height = _parse_png_dimensions(data)
        return "png", width, height
    if data.startswith(b"\xff\xd8\xff"):
        width, height = _parse_jpeg_dimensions(data)
        return "jpeg", width, height
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        width, height = _parse_webp_dimensions(data)
        return "webp", width, height
    raise HeroAssetValidationError("Only PNG, JPEG, and WebP images are supported.")


def validate_hero_image_bytes(
    data: bytes,
    *,
    filename: str = "",
    declared_content_type: Optional[str] = None,
    max_bytes: int = MAX_HERO_ASSET_BYTES,
) -> ValidatedHeroAsset:
    """Validate uploaded hero image bytes, MIME type, filename extension, size, and pixel dimensions."""
    if not data:
        raise HeroAssetValidationError("Image file is empty.")
    if len(data) > max_bytes:
        raise HeroAssetValidationError(
            f"Image file size ({len(data)} bytes) exceeds the {max_bytes // 1024} KB limit."
        )

    image_format, width, height = detect_hero_image_format(data)
    canonical_mime = ALLOWED_HERO_MIME_BY_FORMAT[image_format]

    if declared_content_type:
        normalized_mime = declared_content_type.split(";", 1)[0].strip().lower()
        if normalized_mime in {"image/jpg", "image/pjpeg"}:
            normalized_mime = "image/jpeg"
        if normalized_mime and normalized_mime != canonical_mime:
            raise HeroAssetValidationError(
                f"Declared content type '{declared_content_type}' does not match detected {image_format.upper()} file."
            )

    clean_filename = os.path.basename(filename or "").strip()
    if clean_filename:
        _, ext = os.path.splitext(clean_filename)
        if ext and ext.lower() not in ALLOWED_HERO_EXTENSIONS_BY_FORMAT[image_format]:
            raise HeroAssetValidationError(
                f"File extension '{ext}' does not match detected {image_format.upper()} format."
            )
    else:
        ext_default = ".jpg" if image_format == "jpeg" else f".{image_format}"
        clean_filename = f"hero-slide{ext_default}"

    if not (MIN_HERO_WIDTH <= width <= MAX_HERO_WIDTH and MIN_HERO_HEIGHT <= height <= MAX_HERO_HEIGHT):
        raise HeroAssetValidationError(
            f"Image dimensions {width}x{height}px must be between "
            f"{MIN_HERO_WIDTH}x{MIN_HERO_HEIGHT}px and {MAX_HERO_WIDTH}x{MAX_HERO_HEIGHT}px."
        )

    sha256 = hashlib.sha256(data).hexdigest()
    asset_id = f"hero_{uuid.uuid4().hex[:20]}"
    return ValidatedHeroAsset(
        asset_id=asset_id,
        content_type=canonical_mime,
        image_format=image_format,
        width=width,
        height=height,
        size_bytes=len(data),
        sha256=sha256,
        filename=clean_filename[:120],
        data=data,
    )
