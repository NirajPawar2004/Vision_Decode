"""File signature verification, path sanitization, and archive/upload safety checks."""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Set

from PIL import Image, UnidentifiedImageError
from pypdf import PdfReader

from app.core.exceptions import DecodeVisionError

ALLOWED_IMAGE_FORMATS: Set[str] = {"PNG", "JPEG", "BMP", "WEBP"}
_FILENAME_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass
class ValidatedUpload:
    """Metadata returned after content-based file validation."""

    sanitized_name: str
    detected_kind: str  # "PNG" | "JPEG" | "BMP" | "PDF"
    size_bytes: int
    sha256: str
    page_count: int
    width: int | None = None
    height: int | None = None


def sanitize_filename(filename: str, default_stem: str = "upload") -> str:
    """Strip directory components and unsafe characters to prevent path traversal."""
    base = Path(filename or default_stem).name
    cleaned = _FILENAME_SAFE_RE.sub("_", base).strip("._")
    if not cleaned:
        cleaned = default_stem
    return cleaned[:120]


def safe_resolve_under(base_dir: Path, relative_path: str) -> Path:
    """Resolve a user-supplied relative path strictly beneath base_dir."""
    base_resolved = base_dir.resolve()
    target = (base_resolved / relative_path).resolve()
    if target == base_resolved or base_resolved not in target.parents:
        raise DecodeVisionError(
            "PATH_TRAVERSAL_BLOCKED",
            "Blocked invalid path outside the local application workspace.",
            status_code=400,
        )
    return target


def detect_magic_format(data: bytes) -> str:
    """Inspect leading magic bytes rather than trusting filename extensions."""
    if len(data) < 8:
        return "UNKNOWN"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if data.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if data.startswith(b"BM"):
        return "BMP"
    if data.startswith(b"%PDF-"):
        return "PDF"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    return "UNKNOWN"


def validate_uploaded_bytes(
    filename: str,
    content: bytes,
    *,
    allow_pdf: bool = True,
    max_upload_mb: int = 25,
    max_pdf_pages: int = 20,
    max_image_pixels: int = 40_000_000,
) -> ValidatedUpload:
    """Validate uploaded file bytes using magic headers, image decoding, and PDF inspection."""
    if not content:
        raise DecodeVisionError(
            "EMPTY_UPLOAD",
            "Uploaded file is empty.",
            status_code=400,
            hint="Select a valid non-empty PNG, JPG, JPEG, BMP, or PDF file.",
        )

    max_bytes = max_upload_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise DecodeVisionError(
            "FILE_TOO_LARGE",
            f"File exceeds maximum upload limit of {max_upload_mb} MB.",
            status_code=413,
            hint="Compress or split the document into smaller batches.",
        )

    sanitized = sanitize_filename(filename)
    magic = detect_magic_format(content)
    sha256 = hashlib.sha256(content).hexdigest()

    if magic == "PDF":
        if not allow_pdf:
            raise DecodeVisionError(
                "UNSUPPORTED_FILE_FORMAT",
                "PDF files are not accepted for this operation.",
                status_code=400,
                hint="Upload a PNG, JPG, JPEG, or BMP image instead.",
            )
        try:
            reader = PdfReader(io.BytesIO(content))
            if reader.is_encrypted:
                raise DecodeVisionError(
                    "ENCRYPTED_PDF",
                    "Password-protected PDF files cannot be processed.",
                    status_code=400,
                    hint="Decrypt or export the PDF without password protection first.",
                )
            page_count = len(reader.pages)
        except DecodeVisionError:
            raise
        except Exception as exc:
            raise DecodeVisionError(
                "CORRUPTED_PDF",
                f"PDF document could not be parsed: {exc}",
                status_code=400,
            ) from exc

        if page_count == 0:
            raise DecodeVisionError(
                "EMPTY_PDF",
                "PDF contains zero pages.",
                status_code=400,
            )
        if page_count > max_pdf_pages:
            raise DecodeVisionError(
                "PDF_PAGE_LIMIT_EXCEEDED",
                f"PDF has {page_count} pages, exceeding the safety limit of {max_pdf_pages} pages.",
                status_code=400,
                hint=f"Split the PDF into documents of {max_pdf_pages} pages or fewer.",
            )

        return ValidatedUpload(
            sanitized_name=sanitized,
            detected_kind="PDF",
            size_bytes=len(content),
            sha256=sha256,
            page_count=page_count,
        )

    if magic not in ALLOWED_IMAGE_FORMATS:
        raise DecodeVisionError(
            "UNSUPPORTED_FILE_FORMAT",
            "Unsupported or invalid file content. Only PNG, JPG, JPEG, BMP, and PDF are supported.",
            status_code=400,
            hint="Verify the file is not corrupted or renamed from another format.",
        )

    # Guard against decompression bombs and verify actual image pixels
    previous_max = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_image_pixels
    try:
        with Image.open(io.BytesIO(content)) as img:
            img.verify()
        with Image.open(io.BytesIO(content)) as img:
            width, height = img.size
            if width <= 0 or height <= 0 or (width * height) > max_image_pixels:
                raise DecodeVisionError(
                    "IMAGE_DIMENSIONS_INVALID",
                    f"Image dimensions ({width}x{height}) exceed safety limits.",
                    status_code=400,
                )
    except DecodeVisionError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, Exception) as exc:
        raise DecodeVisionError(
            "INVALID_IMAGE",
            f"Image file is corrupted or exceeds safe resolution limits: {exc}",
            status_code=400,
        ) from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_max

    return ValidatedUpload(
        sanitized_name=sanitized,
        detected_kind=magic,
        size_bytes=len(content),
        sha256=sha256,
        page_count=1,
        width=width,
        height=height,
    )


def safe_extract_zip(archive_bytes: bytes, dest_dir: Path, max_total_bytes: int = 250 * 1024 * 1024) -> int:
    """Safely extract a backup ZIP archive with Zip-Slip and Zip-Bomb guards."""
    dest_resolved = dest_dir.resolve()
    total_uncompressed = 0
    extracted_count = 0

    with zipfile.ZipFile(io.BytesIO(archive_bytes), "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            total_uncompressed += info.file_size
            if total_uncompressed > max_total_bytes:
                raise DecodeVisionError(
                    "ARCHIVE_TOO_LARGE",
                    "Backup archive exceeds maximum safe uncompressed size.",
                    status_code=400,
                )
            target_path = (dest_resolved / info.filename).resolve()
            if dest_resolved not in target_path.parents:
                raise DecodeVisionError(
                    "PATH_TRAVERSAL_BLOCKED",
                    f"Blocked unsafe archive member path: {info.filename}",
                    status_code=400,
                )
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(target_path, "wb") as dst:
                dst.write(src.read())
            extracted_count += 1
    return extracted_count
