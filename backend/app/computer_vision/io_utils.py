"""Safe image decoding, PDF rasterization (pypdfium2), and base64 encoding utilities."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageOps

from app.core.exceptions import DecodeVisionError


def decode_image_bytes(content: bytes) -> np.ndarray:
    """Decode PNG/JPG/BMP/WEBP bytes into an OpenCV BGR numpy array respecting EXIF orientation."""
    try:
        with Image.open(io.BytesIO(content)) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img)
            if pil_img.mode == "RGBA":
                # Composite transparency over clean white paper background
                background = Image.new("RGB", pil_img.size, (255, 255, 255))
                background.paste(pil_img, mask=pil_img.split()[3])
                rgb = np.array(background)
            else:
                rgb = np.array(pil_img.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception as exc:
        raise DecodeVisionError(
            "IMAGE_DECODE_FAILED",
            f"Unable to decode image bytes: {exc}",
            status_code=400,
        ) from exc


def render_pdf_pages(pdf_bytes: bytes, *, dpi: int = 200, max_pages: int = 20) -> List[np.ndarray]:
    """Rasterize PDF pages locally via pypdfium2 into BGR numpy arrays."""
    pages: List[np.ndarray] = []
    scale = dpi / 72.0
    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        total = min(len(doc), max_pages)
        for index in range(total):
            page = doc[index]
            bitmap = page.render(scale=scale)
            pil_img = bitmap.to_pil().convert("RGB")
            bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            pages.append(bgr)
            bitmap.close()
            page.close()
    finally:
        doc.close()
    return pages


def load_bgr_image(path: Path) -> np.ndarray:
    """Read an image file safely from disk."""
    data = path.read_bytes()
    return decode_image_bytes(data)


def encode_png_base64(image: np.ndarray, *, max_width: int = 1200) -> str:
    """Encode a grayscale or BGR image as a data:image/png;base64 URI, resizing oversized previews."""
    img = image
    if img.ndim == 2:
        pass
    elif img.ndim == 3 and img.shape[2] == 3:
        pass
    else:
        img = img[:, :, :3]

    h, w = img.shape[:2]
    if max_width > 0 and w > max_width:
        scale = max_width / float(w)
        img = cv2.resize(img, (max_width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise DecodeVisionError("IMAGE_ENCODE_FAILED", "Failed to encode preview image.", status_code=500)
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def resize_preserve_aspect(image: np.ndarray, target_size: int = 128, pad_value: int = 255) -> np.ndarray:
    """Resize image preserving aspect ratio and padding symmetrically to square target_size."""
    h, w = image.shape[:2]
    if h == 0 or w == 0:
        return np.full((target_size, target_size), pad_value, dtype=np.uint8)
    scale = target_size / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)

    if image.ndim == 2:
        canvas = np.full((target_size, target_size), pad_value, dtype=np.uint8)
    else:
        canvas = np.full((target_size, target_size, image.shape[2]), pad_value, dtype=np.uint8)

    y_off = (target_size - new_h) // 2
    x_off = (target_size - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    return canvas
