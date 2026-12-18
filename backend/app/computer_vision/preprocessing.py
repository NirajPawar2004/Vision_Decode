"""15-stage Handwriting DNA preprocessing, normalization, patch extraction, and duplicate detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import cv2
import imagehash
import numpy as np
from PIL import Image

from app.computer_vision.io_utils import resize_preserve_aspect
from app.computer_vision.quality import QualityAssessment, analyze_image_quality


@dataclass
class PreprocessedPageResult:
    quality: QualityAssessment
    perceptual_hash: str
    grayscale_image: np.ndarray
    normalized_image: np.ndarray
    binary_foreground_mask: np.ndarray
    cropped_page: np.ndarray
    lines_preview: np.ndarray
    line_boxes: List[Tuple[int, int, int, int]]
    patches: List[np.ndarray]
    metrics: Dict[str, Any]


def compute_perceptual_hash(image: np.ndarray) -> str:
    """Compute perceptual hash (pHash) for near-duplicate page detection."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    pil = Image.fromarray(gray)
    return str(imagehash.phash(pil))


def hamming_distance_hex(hash_a: str, hash_b: str) -> int:
    try:
        return imagehash.hex_to_hash(hash_a) - imagehash.hex_to_hash(hash_b)
    except Exception:
        return 64


def _estimate_skew_angle(fg_mask: np.ndarray) -> float:
    """Estimate dominant text-line skew angle in degrees within [-15, 15]."""
    coords = np.column_stack(np.where(fg_mask > 0))
    if len(coords) < 50:
        return 0.0
    # Use morphological horizontal smear to connect words along lines before measuring orientation
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
    smeared = cv2.dilate(fg_mask, kernel, iterations=1)
    lines = cv2.HoughLinesP(
        smeared,
        rho=1,
        theta=np.pi / 180.0,
        threshold=60,
        minLineLength=max(40, fg_mask.shape[1] // 10),
        maxLineGap=20,
    )
    angles: List[float] = []
    if lines is not None:
        for line in lines[:, 0, :]:
            x1, y1, x2, y2 = line
            dx = x2 - x1
            dy = y2 - y1
            if abs(dx) > 20:
                deg = float(np.degrees(np.arctan2(dy, dx)))
                if -15.0 <= deg <= 15.0:
                    angles.append(deg)
    if not angles:
        return 0.0
    median_angle = float(np.median(angles))
    return median_angle if abs(median_angle) >= 0.4 else 0.0


def _rotate_image(image: np.ndarray, angle_deg: float, border_value: int = 255) -> np.ndarray:
    if abs(angle_deg) < 0.4:
        return image
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def _correct_90deg_orientation(gray: np.ndarray) -> Tuple[np.ndarray, int]:
    """Detect if a scanned page was rotated 90 degrees sideways using horizontal projection variance."""
    def proj_score(img: np.ndarray) -> float:
        small = cv2.resize(img, (min(400, img.shape[1]), min(400, img.shape[0])), interpolation=cv2.INTER_AREA)
        _, inv = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        row_sums = np.sum(inv > 0, axis=1).astype(np.float32)
        return float(np.var(row_sums))

    s0 = proj_score(gray)
    rot90 = cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)
    s90 = proj_score(rot90)
    # Only rotate 90 degrees if vertical projection variance strongly dominates horizontal (> 1.45x)
    if s90 > s0 * 1.45 and gray.shape[1] > gray.shape[0]:
        return rot90, 90
    return gray, 0


def _extract_lines_and_patches(
    clean_gray: np.ndarray, fg_mask: np.ndarray, patch_size: int = 128
) -> Tuple[List[Tuple[int, int, int, int]], List[np.ndarray]]:
    """Segment text lines and extract quality-filtered handwriting patches."""
    h, w = fg_mask.shape[:2]
    row_hist = np.sum(fg_mask > 0, axis=1)
    line_thresh = max(2, int(w * 0.005))
    in_line = False
    start_y = 0
    raw_lines: List[Tuple[int, int]] = []
    for y in range(h):
        if row_hist[y] > line_thresh and not in_line:
            in_line = True
            start_y = y
        elif row_hist[y] <= line_thresh and in_line:
            in_line = False
            if y - start_y >= 10:
                raw_lines.append((start_y, y))
    if in_line and h - start_y >= 10:
        raw_lines.append((start_y, h))

    # Merge tiny vertical gaps within lines
    merged_lines: List[Tuple[int, int]] = []
    for sy, ey in raw_lines:
        if merged_lines and sy - merged_lines[-1][1] < 8:
            merged_lines[-1] = (merged_lines[-1][0], ey)
        else:
            merged_lines.append((sy, ey))

    line_boxes: List[Tuple[int, int, int, int]] = []
    patches: List[np.ndarray] = []

    for sy, ey in merged_lines:
        line_mask = fg_mask[sy:ey, :]
        cols = np.where(np.sum(line_mask > 0, axis=0) > 0)[0]
        if len(cols) < 12:
            continue
        sx, ex = int(cols[0]), int(cols[-1]) + 1
        pad = 4
        y0 = max(0, sy - pad)
        y1 = min(h, ey + pad)
        x0 = max(0, sx - pad)
        x1 = min(w, ex + pad)
        line_boxes.append((x0, y0, x1 - x0, y1 - y0))

        # Segment line into word/window patches
        line_crop = clean_gray[y0:y1, x0:x1]
        mask_crop = fg_mask[y0:y1, x0:x1]
        lh, lw = line_crop.shape[:2]
        win_w = max(lh, min(lw, int(lh * 1.6)))
        stride = max(24, int(win_w * 0.65))
        if lw <= win_w:
            patch = resize_preserve_aspect(line_crop, patch_size, pad_value=255)
            ink_ratio = float(np.count_nonzero(mask_crop)) / float(mask_crop.size)
            if ink_ratio >= 0.015:
                patches.append(patch)
        else:
            for cx in range(0, lw - win_w + stride, stride):
                wx0 = min(cx, lw - win_w)
                wx1 = wx0 + win_w
                sub_crop = line_crop[:, wx0:wx1]
                sub_mask = mask_crop[:, wx0:wx1]
                ink_ratio = float(np.count_nonzero(sub_mask)) / float(sub_mask.size)
                if ink_ratio >= 0.018:
                    patches.append(resize_preserve_aspect(sub_crop, patch_size, pad_value=255))
                if wx1 >= lw:
                    break

    # Fallback grid sampling when handwriting is arranged non-linearly
    if len(patches) < 4 and np.count_nonzero(fg_mask) > 100:
        grid = max(96, min(h, w) // 4)
        for gy in range(0, max(1, h - grid + 1), max(48, grid // 2)):
            for gx in range(0, max(1, w - grid + 1), max(48, grid // 2)):
                sub_mask = fg_mask[gy : gy + grid, gx : gx + grid]
                if sub_mask.size == 0:
                    continue
                ink_ratio = float(np.count_nonzero(sub_mask)) / float(sub_mask.size)
                if ink_ratio >= 0.025:
                    sub_crop = clean_gray[gy : gy + grid, gx : gx + grid]
                    patches.append(resize_preserve_aspect(sub_crop, patch_size, pad_value=255))
                if len(patches) >= 48:
                    break
            if len(patches) >= 48:
                break

    return line_boxes, patches[:64]


def run_handwriting_preprocessing(
    image: np.ndarray,
    *,
    patch_size: int = 128,
    strict_handwriting: bool = True,
) -> PreprocessedPageResult:
    """Execute the 15-stage Handwriting DNA preprocessing pipeline on a page image."""
    # 1. Quality validation
    quality = analyze_image_quality(image, strict_handwriting=strict_handwriting)
    phash = compute_perceptual_hash(image)

    # 2. Grayscale conversion
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()

    # Cap extreme scan resolutions while preserving stroke sharpness
    max_dim = 2200
    if max(gray.shape[:2]) > max_dim:
        scale = max_dim / float(max(gray.shape[:2]))
        gray = cv2.resize(
            gray,
            (max(1, int(gray.shape[1] * scale)), max(1, int(gray.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )

    # 3. Orientation correction
    gray, rot_90_applied = _correct_90deg_orientation(gray)

    # 4. Background normalization (illumination correction via morphological closing)
    bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, bg_kernel)
    norm_bg = cv2.divide(gray.astype(np.float32), np.maximum(background.astype(np.float32), 1.0), scale=255.0)
    norm_bg = np.clip(norm_bg, 0, 255).astype(np.uint8)

    # 5. Noise reduction
    denoised = cv2.bilateralFilter(norm_bg, d=5, sigmaColor=25, sigmaSpace=25)

    # 6. Adaptive & Otsu thresholding fusion for clean foreground mask
    _, otsu_inv = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    adapt_inv = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 11
    )
    fg_mask = cv2.bitwise_and(otsu_inv, adapt_inv)
    # Remove tiny 1-2px speckles
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # 7. Deskewing based on dominant text-line angle
    skew_angle = _estimate_skew_angle(fg_mask)
    if abs(skew_angle) >= 0.4:
        denoised = _rotate_image(denoised, skew_angle, border_value=255)
        fg_mask = _rotate_image(fg_mask, skew_angle, border_value=0)
        _, fg_mask = cv2.threshold(fg_mask, 127, 255, cv2.THRESH_BINARY)

    # 8. Foreground extraction (clean ink on pure white canvas)
    clean_canvas = np.where(fg_mask > 0, denoised, 255).astype(np.uint8)

    # 9. Margin removal
    ys, xs = np.where(fg_mask > 0)
    if len(xs) > 0 and len(ys) > 0:
        pad = 16
        x0 = max(0, int(xs.min()) - pad)
        y0 = max(0, int(ys.min()) - pad)
        x1 = min(clean_canvas.shape[1], int(xs.max()) + pad + 1)
        y1 = min(clean_canvas.shape[0], int(ys.max()) + pad + 1)
        cropped_page = clean_canvas[y0:y1, x0:x1]
        cropped_mask = fg_mask[y0:y1, x0:x1]
    else:
        cropped_page = clean_canvas
        cropped_mask = fg_mask

    # 10-14. Line segmentation, patch extraction, aspect-preserving resize, quality filter
    line_boxes, patches = _extract_lines_and_patches(cropped_page, cropped_mask, patch_size=patch_size)

    # Estimate physical image stroke width & slant angle from cropped mask
    dist = cv2.distanceTransform((cropped_mask > 0).astype(np.uint8), cv2.DIST_L2, 3)
    nonzero_dist = dist[dist > 0]
    stroke_width_px = float(np.median(nonzero_dist) * 2.0) if nonzero_dist.size > 0 else 0.0

    # Estimate local character slant via Sobel gradient orientation
    gx = cv2.Sobel(cropped_page, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(cropped_page, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    strong = (mag > 25.0) & (cropped_mask > 0)
    slant_angle = 0.0
    if np.any(strong):
        edge_angles = np.degrees(np.arctan2(gy[strong], gx[strong]))
        # Vertical strokes have gradient ~0 or 180 deg; convert to slant relative to vertical
        vertical_dev = ((edge_angles + 90.0) % 180.0) - 90.0
        vertical_dev = vertical_dev[np.abs(vertical_dev) <= 45.0]
        if vertical_dev.size > 20:
            slant_angle = float(np.median(vertical_dev))

    # Baseline alignment consistency across segmented lines
    baseline_offsets = [y + bh for (_, y, _, bh) in line_boxes]
    baseline_score = 100.0
    if len(line_boxes) >= 2:
        line_heights = [bh for (_, _, _, bh) in line_boxes]
        cv_height = float(np.std(line_heights) / max(1.0, np.mean(line_heights)))
        baseline_score = round(max(0.0, min(100.0, 100.0 * (1.0 - cv_height))), 1)

    # Draw line overlay preview
    lines_preview = cv2.cvtColor(cropped_page, cv2.COLOR_GRAY2BGR)
    for idx, (lx, ly, lw, lh) in enumerate(line_boxes):
        cv2.rectangle(lines_preview, (lx, ly), (lx + lw, ly + lh), (238, 211, 34), 2)
        cv2.putText(
            lines_preview,
            f"L{idx + 1}",
            (lx + 2, max(14, ly + 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (246, 92, 139),
            1,
            cv2.LINE_AA,
        )

    metrics = {
        "rotation_90_applied": rot_90_applied,
        "skew_angle_deg": round(skew_angle, 2),
        "slant_angle_deg": round(slant_angle, 2),
        "stroke_width_px": round(stroke_width_px, 2),
        "baseline_consistency": baseline_score,
        "line_count": len(line_boxes),
        "patch_count": len(patches),
        "foreground_coverage": quality.foreground_coverage,
        "quality_score": quality.quality_score,
        "cropped_width": int(cropped_page.shape[1]),
        "cropped_height": int(cropped_page.shape[0]),
    }

    return PreprocessedPageResult(
        quality=quality,
        perceptual_hash=phash,
        grayscale_image=gray,
        normalized_image=clean_canvas,
        binary_foreground_mask=fg_mask,
        cropped_page=cropped_page,
        lines_preview=lines_preview,
        line_boxes=line_boxes,
        patches=patches,
        metrics=metrics,
    )
