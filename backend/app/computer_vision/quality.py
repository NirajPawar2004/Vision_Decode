"""Image quality analysis for handwriting pages and Toolkit Lab 8."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np


@dataclass
class QualityAssessment:
    width: int
    height: int
    resolution_mp: float
    blur_laplacian_var: float
    brightness_mean: float
    contrast_std: float
    noise_estimate: float
    foreground_coverage: float
    quality_score: float
    suitability: str
    is_acceptable: bool
    issues: List[str]
    suggestions: List[str]


def analyze_image_quality(image: np.ndarray, *, strict_handwriting: bool = True) -> QualityAssessment:
    """Compute real resolution, blur, brightness, contrast, noise, and foreground coverage metrics."""
    if image is None or image.size == 0:
        return QualityAssessment(
            width=0,
            height=0,
            resolution_mp=0.0,
            blur_laplacian_var=0.0,
            brightness_mean=0.0,
            contrast_std=0.0,
            noise_estimate=0.0,
            foreground_coverage=0.0,
            quality_score=0.0,
            suitability="Rejected",
            is_acceptable=False,
            issues=["Empty or corrupted image matrix."],
            suggestions=["Upload a valid, readable handwriting image."],
        )

    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

    resolution_mp = round((w * h) / 1_000_000.0, 3)
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    # Estimate high-frequency sensor/paper noise via residual against 3x3 median blur
    smoothed = cv2.medianBlur(gray, 3)
    noise_est = float(np.mean(np.abs(gray.astype(np.float32) - smoothed.astype(np.float32))))

    # Foreground ink ratio via Otsu thresholding (handle dark-on-light and light-on-dark)
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    fg_ratio = float(np.count_nonzero(otsu)) / float(w * h)
    # If canvas looks inverted (most pixels marked foreground), invert mask
    if fg_ratio > 0.65:
        fg_ratio = 1.0 - fg_ratio

    issues: List[str] = []
    suggestions: List[str] = []
    score = 100.0

    if min(w, h) < 160:
        issues.append("Very low resolution image (minimum side below 160 px).")
        suggestions.append("Scan or photograph the page at higher resolution (>= 800 px wide).")
        score -= 45.0
    elif min(w, h) < 400:
        issues.append("Modest resolution; fine stroke details may soften.")
        suggestions.append("Use at least 150–300 DPI or a sharper close-up camera frame.")
        score -= 12.0

    if contrast < 8.0 or fg_ratio < 0.003:
        issues.append("Blank page or nearly invisible handwriting contrast.")
        suggestions.append("Ensure dark pen ink on plain white or light paper.")
        score -= 65.0
    elif strict_handwriting and fg_ratio < 0.007:
        issues.append("Insufficient handwriting density on the page.")
        suggestions.append("Provide a page containing multiple written lines or sentences.")
        score -= 35.0

    if blur_var < 30.0:
        issues.append(f"Extremely blurry image (Laplacian variance {blur_var:.1f}).")
        suggestions.append("Refocus the camera or stabilize the scanner before capturing.")
        score -= 40.0
    elif blur_var < 85.0:
        issues.append(f"Slight motion or focus blur (Laplacian variance {blur_var:.1f}).")
        suggestions.append("Improve lighting and keep camera steady for crisper strokes.")
        score -= 12.0

    if brightness < 55.0:
        issues.append("Page is severely underexposed / dark.")
        suggestions.append("Capture in brighter, even indirect lighting.")
        score -= 20.0
    elif brightness > 245.0 and contrast < 15.0:
        issues.append("Page is overexposed / washed out.")
        suggestions.append("Avoid direct flash glare on white paper.")
        score -= 20.0

    if noise_est > 14.0:
        issues.append("High background grain or JPEG compression artifacts.")
        suggestions.append("Save as lossless PNG or scan with less compression noise.")
        score -= 15.0

    score = max(0.0, min(100.0, round(score, 1)))
    is_acceptable = (
        min(w, h) >= 160
        and contrast >= 8.0
        and fg_ratio >= (0.006 if strict_handwriting else 0.002)
        and blur_var >= 22.0
        and score >= 40.0
    )

    if not is_acceptable:
        suitability = "Rejected"
    elif score >= 85.0:
        suitability = "Excellent"
    elif score >= 70.0:
        suitability = "Good"
    else:
        suitability = "Acceptable"

    if not suggestions:
        suggestions.append("Image quality is suitable for handwriting analysis and recognition.")

    return QualityAssessment(
        width=w,
        height=h,
        resolution_mp=resolution_mp,
        blur_laplacian_var=round(blur_var, 2),
        brightness_mean=round(brightness, 2),
        contrast_std=round(contrast, 2),
        noise_estimate=round(noise_est, 2),
        foreground_coverage=round(fg_ratio, 4),
        quality_score=score,
        suitability=suitability,
        is_acceptable=is_acceptable,
        issues=issues,
        suggestions=suggestions,
    )
