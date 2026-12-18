"""Handwriting feature extraction: HOG, LBP, contours, stroke geometry, slant, and spacing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern


@dataclass
class HandwritingFeaturesResult:
    feature_vector: np.ndarray
    metrics: Dict[str, Any]
    pixel_histogram: List[int]
    hog_preview: np.ndarray
    lbp_preview: np.ndarray
    contours_preview: np.ndarray
    edges_preview: np.ndarray


def extract_handwriting_features(
    image: np.ndarray,
    *,
    hog_size: int = 128,
) -> HandwritingFeaturesResult:
    """Compute HOG, LBP, contour geometry, stroke width, slant, spacing, and visual previews."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    resized = cv2.resize(gray, (hog_size, hog_size), interpolation=cv2.INTER_AREA)

    # Foreground mask (dark ink on light paper or inverted canvas)
    _, fg = cv2.threshold(resized, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if np.mean(resized) < 80.0:
        _, fg = cv2.threshold(resized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 1. HOG features + visualization
    hog_vec, hog_vis = hog(
        resized,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=True,
        feature_vector=True,
    )
    hog_vis_u8 = cv2.normalize(hog_vis, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # 2. Local Binary Patterns (LBP)
    lbp = local_binary_pattern(resized, P=16, R=2, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=18, range=(0, 18), density=True)
    lbp_vis_u8 = cv2.normalize(lbp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    lbp_vis_color = cv2.applyColorMap(lbp_vis_u8, cv2.COLORMAP_VIRIDIS)

    # 3. Contours, curvature & stroke geometry
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours_vis = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(contours_vis, contours, -1, (238, 211, 34), 1)

    areas: List[float] = []
    aspect_ratios: List[float] = []
    solidities: List[float] = []
    curvatures: List[float] = []
    centroids_x: List[float] = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 6.0:
            continue
        areas.append(area)
        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect_ratios.append(bw / max(1.0, float(bh)))
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidities.append(area / max(1.0, hull_area))
        centroids_x.append(x + bw / 2.0)

        # Estimate discrete boundary curvature via turning angles
        pts = cnt[:, 0, :]
        if len(pts) >= 6:
            v1 = pts[1:-1] - pts[:-2]
            v2 = pts[2:] - pts[1:-1]
            n1 = np.linalg.norm(v1, axis=1) + 1e-6
            n2 = np.linalg.norm(v2, axis=1) + 1e-6
            cos_t = np.clip(np.sum(v1 * v2, axis=1) / (n1 * n2), -1.0, 1.0)
            angles = np.arccos(cos_t)
            curvatures.append(float(np.mean(angles)))

    # 4. Stroke width via distance transform
    dist = cv2.distanceTransform((fg > 0).astype(np.uint8), cv2.DIST_L2, 3)
    nz_dist = dist[dist > 0]
    stroke_width_mean = float(np.mean(nz_dist) * 2.0) if nz_dist.size > 0 else 0.0
    stroke_width_std = float(np.std(nz_dist) * 2.0) if nz_dist.size > 0 else 0.0

    # 5. Writing slant via Sobel orientation on ink pixels
    gx = cv2.Sobel(resized, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(resized, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    mask_grad = (mag > 25.0) & (fg > 0)
    slant_deg = 0.0
    if np.any(mask_grad):
        angs = np.degrees(np.arctan2(gy[mask_grad], gx[mask_grad]))
        devs = ((angs + 90.0) % 180.0) - 90.0
        devs = devs[np.abs(devs) <= 45.0]
        if devs.size > 10:
            slant_deg = float(np.median(devs))

    # 6. Spacing estimates across sorted component centroids
    sorted_cx = sorted(centroids_x)
    gaps = [sorted_cx[i + 1] - sorted_cx[i] for i in range(len(sorted_cx) - 1)]
    char_spacing = float(np.median([g for g in gaps if g < 24.0])) if any(g < 24.0 for g in gaps) else 0.0
    word_spacing = float(np.median([g for g in gaps if g >= 24.0])) if any(g >= 24.0 for g in gaps) else 0.0

    # 7. Edge map & 256-bin pixel histogram
    edges = cv2.Canny(resized, 60, 160)
    edge_density = float(np.count_nonzero(edges)) / float(edges.size)
    hist = cv2.calcHist([resized], [0], None, [64], [0, 256]).flatten().astype(int).tolist()

    geom_vec = np.array(
        [
            stroke_width_mean / 10.0,
            stroke_width_std / 10.0,
            slant_deg / 45.0,
            float(np.mean(aspect_ratios)) if aspect_ratios else 1.0,
            float(np.mean(solidities)) if solidities else 0.5,
            float(np.mean(curvatures)) if curvatures else 0.0,
            char_spacing / 32.0,
            word_spacing / 64.0,
            edge_density,
            min(1.0, len(areas) / 80.0),
        ],
        dtype=np.float32,
    )

    combined = np.concatenate([hog_vec.astype(np.float32), lbp_hist.astype(np.float32), geom_vec])

    metrics: Dict[str, Any] = {
        "hog_dimensions": int(hog_vec.size),
        "lbp_dimensions": int(lbp_hist.size),
        "geometric_dimensions": int(geom_vec.size),
        "total_feature_dimensions": int(combined.size),
        "contour_count": len(areas),
        "connected_components": int(cv2.connectedComponents(fg)[0] - 1),
        "mean_aspect_ratio": round(float(np.mean(aspect_ratios)) if aspect_ratios else 0.0, 3),
        "mean_solidity": round(float(np.mean(solidities)) if solidities else 0.0, 3),
        "mean_curvature_rad": round(float(np.mean(curvatures)) if curvatures else 0.0, 3),
        "stroke_width_px": round(stroke_width_mean, 2),
        "stroke_width_std_px": round(stroke_width_std, 2),
        "writing_slant_deg": round(slant_deg, 2),
        "estimated_char_spacing_px": round(char_spacing, 2),
        "estimated_word_spacing_px": round(word_spacing, 2),
        "edge_density": round(edge_density, 4),
    }

    return HandwritingFeaturesResult(
        feature_vector=combined,
        metrics=metrics,
        pixel_histogram=hist,
        hog_preview=hog_vis_u8,
        lbp_preview=lbp_vis_color,
        contours_preview=contours_vis,
        edges_preview=edges,
    )


def extract_patch_descriptor(patch_gray: np.ndarray) -> np.ndarray:
    """Fast deterministic HOG + LBP + geometric feature vector for Handwriting DNA baseline SVM."""
    return extract_handwriting_features(patch_gray, hog_size=128).feature_vector
