"""Toolkit Labs computer vision operations: Image Processing Studio, Edge Detection, Document Scanner."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def apply_studio_operation(image: np.ndarray, operation: str, params: Dict[str, Any]) -> np.ndarray:
    """Execute Image Processing Studio operation on BGR image."""
    op = operation.lower().strip()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()

    k = int(params.get("kernel_size", 5))
    if k % 2 == 0:
        k += 1
    k = max(3, min(31, k))
    thresh_val = max(0, min(255, int(params.get("threshold", 127))))

    if op == "grayscale":
        return gray
    if op == "binary":
        _, out = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)
        return out
    if op == "adaptive":
        block = max(3, k if k >= 3 else 11)
        c_val = int(params.get("c", 9))
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, c_val)
    if op == "otsu":
        _, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return out
    if op == "gaussian_blur":
        return cv2.GaussianBlur(image, (k, k), 0)
    if op == "median_blur":
        return cv2.medianBlur(image, k)
    if op == "bilateral":
        sigma = float(params.get("sigma", 75))
        return cv2.bilateralFilter(image, d=min(15, k), sigmaColor=sigma, sigmaSpace=sigma)
    if op == "denoise":
        h_strength = float(params.get("strength", 10))
        if image.ndim == 3:
            return cv2.fastNlMeansDenoisingColored(image, None, h_strength, h_strength, 7, 21)
        return cv2.fastNlMeansDenoising(gray, None, h_strength, 7, 21)
    if op == "contrast":
        alpha = float(params.get("alpha", 1.4))
        beta = float(params.get("beta", 10))
        return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    if op == "clahe":
        clip = float(params.get("clip_limit", 2.5))
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
        if image.ndim == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return clahe.apply(gray)
    if op == "sharpen":
        amount = float(params.get("amount", 1.0))
        kernel = np.array([[0, -1, 0], [-1, 4 + amount, -1], [0, -1, 0]], dtype=np.float32)
        return cv2.filter2D(image, -1, kernel)
    if op == "dilate":
        kernel = np.ones((k, k), np.uint8)
        return cv2.dilate(gray, kernel, iterations=1)
    if op == "erode":
        kernel = np.ones((k, k), np.uint8)
        return cv2.erode(gray, kernel, iterations=1)
    if op == "open":
        kernel = np.ones((k, k), np.uint8)
        return cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
    if op == "close":
        kernel = np.ones((k, k), np.uint8)
        return cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)

    raise ValueError(f"Unsupported studio operation: {operation}")


def apply_edge_detection(image: np.ndarray, method: str, params: Dict[str, Any]) -> np.ndarray:
    """Apply Canny, Sobel, Laplacian, or Prewitt edge detection."""
    m = method.lower().strip()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    if m == "canny":
        t1 = int(params.get("threshold1", 60))
        t2 = int(params.get("threshold2", 180))
        return cv2.Canny(gray, t1, t2)
    if m == "sobel":
        ksize = int(params.get("ksize", 3))
        if ksize not in (1, 3, 5, 7):
            ksize = 3
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=ksize)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=ksize)
        mag = cv2.magnitude(gx, gy)
        return cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if m == "laplacian":
        ksize = int(params.get("ksize", 3))
        if ksize not in (1, 3, 5, 7):
            ksize = 3
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=ksize))
        return cv2.normalize(lap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if m == "prewitt":
        kx = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=np.float32)
        ky = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], dtype=np.float32)
        gx = cv2.filter2D(gray.astype(np.float32), -1, kx)
        gy = cv2.filter2D(gray.astype(np.float32), -1, ky)
        mag = cv2.magnitude(gx, gy)
        return cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    raise ValueError(f"Unsupported edge detection method: {method}")


def _order_corners(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # top-left
    rect[2] = pts[np.argmax(s)]  # bottom-right
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right
    rect[3] = pts[np.argmax(diff)]  # bottom-left
    return rect


def scan_document(
    image: np.ndarray,
    *,
    manual_corners: Optional[List[List[float]]] = None,
    enhance: bool = True,
    shadow_removal: bool = True,
) -> Tuple[np.ndarray, List[List[float]], bool]:
    """Detect page boundaries, warp perspective, reduce shadows, and enhance document clarity."""
    h, w = image.shape[:2]
    auto_detected = False

    if manual_corners and len(manual_corners) == 4:
        corners = np.array(manual_corners, dtype="float32")
    else:
        ratio = 800.0 / max(h, w)
        small = cv2.resize(image, (max(1, int(w * ratio)), max(1, int(h * ratio))), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edged = cv2.Canny(blurred, 50, 150)
        edged = cv2.dilate(edged, np.ones((3, 3), np.uint8), iterations=1)
        contours, _ = cv2.findContours(edged, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:8]

        found: Optional[np.ndarray] = None
        min_doc_area = (small.shape[0] * small.shape[1]) * 0.15
        for c in contours:
            area = cv2.contourArea(c)
            if area < min_doc_area:
                continue
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            if len(approx) == 4:
                found = (approx.reshape(4, 2).astype("float32")) / ratio
                auto_detected = True
                break

        if found is None:
            # Default to slight inset margins so user sees clear initial handles
            margin_x = w * 0.03
            margin_y = h * 0.03
            corners = np.array(
                [
                    [margin_x, margin_y],
                    [w - margin_x, margin_y],
                    [w - margin_x, h - margin_y],
                    [margin_x, h - margin_y],
                ],
                dtype="float32",
            )
        else:
            corners = found

    ordered = _order_corners(corners)
    (tl, tr, br, bl) = ordered
    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_w = max(10, int(max(width_a, width_b)))
    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_h = max(10, int(max(height_a, height_b)))

    dst = np.array([[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]], dtype="float32")
    matrix = cv2.getPerspectiveTransform(ordered, dst)
    warped = cv2.warpPerspective(image, matrix, (max_w, max_h))

    output = warped
    if shadow_removal:
        planes = cv2.split(output) if output.ndim == 3 else [output]
        norm_planes = []
        for plane in planes:
            dilated = cv2.dilate(plane, np.ones((15, 15), np.uint8))
            bg = cv2.medianBlur(dilated, 31)
            diff = 255 - cv2.absdiff(plane, bg)
            norm = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)
            norm_planes.append(norm)
        output = cv2.merge(norm_planes) if len(norm_planes) == 3 else norm_planes[0]

    if enhance:
        gray_out = cv2.cvtColor(output, cv2.COLOR_BGR2GRAY) if output.ndim == 3 else output
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        output = clahe.apply(gray_out)

    return output, ordered.tolist(), auto_detected
