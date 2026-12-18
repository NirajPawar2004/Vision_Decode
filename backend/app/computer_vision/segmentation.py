"""Text segmentation (paragraph, line, word, character, connected components) and multi-digit splitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class SegmentationResult:
    mode: str
    boxes: List[Tuple[int, int, int, int]]
    annotated: np.ndarray
    crops: List[np.ndarray]
    note: Optional[str] = None


def _binarize_foreground(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Handle white-ink-on-black canvas (e.g. HTML5 drawing canvas)
    if np.mean(gray) < 80.0:
        _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.morphologyEx(otsu, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def _sort_reading_order(boxes: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
    if not boxes:
        return []
    avg_h = max(10.0, float(np.median([b[3] for b in boxes])))
    return sorted(boxes, key=lambda b: (int(b[1] // (avg_h * 0.65)), b[0]))


def segment_document(image: np.ndarray, mode: str = "line") -> SegmentationResult:
    """Segment an image into paragraphs, lines, words, characters, or connected components."""
    mode = mode.lower().strip()
    fg = _binarize_foreground(image)
    h, w = fg.shape[:2]
    note: Optional[str] = None

    if mode == "paragraph":
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 25), max(12, h // 30)))
        dilated = cv2.dilate(fg, kernel, iterations=2)
        min_area = 400
    elif mode == "line":
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, w // 20), 3))
        dilated = cv2.dilate(fg, kernel, iterations=1)
        min_area = 120
    elif mode == "word":
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(8, w // 80), 4))
        dilated = cv2.dilate(fg, kernel, iterations=1)
        min_area = 60
    elif mode == "character":
        dilated = fg
        min_area = 24
        note = (
            "Character segmentation relies on connected-component isolation; connected cursive strokes "
            "or overlapping ligatures may group multiple characters into one region."
        )
    else:  # components
        dilated = fg
        min_area = 12

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(dilated, connectivity=8)
    boxes: List[Tuple[int, int, int, int]] = []
    for label in range(1, num_labels):
        x, y, bw, bh, area = stats[label]
        if area >= min_area and bw >= 4 and bh >= 5:
            boxes.append((int(x), int(y), int(bw), int(bh)))

    if mode in ("line", "paragraph"):
        boxes = sorted(boxes, key=lambda b: b[1])
    else:
        boxes = _sort_reading_order(boxes)

    annotated = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    crops: List[np.ndarray] = []
    palette = [(238, 211, 34), (246, 92, 139), (129, 185, 16), (246, 130, 59)]
    for idx, (x, y, bw, bh) in enumerate(boxes):
        color = palette[idx % len(palette)]
        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), color, 2)
        cv2.putText(
            annotated,
            str(idx + 1),
            (x, max(12, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )
        crops.append(image[y : y + bh, x : x + bw])

    return SegmentationResult(mode=mode, boxes=boxes, annotated=annotated, crops=crops, note=note)


def segment_digits_for_recognition(gray_fg_white_on_black: np.ndarray) -> List[Tuple[Tuple[int, int, int, int], np.ndarray]]:
    """Extract left-to-right digit bounding boxes from a white-on-black foreground mask."""
    _, mask = cv2.threshold(gray_fg_white_on_black, 30, 255, cv2.THRESH_BINARY)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    raw_boxes: List[Tuple[int, int, int, int]] = []
    for label in range(1, num_labels):
        x, y, bw, bh, area = stats[label]
        if area >= 16 and bw >= 2 and bh >= 6:
            raw_boxes.append((int(x), int(y), int(bw), int(bh)))

    if not raw_boxes:
        return []

    # Merge vertically aligned disjoint strokes (e.g. broken '5' top bar or '4')
    raw_boxes.sort(key=lambda b: b[0])
    merged: List[Tuple[int, int, int, int]] = []
    for box in raw_boxes:
        x, y, bw, bh = box
        if merged:
            px, py, pbw, pbh = merged[-1]
            # Overlap in X > 50% of smaller width indicates stacked strokes of same digit
            overlap_x = max(0, min(x + bw, px + pbw) - max(x, px))
            if overlap_x > 0.45 * min(bw, pbw):
                nx = min(x, px)
                ny = min(y, py)
                nx2 = max(x + bw, px + pbw)
                ny2 = max(y + bh, py + pbh)
                merged[-1] = (nx, ny, nx2 - nx, ny2 - ny)
                continue
        merged.append(box)

    # Split abnormally wide components (touching digits) at vertical projection minima
    final_boxes: List[Tuple[int, int, int, int]] = []
    for (x, y, bw, bh) in merged:
        if bw > bh * 1.45 and bw >= 24:
            sub = mask[y : y + bh, x : x + bw]
            col_proj = np.sum(sub > 0, axis=0)
            mid_start = max(4, bw // 4)
            mid_end = min(bw - 4, (3 * bw) // 4)
            if mid_end > mid_start:
                split_rel = mid_start + int(np.argmin(col_proj[mid_start:mid_end]))
                if col_proj[split_rel] <= max(2, int(0.15 * bh)):
                    final_boxes.append((x, y, split_rel, bh))
                    final_boxes.append((x + split_rel, y, bw - split_rel, bh))
                    continue
        final_boxes.append((x, y, bw, bh))

    results: List[Tuple[Tuple[int, int, int, int], np.ndarray]] = []
    for (x, y, bw, bh) in final_boxes:
        crop = gray_fg_white_on_black[y : y + bh, x : x + bw]
        results.append(((x, y, bw, bh), crop))
    return results
