"""Offline printed document OCR service backed by RapidOCR (ONNX Runtime)."""

from __future__ import annotations

import time
from threading import Lock
from typing import Any, List, Optional

import cv2
import numpy as np

from app.computer_vision.io_utils import encode_png_base64
from app.core.exceptions import DecodeVisionError
from app.schemas.toolkit import OCRRegion, OCRResponse


class OfflineOCRService:
    """Self-contained offline OCR engine using bundled RapidOCR PP-OCR ONNX models."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._engine: Any = None

    def _get_engine(self) -> Any:
        with self._lock:
            if self._engine is None:
                try:
                    from rapidocr_onnxruntime import RapidOCR

                    self._engine = RapidOCR()
                except Exception as exc:
                    raise DecodeVisionError(
                        "OCR_ENGINE_UNAVAILABLE",
                        f"Offline OCR engine failed to initialize: {exc}",
                        status_code=503,
                    ) from exc
            return self._engine

    def extract_text(self, image: np.ndarray) -> OCRResponse:
        start = time.perf_counter()
        engine = self._get_engine()
        result, _ = engine(image)

        annotated = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        regions: List[OCRRegion] = []
        lines: List[str] = []

        if result:
            for item in result:
                box, text, score = item[0], str(item[1]), float(item[2])
                int_pts = [[int(round(pt[0])), int(round(pt[1]))] for pt in box]
                regions.append(OCRRegion(bbox=int_pts, text=text, confidence=round(score, 4)))
                lines.append(text)
                pts_np = np.array(int_pts, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(annotated, [pts_np], isClosed=True, color=(238, 211, 34), thickness=2)

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return OCRResponse(
            extracted_text="\n".join(lines),
            regions=regions,
            annotated_image_base64=encode_png_base64(annotated, max_width=1100),
            engine="RapidOCR (Offline ONNX PP-OCR)",
            latency_ms=round(elapsed_ms, 2),
        )


_ocr_service: Optional[OfflineOCRService] = None


def get_ocr_service() -> OfflineOCRService:
    global _ocr_service
    if _ocr_service is None:
        _ocr_service = OfflineOCRService()
    return _ocr_service
