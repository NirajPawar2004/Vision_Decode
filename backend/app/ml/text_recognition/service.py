"""Offline TrOCR handwritten word & multi-line text recognition service."""

from __future__ import annotations

import time
from threading import Lock
from typing import Any, List, Optional

import cv2
import numpy as np
import torch
from PIL import Image

from app.computer_vision.io_utils import encode_png_base64
from app.computer_vision.segmentation import segment_document
from app.core.device import get_device_manager
from app.core.exceptions import DecodeVisionError
from app.ml.model_registry import ModelRegistry
from app.schemas.recognition import TextLineResult, TextRecognitionResponse


class TextRecognitionService:
    """Offline handwritten word/sentence recognition backed by bundled local TrOCR weights."""

    def __init__(self, registry: Optional[ModelRegistry] = None) -> None:
        self.registry = registry or ModelRegistry()
        self._lock = Lock()
        self._processor: Any = None
        self._model: Any = None
        self._loaded_device: Optional[str] = None
        self._model_name = "TrOCR Handwritten (Offline Local)"

    def _ensure_model(self, device: torch.device) -> tuple[Any, Any]:
        model_dir = self.registry.get_trocr_dir()
        if not model_dir.exists() or not any(model_dir.iterdir()):
            raise DecodeVisionError(
                "MODEL_MISSING",
                "Offline TrOCR handwriting model directory was not found.",
                status_code=503,
                hint="Run scripts/download-models.ps1 to download licensed TrOCR weights for offline use.",
            )
        with self._lock:
            if self._model is None or self._processor is None:
                from transformers import TrOCRProcessor, VisionEncoderDecoderModel

                self._processor = TrOCRProcessor.from_pretrained(str(model_dir), local_files_only=True)
                self._model = VisionEncoderDecoderModel.from_pretrained(str(model_dir), local_files_only=True)
                self._model.eval()
                self._loaded_device = "cpu"
            if self._loaded_device != str(device):
                self._model.to(device)
                self._loaded_device = str(device)
            return self._processor, self._model

    @staticmethod
    def _prepare_rgb_for_trocr(image: np.ndarray) -> np.ndarray:
        """Convert canvas or scan to dark-ink-on-light-paper RGB image for TrOCR."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
        border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
        if float(np.median(border)) < 110.0:
            # Invert dark drawing canvas to white paper with dark ink
            gray = 255 - gray
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    def recognize(self, image: np.ndarray, device_override: Optional[str] = None) -> TextRecognitionResponse:
        start = time.perf_counter()
        rgb_full = self._prepare_rgb_for_trocr(image)
        gray_full = cv2.cvtColor(rgb_full, cv2.COLOR_RGB2GRAY)

        # Ensure input contains visible ink
        _, fg = cv2.threshold(gray_full, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        if np.count_nonzero(fg) < 20:
            raise DecodeVisionError(
                "EMPTY_CANVAS",
                "No handwritten words or strokes detected.",
                status_code=400,
                hint="Write a word or upload a handwritten line image before recognizing.",
            )

        dev_mgr = get_device_manager()
        device = dev_mgr.get_torch_device(device_override)
        processor, model = self._ensure_model(device)

        # Segment into lines if tall multi-line image; otherwise process cropped active region
        seg = segment_document(cv2.cvtColor(rgb_full, cv2.COLOR_RGB2BGR), mode="line")
        line_boxes = seg.boxes
        if not line_boxes or len(line_boxes) == 1:
            ys, xs = np.where(fg > 0)
            pad = 12
            x0 = max(0, int(xs.min()) - pad)
            y0 = max(0, int(ys.min()) - pad)
            x1 = min(rgb_full.shape[1], int(xs.max()) + pad + 1)
            y1 = min(rgb_full.shape[0], int(ys.max()) + pad + 1)
            line_boxes = [(x0, y0, x1 - x0, y1 - y0)]

        line_results: List[TextLineResult] = []
        texts: List[str] = []

        for idx, (x, y, bw, bh) in enumerate(line_boxes[:25]):
            pad_x = min(8, x)
            pad_y = min(6, y)
            x0 = max(0, x - pad_x)
            y0 = max(0, y - pad_y)
            x1 = min(rgb_full.shape[1], x + bw + 8)
            y1 = min(rgb_full.shape[0], y + bh + 6)
            crop_rgb = rgb_full[y0:y1, x0:x1]
            pil_crop = Image.fromarray(crop_rgb)

            pixel_values = processor(images=pil_crop, return_tensors="pt").pixel_values.to(device)
            with torch.no_grad():
                outputs = model.generate(
                    pixel_values,
                    max_new_tokens=64,
                    num_beams=3,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
            decoded = processor.batch_decode(outputs.sequences, skip_special_tokens=True)[0].strip()

            token_score: Optional[float] = None
            if hasattr(outputs, "sequences_scores") and outputs.sequences_scores is not None:
                # sequences_scores is length-normalized log-prob; exponentiate to [0, 1] token-level proxy
                raw_score = float(outputs.sequences_scores[0].item())
                token_score = round(float(np.exp(np.clip(raw_score, -10.0, 0.0))), 4)

            if decoded:
                texts.append(decoded)
            line_results.append(
                TextLineResult(
                    line_index=idx,
                    bbox=[int(x0), int(y0), int(x1 - x0), int(y1 - y0)],
                    text=decoded,
                    token_confidence=token_score,
                    preview_base64=encode_png_base64(cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR), max_width=640),
                )
            )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return TextRecognitionResponse(
            recognized_text="\n".join(texts),
            line_count=len(line_results),
            lines=line_results,
            score_note=(
                "Per-line scores represent beam-search length-normalized token log-probability proxies, "
                "not calibrated word-level posterior probabilities."
            ),
            preprocessed_preview_base64=encode_png_base64(seg.annotated, max_width=900),
            latency_ms=round(elapsed_ms, 2),
            model_name=self._model_name,
            execution_device="CUDA" if device.type == "cuda" else "CPU",
        )


_text_service: Optional[TextRecognitionService] = None


def get_text_service() -> TextRecognitionService:
    global _text_service
    if _text_service is None:
        _text_service = TextRecognitionService()
    return _text_service
