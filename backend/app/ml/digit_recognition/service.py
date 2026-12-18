"""Digit classification inference service supporting single and multi-digit canvas/image input."""

from __future__ import annotations

import time
from threading import Lock
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from app.computer_vision.io_utils import encode_png_base64
from app.computer_vision.segmentation import segment_digits_for_recognition
from app.core.device import get_device_manager
from app.core.exceptions import DecodeVisionError
from app.ml.digit_recognition.model import (
    DigitConvNet,
    extract_white_on_black_foreground,
    normalize_crop_to_28x28,
)
from app.ml.model_registry import ModelRegistry, safe_torch_load
from app.schemas.recognition import ClassProbability, DigitRecognitionResponse, DigitSegmentPrediction


class DigitRecognitionService:
    """Lazy-loading cached digit CNN inference service."""

    def __init__(self, registry: Optional[ModelRegistry] = None) -> None:
        self.registry = registry or ModelRegistry()
        self._lock = Lock()
        self._model: Optional[DigitConvNet] = None
        self._loaded_device: Optional[str] = None
        self._model_name = "Decode Vision DigitNet v1.0 (MNIST)"

    def _ensure_model(self, device: torch.device) -> DigitConvNet:
        weights_path = self.registry.get_digit_weights_path()
        if not weights_path.exists():
            raise DecodeVisionError(
                "MODEL_MISSING",
                "Digit recognition weights (digit_cnn_mnist.pt) were not found.",
                status_code=503,
                hint="Run scripts/train-models.ps1 or scripts/download-models.ps1 to prepare digit weights.",
            )
        with self._lock:
            if self._model is None:
                ckpt = safe_torch_load(weights_path, map_location="cpu")
                model = DigitConvNet(num_classes=10)
                state = ckpt.get("model_state_dict", ckpt)
                model.load_state_dict(state)
                model.eval()
                self._model = model
                self._loaded_device = "cpu"
            if self._loaded_device != str(device):
                self._model.to(device)
                self._loaded_device = str(device)
            return self._model

    def predict(self, image: np.ndarray, device_override: Optional[str] = None) -> DigitRecognitionResponse:
        start = time.perf_counter()
        fg = extract_white_on_black_foreground(image)
        if np.count_nonzero(fg > 25) < 12:
            raise DecodeVisionError(
                "EMPTY_CANVAS",
                "No handwritten digit detected on the canvas or image.",
                status_code=400,
                hint="Draw a digit clearly before running recognition.",
            )

        dev_mgr = get_device_manager()
        device = dev_mgr.get_torch_device(device_override)
        model = self._ensure_model(device)

        boxes_and_crops = segment_digits_for_recognition(fg)
        if not boxes_and_crops:
            raise DecodeVisionError(
                "EMPTY_CANVAS",
                "Could not isolate any valid digit strokes.",
                status_code=400,
            )

        segments: List[DigitSegmentPrediction] = []
        predicted_chars: List[str] = []
        confidences: List[float] = []
        first_all_probs: List[ClassProbability] = []
        first_preview = ""

        with torch.no_grad():
            for idx, (bbox, crop) in enumerate(boxes_and_crops):
                tensor, preview_28 = normalize_crop_to_28x28(crop)
                logits = model(tensor.to(device))
                probs = F.softmax(logits, dim=1).squeeze(0).detach().cpu().numpy()

                top_indices = np.argsort(probs)[::-1]
                best_idx = int(top_indices[0])
                best_conf = float(probs[best_idx])
                predicted_chars.append(str(best_idx))
                confidences.append(best_conf)

                all_probs = [ClassProbability(label=str(c), probability=round(float(probs[c]), 4)) for c in range(10)]
                top5 = [
                    ClassProbability(label=str(int(c)), probability=round(float(probs[c]), 4))
                    for c in top_indices[:5]
                ]
                preview_b64 = encode_png_base64(preview_28, max_width=256)
                if idx == 0:
                    first_all_probs = all_probs
                    first_preview = preview_b64

                segments.append(
                    DigitSegmentPrediction(
                        index=idx,
                        bbox=[int(v) for v in bbox],
                        predicted_digit=str(best_idx),
                        confidence=round(best_conf, 4),
                        top_predictions=top5,
                        preprocessed_base64=preview_b64,
                    )
                )

        # Geometric mean confidence for multi-digit sequences
        overall_conf = float(np.prod(confidences) ** (1.0 / len(confidences)))
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        is_multi = len(segments) > 1
        top_summary = (
            segments[0].top_predictions
            if not is_multi
            else [ClassProbability(label="".join(predicted_chars), probability=round(overall_conf, 4))]
        )

        return DigitRecognitionResponse(
            predicted_text="".join(predicted_chars),
            is_multi_digit=is_multi,
            confidence=round(overall_conf, 4),
            top_predictions=top_summary,
            all_probabilities=first_all_probs,
            segments=segments,
            preprocessed_preview_base64=first_preview,
            latency_ms=round(elapsed_ms, 2),
            model_name=self._model_name,
            execution_device="CUDA" if device.type == "cuda" else "CPU",
        )


_digit_service: Optional[DigitRecognitionService] = None


def get_digit_service() -> DigitRecognitionService:
    global _digit_service
    if _digit_service is None:
        _digit_service = DigitRecognitionService()
    return _digit_service
