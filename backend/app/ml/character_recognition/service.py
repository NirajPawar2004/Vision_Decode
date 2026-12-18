"""Inference service for case-sensitive handwritten English letters (A-Z, a-z)."""

from __future__ import annotations

import time
from threading import Lock
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from app.computer_vision.io_utils import encode_png_base64
from app.core.device import get_device_manager
from app.core.exceptions import DecodeVisionError
from app.ml.character_recognition.model import (
    AMBIGUOUS_CHARACTER_NOTES,
    EMNIST52_CLASSES,
    EMNIST52_MEAN,
    EMNIST52_STD,
    CharacterResNetLight,
)
from app.ml.digit_recognition.model import extract_white_on_black_foreground, normalize_crop_to_28x28
from app.ml.model_registry import ModelRegistry, safe_torch_load
from app.schemas.recognition import CharacterRecognitionResponse, ClassProbability


class CharacterRecognitionService:
    """Lazy-loading cached CNN classifier for 52 case-sensitive English letter classes."""

    def __init__(self, registry: Optional[ModelRegistry] = None) -> None:
        self.registry = registry or ModelRegistry()
        self._lock = Lock()
        self._model: Optional[CharacterResNetLight] = None
        self._loaded_device: Optional[str] = None
        self._model_name = "Decode Vision CharacterNet v1.0 (EMNIST ByClass A-Z/a-z)"

    def _ensure_model(self, device: torch.device) -> CharacterResNetLight:
        weights_path = self.registry.get_character_weights_path()
        if not weights_path.exists():
            raise DecodeVisionError(
                "MODEL_MISSING",
                "Character recognition weights (character_cnn_emnist52.pt) were not found.",
                status_code=503,
                hint="Run scripts/train-models.ps1 to train/prepare the EMNIST 52-class model.",
            )
        with self._lock:
            if self._model is None:
                ckpt = safe_torch_load(weights_path, map_location="cpu")
                model = CharacterResNetLight(num_classes=len(EMNIST52_CLASSES))
                model.load_state_dict(ckpt.get("model_state_dict", ckpt))
                model.eval()
                self._model = model
                self._loaded_device = "cpu"
            if self._loaded_device != str(device):
                self._model.to(device)
                self._loaded_device = str(device)
            return self._model

    def predict(self, image: np.ndarray, device_override: Optional[str] = None) -> CharacterRecognitionResponse:
        start = time.perf_counter()
        fg = extract_white_on_black_foreground(image)
        if np.count_nonzero(fg > 25) < 12:
            raise DecodeVisionError(
                "EMPTY_CANVAS",
                "No handwritten character detected on the canvas or image.",
                status_code=400,
                hint="Draw an uppercase (A–Z) or lowercase (a–z) letter clearly first.",
            )

        dev_mgr = get_device_manager()
        device = dev_mgr.get_torch_device(device_override)
        model = self._ensure_model(device)

        _, preview_28 = normalize_crop_to_28x28(fg)
        norm_tensor = ((preview_28.astype(np.float32) / 255.0) - EMNIST52_MEAN) / EMNIST52_STD
        tensor = torch.from_numpy(norm_tensor).unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(tensor)
            probs = F.softmax(logits, dim=1).squeeze(0).detach().cpu().numpy()

        top_indices = np.argsort(probs)[::-1]
        best_idx = int(top_indices[0])
        predicted_char = EMNIST52_CLASSES[best_idx]
        best_conf = float(probs[best_idx])

        top5 = [
            ClassProbability(label=EMNIST52_CLASSES[int(i)], probability=round(float(probs[i]), 4))
            for i in top_indices[:5]
        ]
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return CharacterRecognitionResponse(
            predicted_character=predicted_char,
            case_type="uppercase" if predicted_char.isupper() else "lowercase",
            confidence=round(best_conf, 4),
            top_predictions=top5,
            ambiguity_note=AMBIGUOUS_CHARACTER_NOTES.get(predicted_char),
            preprocessed_preview_base64=encode_png_base64(preview_28, max_width=256),
            latency_ms=round(elapsed_ms, 2),
            model_name=self._model_name,
            execution_device="CUDA" if device.type == "cuda" else "CPU",
        )


_char_service: Optional[CharacterRecognitionService] = None


def get_character_service() -> CharacterRecognitionService:
    global _char_service
    if _char_service is None:
        _char_service = CharacterRecognitionService()
    return _char_service
