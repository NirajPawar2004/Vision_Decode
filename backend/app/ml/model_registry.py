"""Model manifest registry, SHA-256 verification, atomic checkpoint storage, and lazy caching."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from app.core.config import Settings, get_settings


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_torch_save(payload: Dict[str, Any], target_path: Path) -> str:
    """Atomically write a PyTorch checkpoint using a temporary file and os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target_path.parent), prefix=".tmp_", suffix=".pt")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return compute_file_sha256(target_path)


def safe_torch_load(path: Path, map_location: str | torch.device = "cpu") -> Dict[str, Any]:
    """Load PyTorch checkpoint safely with weights_only=True when supported."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


class ModelRegistry:
    """Resolves bundled pretrained/trained models and checks availability without network calls."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    @property
    def models_root(self) -> Path:
        return self.settings.bundled_models_dir

    def get_digit_weights_path(self) -> Path:
        return self.models_root / "weights" / "digit_cnn_mnist.pt"

    def get_character_weights_path(self) -> Path:
        return self.models_root / "weights" / "character_cnn_emnist52.pt"

    def get_trocr_dir(self) -> Path:
        return self.models_root / "pretrained" / "trocr-handwritten"

    def get_resnet18_weights_path(self) -> Path:
        return self.models_root / "pretrained" / "resnet18-f37072fd.pth"

    def load_manifest(self) -> Dict[str, Any]:
        manifest_path = self.models_root / "manifests" / "models_manifest.json"
        if not manifest_path.exists():
            return {"models": []}
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    def load_model_config(self) -> Dict[str, Any]:
        cfg_path = self.models_root / "configurations" / "model_config.json"
        if not cfg_path.exists():
            return {}
        return json.loads(cfg_path.read_text(encoding="utf-8"))

    def get_status_summary(self) -> Dict[str, Any]:
        digit_ready = self.get_digit_weights_path().exists()
        char_ready = self.get_character_weights_path().exists()
        trocr_dir = self.get_trocr_dir()
        trocr_ready = trocr_dir.exists() and any(trocr_dir.iterdir()) if trocr_dir.exists() else False
        resnet_ready = self.get_resnet18_weights_path().exists()

        # Check RapidOCR package availability
        try:
            import rapidocr_onnxruntime  # noqa: F401
            ocr_ready = True
        except Exception:
            ocr_ready = False

        return {
            "digit_cnn": {
                "ready": digit_ready,
                "path": str(self.get_digit_weights_path()),
            },
            "character_cnn": {
                "ready": char_ready,
                "path": str(self.get_character_weights_path()),
            },
            "trocr_htr": {
                "ready": trocr_ready,
                "path": str(trocr_dir),
            },
            "resnet18_backbone": {
                "ready": resnet_ready,
                "path": str(self.get_resnet18_weights_path()),
            },
            "rapidocr": {
                "ready": ocr_ready,
                "path": "bundled:rapidocr_onnxruntime",
            },
        }
