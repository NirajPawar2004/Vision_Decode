"""Pydantic schemas for Handwriting DNA model training and live updates."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class TrainingStartRequest(BaseModel):
    model_type: str = Field(default="both", pattern="^(resnet18_metric|svm_hog_lbp|both)$")
    epochs: int = Field(default=25, ge=3, le=100)
    batch_size: int = Field(default=16, ge=2, le=64)
    learning_rate: float = Field(default=0.001, gt=1e-6, le=0.1)
    device: str = Field(default="auto", pattern="^(auto|cuda|cpu)$")
    use_mixed_precision: bool = True
    early_stopping_patience: int = Field(default=6, ge=2, le=20)
    min_pages_override: Optional[int] = Field(default=None, ge=3, le=30)


class TrainingJobStatusResponse(BaseModel):
    job_id: str
    model_type: str
    status: str  # queued | preparing | running | completed | failed | cancelled
    device_requested: str
    device_used: str
    epochs: int
    current_epoch: int
    progress_percent: float
    batch_size: int
    learning_rate: float
    train_loss: Optional[float] = None
    val_loss: Optional[float] = None
    train_accuracy: Optional[float] = None
    val_accuracy: Optional[float] = None
    test_accuracy: Optional[float] = None
    macro_precision: Optional[float] = None
    macro_recall: Optional[float] = None
    macro_f1: Optional[float] = None
    open_set_threshold: Optional[float] = None
    far_unknown: Optional[float] = None
    frr_known: Optional[float] = None
    elapsed_seconds: float = 0.0
    eta_seconds: Optional[float] = None
    gpu_memory_used_mb: Optional[float] = None
    dataset_summary: Dict[str, Any] = Field(default_factory=dict)
    metrics_history: List[Dict[str, Any]] = Field(default_factory=list)
    confusion_matrix: Dict[str, Any] = Field(default_factory=dict)
    per_writer_metrics: List[Dict[str, Any]] = Field(default_factory=list)
    baseline_comparison: Optional[Dict[str, Any]] = None
    logs: List[str] = Field(default_factory=list)
    error_message: Optional[str] = None
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None


class DatasetSummaryResponse(BaseModel):
    eligible_writers: int
    total_writers: int
    total_accepted_pages: int
    total_segments: int
    min_pages_required: int
    can_train: bool
    reason: Optional[str] = None
    writers: List[Dict[str, Any]]
