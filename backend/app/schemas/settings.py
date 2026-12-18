"""Pydantic schemas for application settings, model registry, history, and storage."""

from __future__ import annotations

from typing import Any, Dict, Optional

from pydantic import BaseModel, Field


class SettingsUpdateRequest(BaseModel):
    execution_device: Optional[str] = Field(default=None, pattern="^(auto|cuda|cpu)$")
    min_pages_per_writer: Optional[int] = Field(default=None, ge=3, le=30)
    recommended_pages_per_writer: Optional[int] = Field(default=None, ge=5, le=40)
    open_set_threshold: Optional[float] = Field(default=None, ge=0.3, le=0.98)
    default_epochs: Optional[int] = Field(default=None, ge=3, le=100)
    default_batch_size: Optional[int] = Field(default=None, ge=2, le=64)
    default_learning_rate: Optional[float] = Field(default=None, gt=1e-6, le=0.1)
    theme: Optional[str] = Field(default=None, pattern="^(dark|light)$")


class SettingsResponse(BaseModel):
    settings: Dict[str, Any]
    data_dir: str
    database_integrity: Dict[str, Any]
