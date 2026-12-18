"""Pydantic schemas for Handwriting DNA writer profiles and samples."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class WriterCreate(BaseModel):
    full_name: str = Field(min_length=2, max_length=120)
    age: Optional[int] = Field(default=None, ge=5, le=120)
    notes: Optional[str] = Field(default=None, max_length=2000)
    consent_confirmed: bool = False
    is_draft: bool = True


class WriterUpdate(BaseModel):
    full_name: Optional[str] = Field(default=None, min_length=2, max_length=120)
    age: Optional[int] = Field(default=None, ge=5, le=120)
    notes: Optional[str] = Field(default=None, max_length=2000)
    consent_confirmed: Optional[bool] = None
    is_draft: Optional[bool] = None


class SampleOut(BaseModel):
    id: int
    writer_id: int
    original_filename: str
    file_format: str
    page_number: int
    sha256_hash: str
    perceptual_hash: str
    width: int
    height: int
    quality_score: float
    quality_status: str
    quality_issues: List[str]
    is_accepted: bool
    is_duplicate: bool
    line_count: int = 0
    patch_count: int = 0
    slant_angle: float = 0.0
    stroke_width_px: float = 0.0
    baseline_score: float = 0.0
    original_url: str
    processed_url: Optional[str] = None
    created_at: datetime


class WriterOut(BaseModel):
    id: int
    writer_code: str
    full_name: str
    age: Optional[int]
    notes: Optional[str]
    consent_confirmed: bool
    consent_timestamp: Optional[datetime]
    photo_url: Optional[str]
    status: str
    is_draft: bool
    sample_count: int
    accepted_sample_count: int
    segment_count: int
    quality_score: float
    min_required_samples: int
    ready_for_training: bool
    created_at: datetime
    updated_at: datetime
    samples: List[SampleOut] = Field(default_factory=list)


class SampleUploadResult(BaseModel):
    uploaded_count: int
    accepted_count: int
    rejected_count: int
    samples: List[SampleOut]
    warnings: List[str] = Field(default_factory=list)


class PreprocessingPreviewOut(BaseModel):
    sample_id: int
    original_base64: str
    processed_base64: str
    lines_preview_base64: str
    patch_previews_base64: List[str]
    metrics: Dict[str, Any]
