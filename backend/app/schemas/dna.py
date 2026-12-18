"""Pydantic schemas for Handwriting DNA identification and open-set rejection."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class WriterCandidate(BaseModel):
    writer_id: int
    writer_code: str
    full_name: str
    photo_url: Optional[str] = None
    cosine_similarity: float
    relative_score_percent: float
    score_type: str = "cosine_similarity_and_calibrated_score"


class DNAIdentifyResponse(BaseModel):
    outcome: str  # Likely Registered Writer | Low Confidence Match | Unknown / Unregistered Writer | Insufficient Handwriting | Invalid Input | Model Not Trained
    is_known_writer: bool
    most_likely_writer: Optional[WriterCandidate] = None
    top_candidates: List[WriterCandidate]
    open_set_threshold: float
    best_similarity: float
    score_label: str
    model_version: str
    execution_device: str
    processing_time_ms: float
    input_quality: Dict[str, Any]
    handwriting_characteristics: Dict[str, Any]
    original_preview_base64: str
    processed_preview_base64: str
    disclaimer: str
