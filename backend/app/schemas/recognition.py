"""Pydantic schemas for Primary Feature 2: Digit, Character & Text Recognition."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ClassProbability(BaseModel):
    label: str
    probability: float


class DigitSegmentPrediction(BaseModel):
    index: int
    bbox: List[int]
    predicted_digit: str
    confidence: float
    top_predictions: List[ClassProbability]
    preprocessed_base64: str


class DigitRecognitionResponse(BaseModel):
    predicted_text: str
    is_multi_digit: bool
    confidence: float
    top_predictions: List[ClassProbability]
    all_probabilities: List[ClassProbability]
    segments: List[DigitSegmentPrediction]
    preprocessed_preview_base64: str
    latency_ms: float
    model_name: str
    execution_device: str


class CharacterRecognitionResponse(BaseModel):
    predicted_character: str
    case_type: str  # uppercase | lowercase
    confidence: float
    top_predictions: List[ClassProbability]
    ambiguity_note: Optional[str] = None
    preprocessed_preview_base64: str
    latency_ms: float
    model_name: str
    execution_device: str


class TextLineResult(BaseModel):
    line_index: int
    bbox: List[int]
    text: str
    token_confidence: Optional[float] = None
    preview_base64: str


class TextRecognitionResponse(BaseModel):
    recognized_text: str
    line_count: int
    lines: List[TextLineResult]
    score_note: str
    preprocessed_preview_base64: str
    latency_ms: float
    model_name: str
    execution_device: str


class TextExportRequest(BaseModel):
    text: str = Field(min_length=1, max_length=100_000)
    format: str = Field(pattern="^(txt|docx|pdf)$")
    title: str = Field(default="Decode Vision Recognized Text", max_length=120)
