"""Pydantic schemas for Decode Vision Toolkit Labs."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class OCRRegion(BaseModel):
    bbox: List[List[int]]
    text: str
    confidence: float


class OCRResponse(BaseModel):
    extracted_text: str
    regions: List[OCRRegion]
    annotated_image_base64: str
    engine: str
    latency_ms: float


class PreprocessStudioResponse(BaseModel):
    operation: str
    original_base64: str
    processed_base64: str
    params: Dict[str, Any]
    latency_ms: float


class SegmentBox(BaseModel):
    index: int
    bbox: List[int]
    area: int
    crop_base64: Optional[str] = None


class SegmentationResponse(BaseModel):
    mode: str  # paragraph | line | word | character | components
    count: int
    boxes: List[SegmentBox]
    annotated_base64: str
    note: Optional[str] = None
    latency_ms: float


class FeatureExtractionResponse(BaseModel):
    hog_preview_base64: str
    lbp_preview_base64: str
    contours_preview_base64: str
    edges_preview_base64: str
    cnn_feature_map_base64: Optional[str] = None
    pixel_histogram: List[int]
    metrics: Dict[str, Any]
    feature_vector_preview: List[float]
    full_feature_vector: List[float]
    latency_ms: float


class EdgeDetectionResponse(BaseModel):
    method: str
    original_base64: str
    edges_base64: str
    params: Dict[str, Any]
    latency_ms: float


class DocumentScanResponse(BaseModel):
    original_base64: str
    scanned_base64: str
    detected_corners: List[List[float]]
    auto_detected: bool
    latency_ms: float


class ImageQualityResponse(BaseModel):
    width: int
    height: int
    resolution_mp: float
    blur_laplacian_var: float
    brightness_mean: float
    contrast_std: float
    noise_estimate: float
    foreground_coverage: float
    quality_score: float
    suitability: str
    issues: List[str]
    suggestions: List[str]
    latency_ms: float


class DatasetExplorerResponse(BaseModel):
    total_writers: int
    total_samples: int
    accepted_samples: int
    duplicate_samples: int
    invalid_samples: int
    total_segments: int
    writer_distribution: List[Dict[str, Any]]
    quality_distribution: Dict[str, int]
    sample_previews: List[Dict[str, Any]]
