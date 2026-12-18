"""System health, hardware/GPU telemetry, pairing, and benchmark schemas."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    engine: str
    brand: str
    version: str
    pairing_required: bool
    cuda_available: bool
    execution_mode: str
    gpu_name: Optional[str] = None
    database_ok: bool


class GPUInfoResponse(BaseModel):
    pytorch_version: str
    cuda_built_version: Optional[str]
    cuda_available: bool
    cuda_device_count: int
    gpu_name: Optional[str]
    compute_capability: Optional[str]
    supported_cuda_arches: List[str]
    gpu_total_memory_mb: Optional[float]
    gpu_free_memory_mb: Optional[float]
    gpu_allocated_memory_mb: Optional[float]
    cuda_tensor_verified: bool
    requested_mode: str
    active_device: str
    execution_mode: str
    fallback_reason: Optional[str]
    amp_supported: bool


class SystemInfoResponse(BaseModel):
    app_name: str
    brand_name: str
    version: str
    env: str
    data_dir: str
    hardware: Dict[str, Any]
    database: Dict[str, Any]
    overview_stats: Dict[str, Any]
    models_status: Dict[str, Any]


class PairingRequestPayload(BaseModel):
    client_name: str = Field(default="Decode Vision Web", max_length=80)


class PairingRequestResponse(BaseModel):
    pairing_id: str
    expires_in_seconds: int
    approval_url: str
    instructions: str


class PairingConfirmPayload(BaseModel):
    pairing_id: str
    code: str = Field(min_length=6, max_length=6)


class PairingConfirmResponse(BaseModel):
    session_token: str
    expires_in_seconds: int
    mode: str
    origin: str


class BenchmarkRequest(BaseModel):
    iterations: int = Field(default=20, ge=5, le=100)
