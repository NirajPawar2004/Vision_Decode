"""System health, pairing authorization, GPU telemetry, and benchmark routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.device import get_device_manager
from app.database.engine import get_db, get_db_manager
from app.ml.model_registry import ModelRegistry
from app.schemas.system import (
    BenchmarkRequest,
    GPUInfoResponse,
    HealthResponse,
    PairingConfirmPayload,
    PairingConfirmResponse,
    PairingRequestPayload,
    PairingRequestResponse,
    SystemInfoResponse,
)
from app.security.auth import SessionRecord, get_auth_manager, require_session
from app.services.history_service import get_overview_stats

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    settings = get_settings()
    diag = get_device_manager(settings.device).diagnostics
    db_ok = True
    try:
        integrity = get_db_manager().check_integrity()
        db_ok = bool(integrity.get("ok"))
    except Exception:
        db_ok = False

    return HealthResponse(
        status="ok",
        engine=settings.app_name,
        brand=settings.brand_name,
        version=settings.version,
        pairing_required=not bool(settings.desktop_token),
        cuda_available=diag.cuda_tensor_verified,
        execution_mode=diag.execution_mode,
        gpu_name=diag.gpu_name,
        database_ok=db_ok,
    )


@router.post("/auth/pair/request", response_model=PairingRequestResponse)
def request_pairing(payload: PairingRequestPayload, request: Request) -> PairingRequestResponse:
    settings = get_settings()
    origin = request.headers.get("origin") or str(request.base_url).rstrip("/")
    pending = get_auth_manager().create_pairing_request(origin=origin, client_name=payload.client_name)
    return PairingRequestResponse(
        pairing_id=pending.pairing_id,
        expires_in_seconds=get_auth_manager().PAIRING_TTL_SECONDS,
        approval_url=f"http://{settings.host}:{settings.port}/pair?id={pending.pairing_id}",
        instructions=(
            "Open the local approval window on this machine (or check the running Decode Vision desktop/console) "
            "to view and confirm the 6-digit pairing code."
        ),
    )


@router.post("/auth/pair/confirm", response_model=PairingConfirmResponse)
def confirm_pairing(payload: PairingConfirmPayload) -> PairingConfirmResponse:
    session = get_auth_manager().confirm_pairing(payload.pairing_id, payload.code)
    return PairingConfirmResponse(
        session_token=session.token,
        expires_in_seconds=int(session.expires_at - session.created_at),
        mode=session.mode,
        origin=session.origin,
    )


@router.get("/auth/session")
def check_session(session: SessionRecord = Depends(require_session)) -> dict:
    return {
        "authenticated": True,
        "mode": session.mode,
        "client_name": session.client_name,
        "origin": session.origin,
    }


@router.get("/system/gpu", response_model=GPUInfoResponse)
def get_gpu_info() -> GPUInfoResponse:
    diag = get_device_manager().refresh()
    return GPUInfoResponse(
        pytorch_version=diag.pytorch_version,
        cuda_built_version=diag.cuda_built_version,
        cuda_available=diag.cuda_available,
        cuda_device_count=diag.cuda_device_count,
        gpu_name=diag.gpu_name,
        compute_capability=diag.compute_capability,
        supported_cuda_arches=diag.supported_cuda_arches,
        gpu_total_memory_mb=diag.gpu_total_memory_mb,
        gpu_free_memory_mb=diag.gpu_free_memory_mb,
        gpu_allocated_memory_mb=diag.gpu_allocated_memory_mb,
        cuda_tensor_verified=diag.cuda_tensor_verified,
        requested_mode=diag.requested_mode,
        active_device=diag.active_device,
        execution_mode=diag.execution_mode,
        fallback_reason=diag.fallback_reason,
        amp_supported=diag.amp_supported,
    )


@router.get("/system/info", response_model=SystemInfoResponse)
def get_system_info(
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> SystemInfoResponse:
    settings = get_settings()
    diag = get_device_manager().refresh()
    db_integrity = get_db_manager().check_integrity()
    overview = get_overview_stats(db)
    models_status = ModelRegistry(settings).get_status_summary()

    return SystemInfoResponse(
        app_name=settings.app_name,
        brand_name=settings.brand_name,
        version=settings.version,
        env=settings.env,
        data_dir=str(settings.data_dir),
        hardware=diag.to_dict(),
        database=db_integrity,
        overview_stats=overview,
        models_status=models_status,
    )


@router.post("/system/benchmark")
def run_system_benchmark(
    payload: BenchmarkRequest,
    _session: SessionRecord = Depends(require_session),
) -> dict:
    return get_device_manager().run_benchmark(iterations=payload.iterations)
