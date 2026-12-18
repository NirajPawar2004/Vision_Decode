"""Handwriting DNA model training endpoints with live WebSocket & SSE progress streaming."""

from __future__ import annotations

import asyncio
import json
from typing import Optional

from fastapi import APIRouter, Depends, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse

from app.core.exceptions import DecodeVisionError
from app.ml.writer_identification.trainer import get_training_manager
from app.schemas.training import DatasetSummaryResponse, TrainingJobStatusResponse, TrainingStartRequest
from app.security.auth import SessionRecord, require_session, require_ws_session

router = APIRouter(prefix="/training", tags=["training"])


@router.get("/dataset-summary", response_model=DatasetSummaryResponse)
def get_dataset_summary(
    min_pages: Optional[int] = Query(default=None, ge=3, le=30),
    _session: SessionRecord = Depends(require_session),
) -> DatasetSummaryResponse:
    summary = get_training_manager().get_dataset_summary(min_pages_override=min_pages)
    return DatasetSummaryResponse(**summary)


@router.get("/latest")
def get_latest_training_job(_session: SessionRecord = Depends(require_session)) -> dict:
    mgr = get_training_manager()
    job_id = mgr.get_latest_job_id()
    if not job_id:
        return {"has_job": False, "job": None}
    return {"has_job": True, "job": mgr.get_job(job_id)}


@router.post("/start", response_model=TrainingJobStatusResponse)
def start_training(
    payload: TrainingStartRequest,
    _session: SessionRecord = Depends(require_session),
) -> TrainingJobStatusResponse:
    state = get_training_manager().start_job(payload)
    return TrainingJobStatusResponse(**state.to_dict())


@router.get("/status/{job_id}", response_model=TrainingJobStatusResponse)
def get_training_status(
    job_id: str,
    _session: SessionRecord = Depends(require_session),
) -> TrainingJobStatusResponse:
    data = get_training_manager().get_job(job_id)
    if not data:
        raise DecodeVisionError("JOB_NOT_FOUND", f"Training job {job_id} not found.", status_code=404)
    return TrainingJobStatusResponse(**data)


@router.post("/cancel/{job_id}", response_model=TrainingJobStatusResponse)
def cancel_training(
    job_id: str,
    _session: SessionRecord = Depends(require_session),
) -> TrainingJobStatusResponse:
    data = get_training_manager().cancel_job(job_id)
    return TrainingJobStatusResponse(**data)


@router.websocket("/ws/{job_id}")
async def training_websocket(
    websocket: WebSocket,
    job_id: str,
    _session: SessionRecord = Depends(require_ws_session),
) -> None:
    await websocket.accept()
    mgr = get_training_manager()
    try:
        while True:
            data = mgr.get_job(job_id)
            if not data:
                await websocket.send_json({"error": "JOB_NOT_FOUND"})
                break
            await websocket.send_text(json.dumps(data, default=str))
            if data["status"] in ("completed", "failed", "cancelled"):
                break
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        pass


@router.get("/events/{job_id}")
async def training_sse(
    job_id: str,
    _session: SessionRecord = Depends(require_session),
) -> StreamingResponse:
    mgr = get_training_manager()

    async def event_stream():
        while True:
            data = mgr.get_job(job_id)
            if not data:
                yield f"data: {json.dumps({'error': 'JOB_NOT_FOUND'})}\n\n"
                break
            yield f"data: {json.dumps(data, default=str)}\n\n"
            if data["status"] in ("completed", "failed", "cancelled"):
                break
            await asyncio.sleep(0.6)

    return StreamingResponse(event_stream(), media_type="text/event-stream")
