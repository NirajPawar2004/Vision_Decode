"""Primary Feature 2: Digit, Character, and Word/Text Recognition endpoints."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.computer_vision.io_utils import decode_image_bytes, render_pdf_pages
from app.core.config import get_settings
from app.core.exceptions import DecodeVisionError
from app.database.engine import get_db
from app.ml.character_recognition.service import get_character_service
from app.ml.digit_recognition.service import get_digit_service
from app.ml.text_recognition.service import get_text_service
from app.schemas.recognition import (
    CharacterRecognitionResponse,
    DigitRecognitionResponse,
    TextExportRequest,
    TextRecognitionResponse,
)
from app.security.auth import SessionRecord, require_session
from app.security.validation import validate_uploaded_bytes
from app.services.export_service import export_text_bytes
from app.services.history_service import log_prediction

router = APIRouter(prefix="/recognition", tags=["recognition"])


async def _load_uploaded_image(file: UploadFile) -> tuple[object, str]:
    settings = get_settings()
    content = await file.read()
    validated = validate_uploaded_bytes(
        file.filename or "canvas.png",
        content,
        allow_pdf=True,
        max_upload_mb=settings.max_upload_mb,
        max_pdf_pages=1,
        max_image_pixels=settings.max_image_pixels,
    )
    if validated.detected_kind == "PDF":
        pages = render_pdf_pages(content, dpi=200, max_pages=1)
        if not pages:
            raise DecodeVisionError("EMPTY_PDF", "PDF page could not be rendered.", status_code=400)
        return pages[0], validated.sanitized_name
    return decode_image_bytes(content), validated.sanitized_name


@router.post("/digit", response_model=DigitRecognitionResponse)
async def recognize_digit(
    file: UploadFile = File(...),
    device: Optional[str] = Form(default=None),
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> DigitRecognitionResponse:
    image, _ = await _load_uploaded_image(file)
    result = get_digit_service().predict(image, device_override=device)
    log_prediction(
        db,
        feature_type="text_character_recognition",
        mode="digit",
        predicted_label=result.predicted_text,
        confidence=result.confidence,
        decision_status="recognized",
        top_candidates=[p.model_dump() for p in result.top_predictions],
        model_version=result.model_name,
        execution_device=result.execution_device,
        latency_ms=result.latency_ms,
    )
    return result


@router.post("/character", response_model=CharacterRecognitionResponse)
async def recognize_character(
    file: UploadFile = File(...),
    device: Optional[str] = Form(default=None),
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> CharacterRecognitionResponse:
    image, _ = await _load_uploaded_image(file)
    result = get_character_service().predict(image, device_override=device)
    log_prediction(
        db,
        feature_type="text_character_recognition",
        mode="character",
        predicted_label=result.predicted_character,
        confidence=result.confidence,
        decision_status="recognized",
        top_candidates=[p.model_dump() for p in result.top_predictions],
        model_version=result.model_name,
        execution_device=result.execution_device,
        latency_ms=result.latency_ms,
    )
    return result


@router.post("/text", response_model=TextRecognitionResponse)
async def recognize_text(
    file: UploadFile = File(...),
    device: Optional[str] = Form(default=None),
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> TextRecognitionResponse:
    image, _ = await _load_uploaded_image(file)
    result = get_text_service().recognize(image, device_override=device)
    log_prediction(
        db,
        feature_type="text_character_recognition",
        mode="text",
        predicted_label=result.recognized_text or "(no text)",
        confidence=result.lines[0].token_confidence if result.lines else None,
        decision_status="recognized",
        top_candidates=[],
        model_version=result.model_name,
        execution_device=result.execution_device,
        latency_ms=result.latency_ms,
    )
    return result


@router.post("/text/export")
def export_recognized_text(
    payload: TextExportRequest,
    _session: SessionRecord = Depends(require_session),
) -> Response:
    raw, media_type, filename = export_text_bytes(payload.text, payload.format, title=payload.title)
    return Response(
        content=raw,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
