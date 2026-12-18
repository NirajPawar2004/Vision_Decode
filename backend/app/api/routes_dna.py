"""Primary Feature 1: Handwriting DNA writer identification endpoint."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, File, Form, UploadFile
from sqlalchemy.orm import Session

from app.computer_vision.io_utils import decode_image_bytes, render_pdf_pages
from app.core.config import get_settings
from app.core.exceptions import DecodeVisionError
from app.database.engine import get_db
from app.ml.writer_identification.inference import get_dna_service
from app.schemas.dna import DNAIdentifyResponse
from app.security.auth import SessionRecord, require_session
from app.security.validation import validate_uploaded_bytes
from app.services.history_service import log_prediction

router = APIRouter(prefix="/dna", tags=["handwriting-dna"])


@router.post("/identify", response_model=DNAIdentifyResponse)
async def identify_handwriting_dna(
    file: UploadFile = File(...),
    device: Optional[str] = Form(default=None),
    threshold: Optional[float] = Form(default=None),
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> DNAIdentifyResponse:
    settings = get_settings()
    content = await file.read()
    validated = validate_uploaded_bytes(
        file.filename or "unknown_page.png",
        content,
        allow_pdf=True,
        max_upload_mb=settings.max_upload_mb,
        max_pdf_pages=settings.max_pdf_pages,
        max_image_pixels=settings.max_image_pixels,
    )
    if validated.detected_kind == "PDF":
        pages = render_pdf_pages(content, dpi=200, max_pages=1)
        if not pages:
            raise DecodeVisionError("EMPTY_PDF", "PDF page could not be rasterized.", status_code=400)
        image = pages[0]
    else:
        image = decode_image_bytes(content)

    result = get_dna_service().identify(image, device_override=device, threshold_override=threshold)
    log_prediction(
        db,
        feature_type="handwriting_dna",
        mode="identify",
        predicted_label=result.most_likely_writer.full_name if result.most_likely_writer else result.outcome,
        confidence=result.best_similarity,
        decision_status=result.outcome,
        top_candidates=[c.model_dump() for c in result.top_candidates],
        model_version=result.model_version,
        execution_device=result.execution_device,
        latency_ms=result.processing_time_ms,
        details={"threshold": result.open_set_threshold, "is_known_writer": result.is_known_writer},
    )
    return result
