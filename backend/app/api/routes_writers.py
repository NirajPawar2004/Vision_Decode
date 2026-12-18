"""Writer profile registration, sample upload/management, preprocessing previews, and exports."""

from __future__ import annotations

from pathlib import Path
from typing import List

from fastapi import APIRouter, Depends, File, Query, UploadFile
from fastapi.responses import FileResponse, Response
from sqlalchemy.orm import Session

from app.core.exceptions import DecodeVisionError
from app.database.engine import get_db
from app.database.models import HandwritingSample, ProcessedSample, Writer
from app.schemas.writers import (
    PreprocessingPreviewOut,
    SampleOut,
    SampleUploadResult,
    WriterCreate,
    WriterOut,
    WriterUpdate,
)
from app.security.auth import SessionRecord, require_session
from app.services.export_service import build_writer_export_zip
from app.services.writer_service import WriterService

router = APIRouter(prefix="/writers", tags=["writers"])


def _service() -> WriterService:
    return WriterService()


@router.get("", response_model=List[WriterOut])
def list_writers(
    include_samples: bool = Query(default=False),
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> List[WriterOut]:
    return _service().list_writers(db, include_samples=include_samples)


@router.post("", response_model=WriterOut)
def create_writer(
    payload: WriterCreate,
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> WriterOut:
    return _service().create_writer(db, payload)


@router.get("/{writer_id}", response_model=WriterOut)
def get_writer(
    writer_id: int,
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> WriterOut:
    return _service().get_writer(db, writer_id)


@router.patch("/{writer_id}", response_model=WriterOut)
def update_writer(
    writer_id: int,
    payload: WriterUpdate,
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> WriterOut:
    return _service().update_writer(db, writer_id, payload)


@router.delete("/{writer_id}")
def delete_writer(
    writer_id: int,
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> dict:
    return _service().delete_writer(db, writer_id)


@router.post("/{writer_id}/photo", response_model=WriterOut)
async def upload_writer_photo(
    writer_id: int,
    file: UploadFile = File(...),
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> WriterOut:
    content = await file.read()
    return _service().save_profile_photo(db, writer_id, file.filename or "photo.png", content)


@router.get("/{writer_id}/photo")
def get_writer_photo(
    writer_id: int,
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> FileResponse:
    w = db.get(Writer, writer_id)
    if not w or not w.photo_path or not Path(w.photo_path).exists():
        raise DecodeVisionError("PHOTO_NOT_FOUND", "Writer profile photo not found.", status_code=404)
    return FileResponse(w.photo_path)


@router.post("/{writer_id}/samples", response_model=SampleUploadResult)
async def upload_writer_samples(
    writer_id: int,
    files: List[UploadFile] = File(...),
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> SampleUploadResult:
    file_tuples = []
    for f in files:
        content = await f.read()
        file_tuples.append((f.filename or "sample.png", content))
    return _service().add_samples(db, writer_id, file_tuples)


@router.get("/{writer_id}/samples", response_model=List[SampleOut])
def get_writer_samples(
    writer_id: int,
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> List[SampleOut]:
    return _service().get_writer(db, writer_id).samples


@router.delete("/{writer_id}/samples/{sample_id}", response_model=WriterOut)
def delete_writer_sample(
    writer_id: int,
    sample_id: int,
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> WriterOut:
    return _service().delete_sample(db, writer_id, sample_id)


@router.put("/{writer_id}/samples/{sample_id}", response_model=SampleUploadResult)
async def replace_writer_sample(
    writer_id: int,
    sample_id: int,
    file: UploadFile = File(...),
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> SampleUploadResult:
    content = await file.read()
    return _service().replace_sample(db, writer_id, sample_id, file.filename or "replacement.png", content)


@router.get("/{writer_id}/samples/{sample_id}/image")
def get_sample_image(
    writer_id: int,
    sample_id: int,
    kind: str = Query(default="original", pattern="^(original|processed|lines)$"),
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> FileResponse:
    s = (
        db.query(HandwritingSample)
        .filter(HandwritingSample.id == sample_id, HandwritingSample.writer_id == writer_id)
        .first()
    )
    if not s:
        raise DecodeVisionError("SAMPLE_NOT_FOUND", "Handwriting sample not found.", status_code=404)

    if kind == "original":
        target = Path(s.stored_path)
    else:
        proc = db.query(ProcessedSample).filter(ProcessedSample.sample_id == s.id).first()
        if not proc:
            raise DecodeVisionError("PROCESSED_NOT_FOUND", "Processed sample not found.", status_code=404)
        target = (
            Path(proc.processed_image_path)
            if kind == "processed"
            else Path(proc.processed_image_path).parent / "lines_preview.png"
        )
    if not target.exists():
        raise DecodeVisionError("IMAGE_MISSING", "Sample image file missing from local storage.", status_code=404)
    return FileResponse(target)


@router.get("/{writer_id}/samples/{sample_id}/preview", response_model=PreprocessingPreviewOut)
def get_sample_preview(
    writer_id: int,
    sample_id: int,
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> PreprocessingPreviewOut:
    return _service().get_sample_preprocessing_preview(db, writer_id, sample_id)


@router.get("/{writer_id}/export")
def export_writer_profile(
    writer_id: int,
    confirmed_consent: bool = Query(default=False),
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> Response:
    if not confirmed_consent:
        raise DecodeVisionError(
            "CONSENT_CONFIRMATION_REQUIRED",
            "Explicit user confirmation is required before exporting writer data.",
            status_code=400,
        )
    writer_out = _service().get_writer(db, writer_id)
    if not writer_out.consent_confirmed:
        raise DecodeVisionError(
            "WRITER_CONSENT_MISSING",
            "Writer profile does not have recorded participant consent.",
            status_code=400,
        )
    samples = db.query(HandwritingSample).filter(HandwritingSample.writer_id == writer_id).all()
    paths = [Path(s.stored_path) for s in samples]
    zip_bytes = build_writer_export_zip(writer_out.model_dump(mode="json"), paths)
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{writer_out.writer_code}_consented_export.zip"'},
    )
