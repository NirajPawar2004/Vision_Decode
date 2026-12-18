"""Toolkit Labs endpoints (Labs 1 through 10)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Body, Depends, File, Form, Query, UploadFile
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.computer_vision.features import extract_handwriting_features
from app.computer_vision.io_utils import decode_image_bytes, encode_png_base64, load_bgr_image, render_pdf_pages
from app.computer_vision.quality import analyze_image_quality
from app.computer_vision.segmentation import segment_document
from app.computer_vision.toolkit_ops import apply_edge_detection, apply_studio_operation, scan_document
from app.core.config import get_settings
from app.core.device import get_device_manager
from app.core.exceptions import DecodeVisionError
from app.database.engine import get_db
from app.database.models import HandwritingSample, ProcessedSample, TrainingRun, Writer
from app.ml.text_recognition.service import get_text_service
from app.schemas.recognition import TextRecognitionResponse
from app.schemas.toolkit import (
    DatasetExplorerResponse,
    DocumentScanResponse,
    EdgeDetectionResponse,
    FeatureExtractionResponse,
    ImageQualityResponse,
    OCRResponse,
    PreprocessStudioResponse,
    SegmentBox,
    SegmentationResponse,
)
from app.security.auth import SessionRecord, require_session
from app.security.validation import validate_uploaded_bytes
from app.services.export_service import build_writer_export_zip, export_feature_vector_bytes
from app.services.history_service import log_toolkit_operation
from app.services.ocr_service import get_ocr_service

router = APIRouter(prefix="/toolkit", tags=["toolkit-labs"])


async def _decode_upload(file: UploadFile, allow_pdf: bool = True):
    settings = get_settings()
    content = await file.read()
    validated = validate_uploaded_bytes(
        file.filename or "toolkit_input.png",
        content,
        allow_pdf=allow_pdf,
        max_upload_mb=settings.max_upload_mb,
        max_pdf_pages=settings.max_pdf_pages,
        max_image_pixels=settings.max_image_pixels,
    )
    if validated.detected_kind == "PDF":
        pages = render_pdf_pages(content, dpi=200, max_pages=1)
        if not pages:
            raise DecodeVisionError("EMPTY_PDF", "PDF page could not be rasterized.", status_code=400)
        return pages[0], validated.sanitized_name
    return decode_image_bytes(content), validated.sanitized_name


@router.post("/ocr", response_model=OCRResponse)
async def toolkit_ocr(
    file: UploadFile = File(...),
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> OCRResponse:
    img, fname = await _decode_upload(file)
    res = get_ocr_service().extract_text(img)
    log_toolkit_operation(
        db,
        lab_name="ocr",
        operation="printed_ocr",
        input_summary=fname,
        result_summary=f"{len(res.regions)} text regions detected",
        execution_device="CPU",
        latency_ms=res.latency_ms,
    )
    return res


@router.post("/htr", response_model=TextRecognitionResponse)
async def toolkit_htr(
    file: UploadFile = File(...),
    device: Optional[str] = Form(default=None),
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> TextRecognitionResponse:
    img, fname = await _decode_upload(file)
    res = get_text_service().recognize(img, device_override=device)
    log_toolkit_operation(
        db,
        lab_name="htr",
        operation="handwritten_document_htr",
        input_summary=fname,
        result_summary=f"{res.line_count} lines recognized",
        execution_device=res.execution_device,
        latency_ms=res.latency_ms,
    )
    return res


@router.post("/preprocess", response_model=PreprocessStudioResponse)
async def toolkit_preprocess(
    file: UploadFile = File(...),
    operation: str = Form(...),
    params_json: str = Form(default="{}"),
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> PreprocessStudioResponse:
    start = time.perf_counter()
    img, fname = await _decode_upload(file)
    try:
        params = json.loads(params_json) if params_json else {}
    except json.JSONDecodeError as exc:
        raise DecodeVisionError("INVALID_PARAMS", f"Invalid JSON parameters: {exc}", status_code=400) from exc

    try:
        processed = apply_studio_operation(img, operation, params)
    except ValueError as exc:
        raise DecodeVisionError("UNSUPPORTED_OPERATION", str(exc), status_code=400) from exc

    elapsed = round((time.perf_counter() - start) * 1000.0, 2)
    log_toolkit_operation(
        db,
        lab_name="image_processing_studio",
        operation=operation,
        input_summary=fname,
        result_summary="Image filter applied",
        execution_device="CPU",
        latency_ms=elapsed,
    )
    return PreprocessStudioResponse(
        operation=operation,
        original_base64=encode_png_base64(img, max_width=1000),
        processed_base64=encode_png_base64(processed, max_width=1000),
        params=params,
        latency_ms=elapsed,
    )


@router.post("/segment", response_model=SegmentationResponse)
async def toolkit_segment(
    file: UploadFile = File(...),
    mode: str = Form(default="line"),
    include_crops: bool = Form(default=True),
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> SegmentationResponse:
    start = time.perf_counter()
    img, fname = await _decode_upload(file)
    seg = segment_document(img, mode=mode)
    boxes: List[SegmentBox] = []
    for idx, (x, y, w, h) in enumerate(seg.boxes[:80]):
        crop_b64 = encode_png_base64(seg.crops[idx], max_width=320) if include_crops and idx < 24 else None
        boxes.append(SegmentBox(index=idx + 1, bbox=[x, y, w, h], area=w * h, crop_base64=crop_b64))

    elapsed = round((time.perf_counter() - start) * 1000.0, 2)
    log_toolkit_operation(
        db,
        lab_name="text_segmentation",
        operation=mode,
        input_summary=fname,
        result_summary=f"{len(seg.boxes)} {mode} regions detected",
        execution_device="CPU",
        latency_ms=elapsed,
    )
    return SegmentationResponse(
        mode=seg.mode,
        count=len(seg.boxes),
        boxes=boxes,
        annotated_base64=encode_png_base64(seg.annotated, max_width=1100),
        note=seg.note,
        latency_ms=elapsed,
    )


@router.post("/features", response_model=FeatureExtractionResponse)
async def toolkit_features(
    file: UploadFile = File(...),
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> FeatureExtractionResponse:
    start = time.perf_counter()
    img, fname = await _decode_upload(file)
    res = extract_handwriting_features(img, hog_size=128)
    vec_list = [round(float(v), 5) for v in res.feature_vector.tolist()]

    elapsed = round((time.perf_counter() - start) * 1000.0, 2)
    log_toolkit_operation(
        db,
        lab_name="feature_extraction",
        operation="hog_lbp_geometry",
        input_summary=fname,
        result_summary=f"{len(vec_list)}-D descriptor extracted",
        execution_device="CPU",
        latency_ms=elapsed,
    )
    return FeatureExtractionResponse(
        hog_preview_base64=encode_png_base64(res.hog_preview, max_width=400),
        lbp_preview_base64=encode_png_base64(res.lbp_preview, max_width=400),
        contours_preview_base64=encode_png_base64(res.contours_preview, max_width=400),
        edges_preview_base64=encode_png_base64(res.edges_preview, max_width=400),
        cnn_feature_map_base64=None,
        pixel_histogram=res.pixel_histogram,
        metrics=res.metrics,
        feature_vector_preview=vec_list[:32],
        full_feature_vector=vec_list,
        latency_ms=elapsed,
    )


@router.post("/features/export")
def toolkit_export_features(
    payload: Dict[str, Any] = Body(...),
    fmt: str = Query(default="csv", pattern="^(csv|json)$"),
    _session: SessionRecord = Depends(require_session),
) -> Response:
    metrics = payload.get("metrics", {})
    vec = payload.get("full_feature_vector", [])
    raw, media_type, filename = export_feature_vector_bytes(metrics, vec, fmt=fmt)
    return Response(
        content=raw,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.post("/edges", response_model=EdgeDetectionResponse)
async def toolkit_edges(
    file: UploadFile = File(...),
    method: str = Form(default="canny"),
    params_json: str = Form(default="{}"),
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> EdgeDetectionResponse:
    start = time.perf_counter()
    img, fname = await _decode_upload(file)
    try:
        params = json.loads(params_json) if params_json else {}
    except json.JSONDecodeError as exc:
        raise DecodeVisionError("INVALID_PARAMS", f"Invalid JSON parameters: {exc}", status_code=400) from exc

    try:
        edges = apply_edge_detection(img, method, params)
    except ValueError as exc:
        raise DecodeVisionError("UNSUPPORTED_METHOD", str(exc), status_code=400) from exc

    elapsed = round((time.perf_counter() - start) * 1000.0, 2)
    log_toolkit_operation(
        db,
        lab_name="edge_detection",
        operation=method,
        input_summary=fname,
        result_summary=f"{method} edge map computed",
        execution_device="CPU",
        latency_ms=elapsed,
    )
    return EdgeDetectionResponse(
        method=method,
        original_base64=encode_png_base64(img, max_width=900),
        edges_base64=encode_png_base64(edges, max_width=900),
        params=params,
        latency_ms=elapsed,
    )


@router.post("/scan", response_model=DocumentScanResponse)
async def toolkit_scan_document(
    file: UploadFile = File(...),
    corners_json: Optional[str] = Form(default=None),
    enhance: bool = Form(default=True),
    shadow_removal: bool = Form(default=True),
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> DocumentScanResponse:
    start = time.perf_counter()
    img, fname = await _decode_upload(file)
    manual_corners = json.loads(corners_json) if corners_json else None
    scanned, detected_corners, auto_detected = scan_document(
        img,
        manual_corners=manual_corners,
        enhance=enhance,
        shadow_removal=shadow_removal,
    )
    elapsed = round((time.perf_counter() - start) * 1000.0, 2)
    log_toolkit_operation(
        db,
        lab_name="document_scanner",
        operation="perspective_scan",
        input_summary=fname,
        result_summary="auto-boundary detected" if auto_detected else "manual/fallback frame",
        execution_device="CPU",
        latency_ms=elapsed,
    )
    return DocumentScanResponse(
        original_base64=encode_png_base64(img, max_width=900),
        scanned_base64=encode_png_base64(scanned, max_width=1100),
        detected_corners=detected_corners,
        auto_detected=auto_detected,
        latency_ms=elapsed,
    )


@router.post("/quality", response_model=ImageQualityResponse)
async def toolkit_quality(
    file: UploadFile = File(...),
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> ImageQualityResponse:
    start = time.perf_counter()
    img, fname = await _decode_upload(file)
    qa = analyze_image_quality(img, strict_handwriting=False)
    elapsed = round((time.perf_counter() - start) * 1000.0, 2)
    log_toolkit_operation(
        db,
        lab_name="image_quality_analyzer",
        operation="quality_audit",
        input_summary=fname,
        result_summary=f"Score {qa.quality_score}/100 ({qa.suitability})",
        execution_device="CPU",
        latency_ms=elapsed,
    )
    return ImageQualityResponse(
        width=qa.width,
        height=qa.height,
        resolution_mp=qa.resolution_mp,
        blur_laplacian_var=qa.blur_laplacian_var,
        brightness_mean=qa.brightness_mean,
        contrast_std=qa.contrast_std,
        noise_estimate=qa.noise_estimate,
        foreground_coverage=qa.foreground_coverage,
        quality_score=qa.quality_score,
        suitability=qa.suitability,
        issues=qa.issues,
        suggestions=qa.suggestions,
        latency_ms=elapsed,
    )


@router.get("/performance")
def toolkit_model_performance(
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> dict:
    settings = get_settings()
    eval_dir = settings.project_root / "research" / "evaluation"
    evaluations: Dict[str, Any] = {}
    if eval_dir.exists():
        for f in sorted(eval_dir.glob("*.json")):
            try:
                evaluations[f.stem] = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                pass

    runs = db.query(TrainingRun).order_by(TrainingRun.id.desc()).limit(10).all()
    training_history = [
        {
            "job_id": r.job_id,
            "model_type": r.model_type,
            "status": r.status,
            "device_used": r.device_used,
            "epochs": r.epochs,
            "val_accuracy": r.val_accuracy,
            "test_accuracy": r.test_accuracy,
            "macro_precision": r.macro_precision,
            "macro_recall": r.macro_recall,
            "macro_f1": r.macro_f1,
            "open_set_threshold": r.open_set_threshold,
            "far_unknown": r.far_unknown,
            "frr_known": r.frr_known,
            "metrics_history": json.loads(r.metrics_history_json or "[]"),
            "confusion_matrix": json.loads(r.confusion_matrix_json or "{}"),
            "started_at": r.started_at.isoformat() if r.started_at else None,
        }
        for r in runs
    ]

    return {
        "pretrained_evaluations": evaluations,
        "training_runs": training_history,
        "hardware": get_device_manager().diagnostics.to_dict(),
    }


@router.get("/dataset", response_model=DatasetExplorerResponse)
def toolkit_dataset_explorer(
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> DatasetExplorerResponse:
    writers = db.query(Writer).all()
    samples = db.query(HandwritingSample).all()
    accepted = [s for s in samples if s.is_accepted]
    dups = [s for s in samples if s.is_duplicate]
    invalid = [s for s in samples if not s.is_accepted and not s.is_duplicate]
    total_segments = sum(w.segment_count for w in writers)

    writer_dist = [
        {
            "writer_id": w.id,
            "writer_code": w.writer_code,
            "full_name": w.full_name,
            "sample_count": w.sample_count,
            "accepted_count": w.accepted_sample_count,
            "segment_count": w.segment_count,
            "quality_score": round(w.quality_score, 1),
            "status": w.status,
        }
        for w in writers
    ]

    q_bins = {"Excellent": 0, "Good": 0, "Acceptable": 0, "Rejected": 0, "Duplicate": 0}
    for s in samples:
        q_bins[s.quality_status] = q_bins.get(s.quality_status, 0) + 1

    previews: List[Dict[str, Any]] = []
    for s in samples[:12]:
        try:
            img = load_bgr_image(Path(s.stored_path))
            thumb = encode_png_base64(img, max_width=240)
        except Exception:
            thumb = ""
        previews.append(
            {
                "sample_id": s.id,
                "writer_id": s.writer_id,
                "filename": s.original_filename,
                "quality_score": s.quality_score,
                "quality_status": s.quality_status,
                "is_accepted": s.is_accepted,
                "thumbnail_base64": thumb,
            }
        )

    return DatasetExplorerResponse(
        total_writers=len(writers),
        total_samples=len(samples),
        accepted_samples=len(accepted),
        duplicate_samples=len(dups),
        invalid_samples=len(invalid),
        total_segments=total_segments,
        writer_distribution=writer_dist,
        quality_distribution=q_bins,
        sample_previews=previews,
    )


@router.get("/dataset/export")
def toolkit_export_dataset(
    confirmed_consent: bool = Query(default=False),
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> Response:
    if not confirmed_consent:
        raise DecodeVisionError(
            "CONSENT_CONFIRMATION_REQUIRED",
            "User confirmation is required to export the local handwriting dataset.",
            status_code=400,
        )
    writers = db.query(Writer).filter(Writer.consent_confirmed == True).all()  # noqa: E712
    sample_paths: List[Path] = []
    meta = []
    for w in writers:
        w_samples = db.query(HandwritingSample).filter(HandwritingSample.writer_id == w.id).all()
        sample_paths.extend(Path(s.stored_path) for s in w_samples)
        meta.append({"writer_code": w.writer_code, "full_name": w.full_name, "samples": len(w_samples)})

    raw_zip = build_writer_export_zip({"writers": meta}, sample_paths)
    return Response(
        content=raw_zip,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="decode_vision_consented_dataset.zip"'},
    )
