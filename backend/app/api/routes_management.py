"""Model registry, history, settings, and SQLite storage management routes."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, Depends, File, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.device import get_device_manager
from app.core.exceptions import DecodeVisionError
from app.database.engine import DEFAULT_APP_SETTINGS, get_db, get_db_manager
from app.database.models import ApplicationSetting, ModelVersion, PredictionHistory, ToolkitHistory
from app.ml.model_registry import ModelRegistry
from app.schemas.settings import SettingsResponse, SettingsUpdateRequest
from app.security.auth import SessionRecord, require_session
from app.security.validation import safe_extract_zip

router = APIRouter(tags=["management"])


@router.get("/models")
def list_models(_session: SessionRecord = Depends(require_session), db: Session = Depends(get_db)) -> dict:
    settings = get_settings()
    reg = ModelRegistry(settings)
    manifest = reg.load_manifest()
    status = reg.get_status_summary()
    dna_versions = db.query(ModelVersion).order_by(ModelVersion.id.desc()).limit(10).all()
    return {
        "manifest": manifest,
        "status": status,
        "handwriting_dna_versions": [
            {
                "id": m.id,
                "version": m.version,
                "architecture": m.architecture,
                "is_active": m.is_active,
                "file_size_bytes": m.file_size_bytes,
                "sha256": m.sha256,
                "metrics": json.loads(m.metrics_json or "{}"),
                "created_at": m.created_at.isoformat() if m.created_at else None,
            }
            for m in dna_versions
        ],
    }


@router.delete("/models/{model_id}")
def delete_dna_model(
    model_id: int,
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> dict:
    mv = db.get(ModelVersion, model_id)
    if not mv:
        raise DecodeVisionError("MODEL_NOT_FOUND", "Model version not found.", status_code=404)
    ckpt = Path(mv.checkpoint_path)
    db.delete(mv)
    db.commit()
    if ckpt.exists():
        ckpt.unlink(missing_ok=True)
    return {"deleted_model_id": model_id}


@router.get("/history")
def get_history(_session: SessionRecord = Depends(require_session), db: Session = Depends(get_db)) -> dict:
    preds = db.query(PredictionHistory).order_by(PredictionHistory.id.desc()).limit(50).all()
    tk = db.query(ToolkitHistory).order_by(ToolkitHistory.id.desc()).limit(50).all()
    return {
        "predictions": [
            {
                "id": p.id,
                "feature_type": p.feature_type,
                "mode": p.mode,
                "predicted_label": p.predicted_label,
                "confidence": p.confidence,
                "decision_status": p.decision_status,
                "model_version": p.model_version,
                "execution_device": p.execution_device,
                "latency_ms": p.latency_ms,
                "created_at": p.created_at.isoformat() if p.created_at else None,
            }
            for p in preds
        ],
        "toolkit": [
            {
                "id": t.id,
                "lab_name": t.lab_name,
                "operation": t.operation,
                "input_summary": t.input_summary,
                "result_summary": t.result_summary,
                "execution_device": t.execution_device,
                "latency_ms": t.latency_ms,
                "created_at": t.created_at.isoformat() if t.created_at else None,
            }
            for t in tk
        ],
    }


@router.get("/settings", response_model=SettingsResponse)
def get_app_settings(_session: SessionRecord = Depends(require_session), db: Session = Depends(get_db)) -> SettingsResponse:
    settings_map: Dict[str, Any] = dict(DEFAULT_APP_SETTINGS)
    for row in db.query(ApplicationSetting).all():
        try:
            settings_map[row.key] = json.loads(row.value_json)
        except Exception:
            pass
    return SettingsResponse(
        settings=settings_map,
        data_dir=str(get_settings().data_dir),
        database_integrity=get_db_manager().check_integrity(),
    )


@router.patch("/settings", response_model=SettingsResponse)
def update_app_settings(
    payload: SettingsUpdateRequest,
    _session: SessionRecord = Depends(require_session),
    db: Session = Depends(get_db),
) -> SettingsResponse:
    updates = payload.model_dump(exclude_none=True)
    for key, val in updates.items():
        row = db.get(ApplicationSetting, key)
        if row:
            row.value_json = json.dumps(val)
        else:
            db.add(ApplicationSetting(key=key, value_json=json.dumps(val)))
    db.commit()

    if "execution_device" in updates:
        get_device_manager().refresh(str(updates["execution_device"]))
    if "min_pages_per_writer" in updates:
        from app.database.models import Writer
        from app.services.writer_service import WriterService

        ws = WriterService()
        for w in db.query(Writer).all():
            ws._recalculate_writer_stats(db, w)
        db.commit()

    return get_app_settings(_session=_session, db=db)


@router.post("/storage/backup")
def backup_local_storage(_session: SessionRecord = Depends(require_session)) -> FileResponse:
    backup_path = get_db_manager().create_backup(include_samples=True)
    return FileResponse(
        backup_path,
        media_type="application/zip",
        filename=backup_path.name,
    )


@router.post("/storage/restore")
async def restore_local_storage(
    file: UploadFile = File(...),
    _session: SessionRecord = Depends(require_session),
) -> dict:
    content = await file.read()
    if not content:
        raise DecodeVisionError("EMPTY_BACKUP", "Backup ZIP file is empty.", status_code=400)
    settings = get_settings()
    restore_tmp = settings.cache_dir / "restore_stage"
    if restore_tmp.exists():
        shutil.rmtree(restore_tmp, ignore_errors=True)
    restore_tmp.mkdir(parents=True, exist_ok=True)
    try:
        extracted = safe_extract_zip(content, restore_tmp)
        db_candidate = restore_tmp / "database" / "decode_vision.db"
        if not db_candidate.exists():
            raise DecodeVisionError(
                "INVALID_BACKUP",
                "Backup archive does not contain database/decode_vision.db.",
                status_code=400,
            )
        db_mgr = get_db_manager()
        db_mgr.dispose()
        shutil.copy2(db_candidate, settings.database_path)
        for folder_name, target in (("datasets", settings.datasets_dir), ("models", settings.models_data_dir)):
            src = restore_tmp / folder_name
            if src.exists():
                shutil.copytree(src, target, dirs_exist_ok=True)
        db_mgr.initialize()
        return {"restored": True, "files_extracted": extracted}
    finally:
        shutil.rmtree(restore_tmp, ignore_errors=True)


@router.get("/storage/integrity")
def check_storage_integrity(_session: SessionRecord = Depends(require_session)) -> dict:
    return get_db_manager().check_integrity()
