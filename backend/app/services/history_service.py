"""Prediction/toolkit history logging and dashboard overview aggregations."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.database.models import (
    HandwritingSample,
    ModelVersion,
    PredictionHistory,
    ToolkitHistory,
    TrainingRun,
    Writer,
)


def log_prediction(
    db: Session,
    *,
    feature_type: str,
    mode: str,
    predicted_label: str,
    confidence: Optional[float],
    decision_status: str,
    top_candidates: List[Dict[str, Any]],
    model_version: str,
    execution_device: str,
    latency_ms: float,
    details: Optional[Dict[str, Any]] = None,
) -> None:
    db.add(
        PredictionHistory(
            feature_type=feature_type,
            mode=mode,
            predicted_label=predicted_label[:2000],
            confidence=confidence,
            decision_status=decision_status,
            top_candidates_json=json.dumps(top_candidates),
            model_version=model_version,
            execution_device=execution_device,
            latency_ms=latency_ms,
            details_json=json.dumps(details or {}),
        )
    )
    db.commit()


def log_toolkit_operation(
    db: Session,
    *,
    lab_name: str,
    operation: str,
    input_summary: str,
    result_summary: str,
    execution_device: str,
    latency_ms: float,
) -> None:
    db.add(
        ToolkitHistory(
            lab_name=lab_name,
            operation=operation,
            input_summary=input_summary[:255],
            result_summary=result_summary[:2000],
            execution_device=execution_device,
            latency_ms=latency_ms,
        )
    )
    db.commit()


def get_overview_stats(db: Session) -> Dict[str, Any]:
    writer_count = db.query(Writer).count()
    page_count = db.query(HandwritingSample).filter(HandwritingSample.is_accepted == True).count()  # noqa: E712
    total_uploaded = db.query(HandwritingSample).count()
    active_mv = (
        db.query(ModelVersion)
        .filter(ModelVersion.model_key == "handwriting_dna", ModelVersion.is_active == True)  # noqa: E712
        .order_by(ModelVersion.id.desc())
        .first()
    )
    latest_run = (
        db.query(TrainingRun)
        .filter(TrainingRun.status == "completed")
        .order_by(TrainingRun.id.desc())
        .first()
    )
    active_run = (
        db.query(TrainingRun)
        .filter(TrainingRun.status.in_(["queued", "preparing", "running"]))
        .order_by(TrainingRun.id.desc())
        .first()
    )

    recent_preds = db.query(PredictionHistory).order_by(PredictionHistory.id.desc()).limit(10).all()
    activity = [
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
        for p in recent_preds
    ]

    return {
        "registered_writers": writer_count,
        "accepted_pages": page_count,
        "total_uploaded_pages": total_uploaded,
        "dna_model_trained": bool(active_mv),
        "dna_model_status": f"Trained ({active_mv.version})" if active_mv else "Not Trained",
        "last_training_date": (
            latest_run.finished_at.isoformat()
            if latest_run and latest_run.finished_at
            else None
        ),
        "last_validation_accuracy": (
            round(float(latest_run.val_accuracy), 4)
            if latest_run and latest_run.val_accuracy is not None
            else None
        ),
        "last_test_accuracy": (
            round(float(latest_run.test_accuracy), 4)
            if latest_run and latest_run.test_accuracy is not None
            else None
        ),
        "active_training_job": (
            {
                "job_id": active_run.job_id,
                "status": active_run.status,
                "current_epoch": active_run.current_epoch,
                "epochs": active_run.epochs,
            }
            if active_run
            else None
        ),
        "recent_activity": activity,
    }
