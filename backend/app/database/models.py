"""SQLAlchemy ORM models for Decode Vision local SQLite persistence."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class SchemaMigration(Base):
    __tablename__ = "schema_migrations"

    version: Mapped[int] = mapped_column(Integer, primary_key=True)
    description: Mapped[str] = mapped_column(String(255), nullable=False)
    applied_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Writer(Base):
    __tablename__ = "writers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    writer_code: Mapped[str] = mapped_column(String(32), unique=True, index=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    age: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    consent_confirmed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    consent_timestamp: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    photo_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="draft", nullable=False)  # draft | ready | trained
    is_draft: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    sample_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    accepted_sample_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    segment_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    quality_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )

    samples: Mapped[list["HandwritingSample"]] = relationship(
        back_populates="writer", cascade="all, delete-orphan"
    )
    processed_samples: Mapped[list["ProcessedSample"]] = relationship(
        back_populates="writer", cascade="all, delete-orphan"
    )
    embeddings: Mapped[list["WriterEmbedding"]] = relationship(
        back_populates="writer", cascade="all, delete-orphan"
    )


class HandwritingSample(Base):
    __tablename__ = "handwriting_samples"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    writer_id: Mapped[int] = mapped_column(ForeignKey("writers.id", ondelete="CASCADE"), index=True)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_path: Mapped[str] = mapped_column(String(600), nullable=False)
    file_format: Mapped[str] = mapped_column(String(16), nullable=False)
    page_number: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    sha256_hash: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    perceptual_hash: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    width: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    height: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    quality_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    quality_status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False)
    quality_issues_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    is_accepted: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_duplicate: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    writer: Mapped["Writer"] = relationship(back_populates="samples")
    processed_sample: Mapped[Optional["ProcessedSample"]] = relationship(
        back_populates="sample", uselist=False, cascade="all, delete-orphan"
    )


class ProcessedSample(Base):
    __tablename__ = "processed_samples"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sample_id: Mapped[int] = mapped_column(
        ForeignKey("handwriting_samples.id", ondelete="CASCADE"), unique=True, index=True
    )
    writer_id: Mapped[int] = mapped_column(ForeignKey("writers.id", ondelete="CASCADE"), index=True)
    processed_image_path: Mapped[str] = mapped_column(String(600), nullable=False)
    patches_dir: Mapped[str] = mapped_column(String(600), nullable=False)
    line_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    patch_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    slant_angle: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    stroke_width_px: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    baseline_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    feature_summary_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    sample: Mapped["HandwritingSample"] = relationship(back_populates="processed_sample")
    writer: Mapped["Writer"] = relationship(back_populates="processed_samples")


class DatasetSnapshot(Base):
    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    dataset_type: Mapped[str] = mapped_column(String(64), default="handwriting_dna", nullable=False)
    split_strategy: Mapped[str] = mapped_column(String(64), default="page_stratified_70_15_15", nullable=False)
    train_pages: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    val_pages: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    test_pages: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_patches: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    writer_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    metadata_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class TrainingRun(Base):
    __tablename__ = "training_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    dataset_id: Mapped[Optional[int]] = mapped_column(ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True)
    model_type: Mapped[str] = mapped_column(String(64), nullable=False)  # resnet18_metric | svm_hog_lbp | both
    status: Mapped[str] = mapped_column(String(32), default="queued", nullable=False)
    device_requested: Mapped[str] = mapped_column(String(16), default="auto", nullable=False)
    device_used: Mapped[str] = mapped_column(String(32), default="cpu", nullable=False)
    epochs: Mapped[int] = mapped_column(Integer, default=25, nullable=False)
    current_epoch: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    batch_size: Mapped[int] = mapped_column(Integer, default=16, nullable=False)
    learning_rate: Mapped[float] = mapped_column(Float, default=0.001, nullable=False)
    train_loss: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    val_loss: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    train_accuracy: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    val_accuracy: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    test_accuracy: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    macro_precision: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    macro_recall: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    macro_f1: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    open_set_threshold: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    far_unknown: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    frr_known: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    metrics_history_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    confusion_matrix_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    per_writer_metrics_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    logs_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_key: Mapped[str] = mapped_column(String(64), index=True, nullable=False)  # handwriting_dna
    model_name: Mapped[str] = mapped_column(String(120), nullable=False)
    architecture: Mapped[str] = mapped_column(String(64), nullable=False)
    version: Mapped[str] = mapped_column(String(32), nullable=False)
    training_run_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("training_runs.id", ondelete="SET NULL"), nullable=True
    )
    checkpoint_path: Mapped[str] = mapped_column(String(600), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    metrics_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class WriterEmbedding(Base):
    __tablename__ = "writer_embeddings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_version_id: Mapped[int] = mapped_column(
        ForeignKey("model_versions.id", ondelete="CASCADE"), index=True
    )
    writer_id: Mapped[int] = mapped_column(ForeignKey("writers.id", ondelete="CASCADE"), index=True)
    centroid_vector_json: Mapped[str] = mapped_column(Text, nullable=False)
    sample_patch_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    intra_similarity_mean: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    intra_similarity_std: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    writer: Mapped["Writer"] = relationship(back_populates="embeddings")


class PredictionHistory(Base):
    __tablename__ = "prediction_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    feature_type: Mapped[str] = mapped_column(String(48), index=True, nullable=False)
    mode: Mapped[str] = mapped_column(String(48), nullable=False)
    predicted_label: Mapped[str] = mapped_column(Text, nullable=False)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    decision_status: Mapped[str] = mapped_column(String(48), default="recognized", nullable=False)
    top_candidates_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    execution_device: Mapped[str] = mapped_column(String(32), nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    details_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class ToolkitHistory(Base):
    __tablename__ = "toolkit_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    lab_name: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    operation: Mapped[str] = mapped_column(String(120), nullable=False)
    input_summary: Mapped[str] = mapped_column(String(255), nullable=False)
    result_summary: Mapped[str] = mapped_column(Text, nullable=False)
    execution_device: Mapped[str] = mapped_column(String(32), nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class ApplicationSetting(Base):
    __tablename__ = "application_settings"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value_json: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )
