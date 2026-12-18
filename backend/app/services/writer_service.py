"""Writer profile management, sample upload/preprocessing, replacement, deletion, and invalidation."""

from __future__ import annotations

import json
import secrets
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
from sqlalchemy.orm import Session

from app.computer_vision.io_utils import decode_image_bytes, encode_png_base64, load_bgr_image, render_pdf_pages
from app.computer_vision.preprocessing import hamming_distance_hex, run_handwriting_preprocessing
from app.core.config import Settings, get_settings
from app.core.exceptions import DecodeVisionError
from app.database.models import (
    ApplicationSetting,
    HandwritingSample,
    ModelVersion,
    ProcessedSample,
    Writer,
    WriterEmbedding,
)
from app.schemas.writers import PreprocessingPreviewOut, SampleOut, SampleUploadResult, WriterCreate, WriterOut, WriterUpdate
from app.security.validation import sanitize_filename, validate_uploaded_bytes


class WriterService:
    """Handles Handwriting DNA writer registration, sample quality/dedup checks, and lifecycle."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def _get_min_required_samples(self, db: Session) -> int:
        row = db.get(ApplicationSetting, "min_pages_per_writer")
        if row:
            try:
                return int(json.loads(row.value_json))
            except Exception:
                pass
        return 10

    def _writer_to_out(self, db: Session, writer: Writer, include_samples: bool = True) -> WriterOut:
        min_req = self._get_min_required_samples(db)
        samples_out: List[SampleOut] = []
        if include_samples:
            rows = (
                db.query(HandwritingSample)
                .filter(HandwritingSample.writer_id == writer.id)
                .order_by(HandwritingSample.id.asc())
                .all()
            )
            for s in rows:
                proc = db.query(ProcessedSample).filter(ProcessedSample.sample_id == s.id).first()
                samples_out.append(
                    SampleOut(
                        id=s.id,
                        writer_id=s.writer_id,
                        original_filename=s.original_filename,
                        file_format=s.file_format,
                        page_number=s.page_number,
                        sha256_hash=s.sha256_hash,
                        perceptual_hash=s.perceptual_hash,
                        width=s.width,
                        height=s.height,
                        quality_score=s.quality_score,
                        quality_status=s.quality_status,
                        quality_issues=json.loads(s.quality_issues_json or "[]"),
                        is_accepted=s.is_accepted,
                        is_duplicate=s.is_duplicate,
                        line_count=proc.line_count if proc else 0,
                        patch_count=proc.patch_count if proc else 0,
                        slant_angle=proc.slant_angle if proc else 0.0,
                        stroke_width_px=proc.stroke_width_px if proc else 0.0,
                        baseline_score=proc.baseline_score if proc else 0.0,
                        original_url=f"/api/v1/writers/{writer.id}/samples/{s.id}/image?kind=original",
                        processed_url=(
                            f"/api/v1/writers/{writer.id}/samples/{s.id}/image?kind=processed"
                            if proc
                            else None
                        ),
                        created_at=s.created_at,
                    )
                )

        ready = bool(
            writer.consent_confirmed
            and not writer.is_draft
            and writer.accepted_sample_count >= min_req
        )
        return WriterOut(
            id=writer.id,
            writer_code=writer.writer_code,
            full_name=writer.full_name,
            age=writer.age,
            notes=writer.notes,
            consent_confirmed=writer.consent_confirmed,
            consent_timestamp=writer.consent_timestamp,
            photo_url=f"/api/v1/writers/{writer.id}/photo" if writer.photo_path else None,
            status=writer.status,
            is_draft=writer.is_draft,
            sample_count=writer.sample_count,
            accepted_sample_count=writer.accepted_sample_count,
            segment_count=writer.segment_count,
            quality_score=round(writer.quality_score, 1),
            min_required_samples=min_req,
            ready_for_training=ready,
            created_at=writer.created_at,
            updated_at=writer.updated_at,
            samples=samples_out,
        )

    def _recalculate_writer_stats(self, db: Session, writer: Writer) -> None:
        samples = db.query(HandwritingSample).filter(HandwritingSample.writer_id == writer.id).all()
        accepted = [s for s in samples if s.is_accepted]
        writer.sample_count = len(samples)
        writer.accepted_sample_count = len(accepted)
        proc_rows = db.query(ProcessedSample).filter(ProcessedSample.writer_id == writer.id).all()
        writer.segment_count = sum(p.patch_count for p in proc_rows)
        writer.quality_score = (
            sum(s.quality_score for s in accepted) / len(accepted)
            if accepted
            else (sum(s.quality_score for s in samples) / len(samples) if samples else 0.0)
        )
        min_req = self._get_min_required_samples(db)
        if writer.status != "trained":
            writer.status = (
                "ready"
                if (writer.consent_confirmed and not writer.is_draft and writer.accepted_sample_count >= min_req)
                else "draft"
            )

    def _invalidate_models_if_writer_enrolled(self, db: Session, writer_id: int) -> None:
        enrolled = db.query(WriterEmbedding).filter(WriterEmbedding.writer_id == writer_id).first()
        if enrolled:
            db.query(ModelVersion).filter(ModelVersion.model_key == "handwriting_dna").update({"is_active": False})
            db.query(WriterEmbedding).filter(WriterEmbedding.writer_id == writer_id).delete()
            db.query(Writer).filter(Writer.status == "trained").update({"status": "ready"})

    def list_writers(self, db: Session, include_samples: bool = False) -> List[WriterOut]:
        rows = db.query(Writer).order_by(Writer.created_at.desc()).all()
        return [self._writer_to_out(db, w, include_samples=include_samples) for w in rows]

    def get_writer(self, db: Session, writer_id: int) -> WriterOut:
        w = db.get(Writer, writer_id)
        if not w:
            raise DecodeVisionError("WRITER_NOT_FOUND", f"Writer #{writer_id} not found.", status_code=404)
        return self._writer_to_out(db, w, include_samples=True)

    def create_writer(self, db: Session, payload: WriterCreate) -> WriterOut:
        writer_code = f"WR-{datetime.now(timezone.utc).strftime('%y%m')}-{secrets.token_hex(3).upper()}"
        writer = Writer(
            writer_code=writer_code,
            full_name=payload.full_name.strip(),
            age=payload.age,
            notes=payload.notes.strip() if payload.notes else None,
            consent_confirmed=payload.consent_confirmed,
            consent_timestamp=datetime.now(timezone.utc) if payload.consent_confirmed else None,
            is_draft=payload.is_draft or (not payload.consent_confirmed),
            status="draft",
        )
        db.add(writer)
        db.commit()
        db.refresh(writer)
        return self._writer_to_out(db, writer, include_samples=True)

    def update_writer(self, db: Session, writer_id: int, payload: WriterUpdate) -> WriterOut:
        w = db.get(Writer, writer_id)
        if not w:
            raise DecodeVisionError("WRITER_NOT_FOUND", f"Writer #{writer_id} not found.", status_code=404)
        if payload.full_name is not None:
            w.full_name = payload.full_name.strip()
        if payload.age is not None:
            w.age = payload.age
        if payload.notes is not None:
            w.notes = payload.notes.strip()
        if payload.consent_confirmed is not None:
            w.consent_confirmed = payload.consent_confirmed
            w.consent_timestamp = datetime.now(timezone.utc) if payload.consent_confirmed else None
            if not payload.consent_confirmed:
                w.is_draft = True
        if payload.is_draft is not None:
            w.is_draft = payload.is_draft if w.consent_confirmed else True
        self._recalculate_writer_stats(db, w)
        db.commit()
        db.refresh(w)
        return self._writer_to_out(db, w, include_samples=True)

    def save_profile_photo(self, db: Session, writer_id: int, filename: str, content: bytes) -> WriterOut:
        w = db.get(Writer, writer_id)
        if not w:
            raise DecodeVisionError("WRITER_NOT_FOUND", f"Writer #{writer_id} not found.", status_code=404)
        validated = validate_uploaded_bytes(
            filename,
            content,
            allow_pdf=False,
            max_upload_mb=10,
            max_image_pixels=self.settings.max_image_pixels,
        )
        writer_dir = self.settings.datasets_dir / f"writer_{w.id}"
        writer_dir.mkdir(parents=True, exist_ok=True)
        ext = validated.detected_kind.lower()
        photo_path = writer_dir / f"profile_photo.{ext}"
        photo_path.write_bytes(content)
        w.photo_path = str(photo_path)
        db.commit()
        db.refresh(w)
        return self._writer_to_out(db, w, include_samples=True)

    def add_samples(self, db: Session, writer_id: int, files: List[tuple[str, bytes]]) -> SampleUploadResult:
        w = db.get(Writer, writer_id)
        if not w:
            raise DecodeVisionError("WRITER_NOT_FOUND", f"Writer #{writer_id} not found.", status_code=404)

        existing_samples = db.query(HandwritingSample).filter(HandwritingSample.writer_id == writer_id).all()
        existing_sha = {s.sha256_hash for s in existing_samples}
        existing_phash = [s.perceptual_hash for s in existing_samples]

        raw_dir = self.settings.datasets_dir / f"writer_{w.id}" / "raw"
        proc_base_dir = self.settings.processed_dir / f"writer_{w.id}"
        raw_dir.mkdir(parents=True, exist_ok=True)
        proc_base_dir.mkdir(parents=True, exist_ok=True)

        created_samples: List[HandwritingSample] = []
        warnings: List[str] = []
        accepted_cnt = 0
        rejected_cnt = 0

        for fname, content in files:
            validated = validate_uploaded_bytes(
                fname,
                content,
                allow_pdf=True,
                max_upload_mb=self.settings.max_upload_mb,
                max_pdf_pages=self.settings.max_pdf_pages,
                max_image_pixels=self.settings.max_image_pixels,
            )

            if validated.detected_kind == "PDF":
                pages = render_pdf_pages(content, dpi=200, max_pages=self.settings.max_pdf_pages)
                page_tuples = [(idx + 1, page_bgr, "PDF") for idx, page_bgr in enumerate(pages)]
            else:
                img_bgr = decode_image_bytes(content)
                page_tuples = [(1, img_bgr, validated.detected_kind)]

            for page_num, img_bgr, fmt in page_tuples:
                token = secrets.token_hex(4)
                stem = Path(sanitize_filename(fname)).stem
                raw_name = f"{stem}_p{page_num:02d}_{token}.png"
                raw_path = raw_dir / raw_name

                ok, png_buf = cv2.imencode(".png", img_bgr)
                if not ok:
                    continue
                page_bytes = png_buf.tobytes()
                raw_path.write_bytes(page_bytes)

                import hashlib
                page_sha = hashlib.sha256(page_bytes).hexdigest()

                prep = run_handwriting_preprocessing(img_bgr, patch_size=128, strict_handwriting=True)
                is_dup = page_sha in existing_sha or any(
                    hamming_distance_hex(prep.perceptual_hash, ph) <= 5 for ph in existing_phash
                )
                issues = list(prep.quality.issues)
                if is_dup:
                    issues.append("Duplicate or near-duplicate handwriting page detected.")
                if len(prep.patches) < 2:
                    issues.append("Too few handwriting line segments extracted.")

                is_accepted = bool(prep.quality.is_acceptable and not is_dup and len(prep.patches) >= 2)
                if is_accepted:
                    accepted_cnt += 1
                else:
                    rejected_cnt += 1
                    warnings.append(f"{fname} (page {page_num}): {'; '.join(issues) or 'Low quality'}")

                existing_sha.add(page_sha)
                existing_phash.append(prep.perceptual_hash)

                sample_row = HandwritingSample(
                    writer_id=w.id,
                    original_filename=fname,
                    stored_path=str(raw_path),
                    file_format=fmt,
                    page_number=page_num,
                    sha256_hash=page_sha,
                    perceptual_hash=prep.perceptual_hash,
                    width=prep.quality.width,
                    height=prep.quality.height,
                    quality_score=prep.quality.quality_score,
                    quality_status="Duplicate" if is_dup else prep.quality.suitability,
                    quality_issues_json=json.dumps(issues),
                    is_accepted=is_accepted,
                    is_duplicate=is_dup,
                )
                db.add(sample_row)
                db.flush()

                # Save processed page and patches separately
                sample_proc_dir = proc_base_dir / f"sample_{sample_row.id}"
                patches_dir = sample_proc_dir / "patches"
                patches_dir.mkdir(parents=True, exist_ok=True)
                proc_img_path = sample_proc_dir / "processed_page.png"
                lines_img_path = sample_proc_dir / "lines_preview.png"
                cv2.imwrite(str(proc_img_path), prep.cropped_page)
                cv2.imwrite(str(lines_img_path), prep.lines_preview)

                for p_idx, patch_arr in enumerate(prep.patches):
                    cv2.imwrite(str(patches_dir / f"patch_{p_idx:03d}.png"), patch_arr)

                db.add(
                    ProcessedSample(
                        sample_id=sample_row.id,
                        writer_id=w.id,
                        processed_image_path=str(proc_img_path),
                        patches_dir=str(patches_dir),
                        line_count=len(prep.line_boxes),
                        patch_count=len(prep.patches),
                        slant_angle=float(prep.metrics.get("slant_angle_deg", 0.0)),
                        stroke_width_px=float(prep.metrics.get("stroke_width_px", 0.0)),
                        baseline_score=float(prep.metrics.get("baseline_consistency", 0.0)),
                        feature_summary_json=json.dumps(prep.metrics),
                    )
                )
                created_samples.append(sample_row)

        self._recalculate_writer_stats(db, w)
        if accepted_cnt > 0:
            self._invalidate_models_if_writer_enrolled(db, w.id)
        db.commit()

        writer_out = self._writer_to_out(db, w, include_samples=True)
        created_ids = {s.id for s in created_samples}
        uploaded_out = [s for s in writer_out.samples if s.id in created_ids]
        return SampleUploadResult(
            uploaded_count=len(created_samples),
            accepted_count=accepted_cnt,
            rejected_count=rejected_cnt,
            samples=uploaded_out,
            warnings=warnings,
        )

    def delete_sample(self, db: Session, writer_id: int, sample_id: int) -> WriterOut:
        s = (
            db.query(HandwritingSample)
            .filter(HandwritingSample.id == sample_id, HandwritingSample.writer_id == writer_id)
            .first()
        )
        if not s:
            raise DecodeVisionError("SAMPLE_NOT_FOUND", "Handwriting sample not found.", status_code=404)

        raw_path = Path(s.stored_path)
        proc = db.query(ProcessedSample).filter(ProcessedSample.sample_id == s.id).first()
        proc_dir = Path(proc.processed_image_path).parent if proc else None

        db.delete(s)
        db.flush()
        if raw_path.exists():
            raw_path.unlink(missing_ok=True)
        if proc_dir and proc_dir.exists():
            shutil.rmtree(proc_dir, ignore_errors=True)

        w = db.get(Writer, writer_id)
        if w:
            self._recalculate_writer_stats(db, w)
            self._invalidate_models_if_writer_enrolled(db, writer_id)
        db.commit()
        return self.get_writer(db, writer_id)

    def replace_sample(
        self, db: Session, writer_id: int, sample_id: int, filename: str, content: bytes
    ) -> SampleUploadResult:
        self.delete_sample(db, writer_id, sample_id)
        return self.add_samples(db, writer_id, [(filename, content)])

    def get_sample_preprocessing_preview(self, db: Session, writer_id: int, sample_id: int) -> PreprocessingPreviewOut:
        s = (
            db.query(HandwritingSample)
            .filter(HandwritingSample.id == sample_id, HandwritingSample.writer_id == writer_id)
            .first()
        )
        proc = db.query(ProcessedSample).filter(ProcessedSample.sample_id == sample_id).first()
        if not s or not proc:
            raise DecodeVisionError("SAMPLE_NOT_FOUND", "Sample or processed preview not found.", status_code=404)

        orig = load_bgr_image(Path(s.stored_path))
        proc_img = load_bgr_image(Path(proc.processed_image_path))
        lines_path = Path(proc.processed_image_path).parent / "lines_preview.png"
        lines_img = load_bgr_image(lines_path) if lines_path.exists() else proc_img

        patch_b64s: List[str] = []
        for p in sorted(Path(proc.patches_dir).glob("*.png"))[:8]:
            patch_b64s.append(encode_png_base64(load_bgr_image(p), max_width=256))

        return PreprocessingPreviewOut(
            sample_id=sample_id,
            original_base64=encode_png_base64(orig, max_width=900),
            processed_base64=encode_png_base64(proc_img, max_width=900),
            lines_preview_base64=encode_png_base64(lines_img, max_width=900),
            patch_previews_base64=patch_b64s,
            metrics=json.loads(proc.feature_summary_json or "{}"),
        )

    def delete_writer(self, db: Session, writer_id: int) -> Dict[str, Any]:
        w = db.get(Writer, writer_id)
        if not w:
            raise DecodeVisionError("WRITER_NOT_FOUND", f"Writer #{writer_id} not found.", status_code=404)

        self._invalidate_models_if_writer_enrolled(db, writer_id)
        raw_dir = self.settings.datasets_dir / f"writer_{writer_id}"
        proc_dir = self.settings.processed_dir / f"writer_{writer_id}"

        db.delete(w)
        db.commit()

        if raw_dir.exists():
            shutil.rmtree(raw_dir, ignore_errors=True)
        if proc_dir.exists():
            shutil.rmtree(proc_dir, ignore_errors=True)

        return {"deleted_writer_id": writer_id, "models_invalidated": True}
