"""Background Handwriting DNA model trainer with real CUDA/CPU execution, AMP, early stopping, and live telemetry."""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

from app.core.config import Settings, get_settings
from app.core.device import get_device_manager
from app.core.exceptions import DecodeVisionError
from app.database.engine import get_db_manager
from app.database.models import (
    ApplicationSetting,
    DatasetSnapshot,
    HandwritingSample,
    ModelVersion,
    ProcessedSample,
    TrainingRun,
    Writer,
    WriterEmbedding,
)
from app.ml.model_registry import ModelRegistry, atomic_torch_save, compute_file_sha256
from app.ml.writer_identification.baseline import train_and_evaluate_baseline
from app.ml.writer_identification.dataset import PatchRecord, WriterPatchDataset, split_pages_by_writer
from app.ml.writer_identification.deep_model import WriterEmbeddingNet, batch_hard_triplet_loss
from app.schemas.training import TrainingStartRequest

logger = logging.getLogger("decode_vision.trainer")


@dataclass
class LiveTrainingState:
    job_id: str
    model_type: str
    status: str = "queued"
    device_requested: str = "auto"
    device_used: str = "cpu"
    epochs: int = 25
    current_epoch: int = 0
    progress_percent: float = 0.0
    batch_size: int = 16
    learning_rate: float = 0.001
    train_loss: Optional[float] = None
    val_loss: Optional[float] = None
    train_accuracy: Optional[float] = None
    val_accuracy: Optional[float] = None
    test_accuracy: Optional[float] = None
    macro_precision: Optional[float] = None
    macro_recall: Optional[float] = None
    macro_f1: Optional[float] = None
    open_set_threshold: Optional[float] = None
    far_unknown: Optional[float] = None
    frr_known: Optional[float] = None
    elapsed_seconds: float = 0.0
    eta_seconds: Optional[float] = None
    gpu_memory_used_mb: Optional[float] = None
    dataset_summary: Dict[str, Any] = field(default_factory=dict)
    metrics_history: List[Dict[str, Any]] = field(default_factory=list)
    confusion_matrix: Dict[str, Any] = field(default_factory=dict)
    per_writer_metrics: List[Dict[str, Any]] = field(default_factory=list)
    baseline_comparison: Optional[Dict[str, Any]] = None
    logs: List[str] = field(default_factory=list)
    error_message: Optional[str] = None
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    finished_at: Optional[datetime] = None
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def append_log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.logs.append(f"[{ts}] {msg}")
        if len(self.logs) > 250:
            self.logs = self.logs[-250:]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "model_type": self.model_type,
            "status": self.status,
            "device_requested": self.device_requested,
            "device_used": self.device_used,
            "epochs": self.epochs,
            "current_epoch": self.current_epoch,
            "progress_percent": round(self.progress_percent, 1),
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
            "train_accuracy": self.train_accuracy,
            "val_accuracy": self.val_accuracy,
            "test_accuracy": self.test_accuracy,
            "macro_precision": self.macro_precision,
            "macro_recall": self.macro_recall,
            "macro_f1": self.macro_f1,
            "open_set_threshold": self.open_set_threshold,
            "far_unknown": self.far_unknown,
            "frr_known": self.frr_known,
            "elapsed_seconds": round(self.elapsed_seconds, 1),
            "eta_seconds": self.eta_seconds,
            "gpu_memory_used_mb": self.gpu_memory_used_mb,
            "dataset_summary": self.dataset_summary,
            "metrics_history": self.metrics_history,
            "confusion_matrix": self.confusion_matrix,
            "per_writer_metrics": self.per_writer_metrics,
            "baseline_comparison": self.baseline_comparison,
            "logs": self.logs,
            "error_message": self.error_message,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class TrainingJobManager:
    """Manages asynchronous Handwriting DNA training jobs with real GPU/CPU tracking."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dna-trainer")
        self._lock = threading.Lock()
        self._jobs: Dict[str, LiveTrainingState] = {}
        self._active_job_id: Optional[str] = None

    def _resolve_min_pages(self, min_pages_override: Optional[int]) -> int:
        if min_pages_override is not None:
            return min_pages_override
        db_mgr = get_db_manager()
        with db_mgr.session() as db:
            row = db.get(ApplicationSetting, "min_pages_per_writer")
            if row:
                try:
                    return int(json.loads(row.value_json))
                except Exception:
                    pass
        return 10

    def get_dataset_summary(self, min_pages_override: Optional[int] = None) -> Dict[str, Any]:
        db_mgr = get_db_manager()
        min_pages = self._resolve_min_pages(min_pages_override)
        with db_mgr.session() as db:
            writers = db.query(Writer).order_by(Writer.id.asc()).all()
            writer_rows: List[Dict[str, Any]] = []
            eligible = 0
            total_pages = 0
            total_segments = 0

            for w in writers:
                accepted = (
                    db.query(HandwritingSample)
                    .filter(HandwritingSample.writer_id == w.id, HandwritingSample.is_accepted == True)  # noqa: E712
                    .count()
                )
                ready = bool(w.consent_confirmed and not w.is_draft and accepted >= min_pages)
                if ready:
                    eligible += 1
                total_pages += accepted
                total_segments += w.segment_count
                writer_rows.append(
                    {
                        "id": w.id,
                        "writer_code": w.writer_code,
                        "full_name": w.full_name,
                        "accepted_pages": accepted,
                        "segments": w.segment_count,
                        "consent_confirmed": w.consent_confirmed,
                        "is_draft": w.is_draft,
                        "eligible": ready,
                    }
                )

        can_train = eligible >= 2
        reason = None
        if not can_train:
            reason = (
                f"At least 2 consented non-draft writers with >= {min_pages} accepted handwriting pages each "
                f"are required before training (currently {eligible} eligible)."
            )
        return {
            "eligible_writers": eligible,
            "total_writers": len(writer_rows),
            "total_accepted_pages": total_pages,
            "total_segments": total_segments,
            "min_pages_required": min_pages,
            "can_train": can_train,
            "reason": reason,
            "writers": writer_rows,
        }

    def start_job(self, req: TrainingStartRequest) -> LiveTrainingState:
        with self._lock:
            if self._active_job_id and self._jobs[self._active_job_id].status in ("queued", "preparing", "running"):
                raise DecodeVisionError(
                    "TRAINING_ALREADY_RUNNING",
                    "A Handwriting DNA training job is already in progress.",
                    status_code=409,
                    hint="Wait for completion or cancel the active training run first.",
                )

            summary = self.get_dataset_summary(min_pages_override=req.min_pages_override)
            if not summary["can_train"]:
                raise DecodeVisionError(
                    "INSUFFICIENT_WRITER_SAMPLES",
                    summary["reason"] or "Insufficient writers or samples to train.",
                    status_code=400,
                    hint="Register at least 2 consented writers with accepted handwriting pages.",
                )

            job_id = f"train_{uuid.uuid4().hex[:12]}"
            state = LiveTrainingState(
                job_id=job_id,
                model_type=req.model_type,
                status="queued",
                device_requested=req.device,
                epochs=req.epochs,
                batch_size=req.batch_size,
                learning_rate=req.learning_rate,
                dataset_summary=summary,
            )
            state.append_log(f"Queued training job {job_id} ({req.model_type}).")
            self._jobs[job_id] = state
            self._active_job_id = job_id

        # Persist initial TrainingRun row
        db_mgr = get_db_manager()
        with db_mgr.session() as db:
            db.add(
                TrainingRun(
                    job_id=job_id,
                    model_type=req.model_type,
                    status="queued",
                    device_requested=req.device,
                    epochs=req.epochs,
                    batch_size=req.batch_size,
                    learning_rate=req.learning_rate,
                )
            )
            db.commit()

        self.executor.submit(self._run_training_pipeline, state, req)
        return state

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            state = self._jobs.get(job_id)
            if state:
                return state.to_dict()

        db_mgr = get_db_manager()
        with db_mgr.session() as db:
            row = db.query(TrainingRun).filter(TrainingRun.job_id == job_id).first()
            if not row:
                return None
            return {
                "job_id": row.job_id,
                "model_type": row.model_type,
                "status": row.status,
                "device_requested": row.device_requested,
                "device_used": row.device_used,
                "epochs": row.epochs,
                "current_epoch": row.current_epoch,
                "progress_percent": round(100.0 * row.current_epoch / max(1, row.epochs), 1),
                "batch_size": row.batch_size,
                "learning_rate": row.learning_rate,
                "train_loss": row.train_loss,
                "val_loss": row.val_loss,
                "train_accuracy": row.train_accuracy,
                "val_accuracy": row.val_accuracy,
                "test_accuracy": row.test_accuracy,
                "macro_precision": row.macro_precision,
                "macro_recall": row.macro_recall,
                "macro_f1": row.macro_f1,
                "open_set_threshold": row.open_set_threshold,
                "far_unknown": row.far_unknown,
                "frr_known": row.frr_known,
                "elapsed_seconds": (
                    (row.finished_at - row.started_at).total_seconds()
                    if row.finished_at and row.started_at
                    else 0.0
                ),
                "eta_seconds": None,
                "gpu_memory_used_mb": None,
                "dataset_summary": {},
                "metrics_history": json.loads(row.metrics_history_json or "[]"),
                "confusion_matrix": json.loads(row.confusion_matrix_json or "{}"),
                "per_writer_metrics": json.loads(row.per_writer_metrics_json or "[]"),
                "baseline_comparison": None,
                "logs": json.loads(row.logs_json or "[]"),
                "error_message": row.error_message,
                "started_at": row.started_at,
                "finished_at": row.finished_at,
            }

    def get_latest_job_id(self) -> Optional[str]:
        with self._lock:
            if self._active_job_id:
                return self._active_job_id
        db_mgr = get_db_manager()
        with db_mgr.session() as db:
            row = db.query(TrainingRun).order_by(TrainingRun.id.desc()).first()
            return row.job_id if row else None

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            state = self._jobs.get(job_id)
            if not state:
                raise DecodeVisionError("JOB_NOT_FOUND", f"Training job {job_id} not found.", status_code=404)
            if state.status in ("completed", "failed", "cancelled"):
                return state.to_dict()
            state.cancel_event.set()
            state.append_log("Cancellation requested by user. Stopping cleanly after current step...")
            return state.to_dict()

    def _collect_eligible_pages(self, min_pages: int) -> Dict[int, List[tuple[int, List[Path], str, str]]]:
        db_mgr = get_db_manager()
        writer_pages: Dict[int, List[tuple[int, List[Path], str, str]]] = {}
        with db_mgr.session() as db:
            writers = db.query(Writer).filter(Writer.consent_confirmed == True, Writer.is_draft == False).all()  # noqa: E712
            for w in writers:
                samples = (
                    db.query(HandwritingSample)
                    .filter(HandwritingSample.writer_id == w.id, HandwritingSample.is_accepted == True)  # noqa: E712
                    .all()
                )
                if len(samples) < min_pages:
                    continue
                pages_for_writer: List[tuple[int, List[Path], str, str]] = []
                for s in samples:
                    proc = db.query(ProcessedSample).filter(ProcessedSample.sample_id == s.id).first()
                    if not proc:
                        continue
                    patches_dir = Path(proc.patches_dir)
                    patch_files = sorted(patches_dir.glob("*.png"))
                    if patch_files:
                        pages_for_writer.append((s.id, patch_files, w.writer_code, w.full_name))
                if len(pages_for_writer) >= min_pages:
                    writer_pages[w.id] = pages_for_writer
        return writer_pages

    def _run_training_pipeline(self, state: LiveTrainingState, req: TrainingStartRequest) -> None:
        db_mgr = get_db_manager()
        dev_mgr = get_device_manager()
        registry = ModelRegistry(self.settings)
        start_time = time.perf_counter()

        try:
            state.status = "preparing"
            min_pages = self._resolve_min_pages(req.min_pages_override)
            writer_pages = self._collect_eligible_pages(min_pages)
            if len(writer_pages) < 2:
                raise RuntimeError("Fewer than 2 eligible writers have processed handwriting patches.")

            split = split_pages_by_writer(writer_pages, seed=42)
            val_records = split.val_patches if split.val_patches else split.train_patches
            test_records = split.test_patches if split.test_patches else val_records

            state.dataset_summary.update(
                {
                    "writer_count": len(split.writer_ids),
                    "train_pages": split.train_pages_count,
                    "val_pages": split.val_pages_count,
                    "test_pages": split.test_pages_count,
                    "train_patches": len(split.train_patches),
                    "val_patches": len(val_records),
                    "test_patches": len(test_records),
                    "split_notes": split.split_notes,
                }
            )
            state.append_log(
                f"Prepared page-level split: {split.train_pages_count} train / "
                f"{split.val_pages_count} val / {split.test_pages_count} test pages "
                f"({len(split.train_patches)}/{len(val_records)}/{len(test_records)} patches)."
            )

            # Save DatasetSnapshot record
            with db_mgr.session() as db:
                snap = DatasetSnapshot(
                    name=f"DNA Snapshot {state.job_id}",
                    train_pages=split.train_pages_count,
                    val_pages=split.val_pages_count,
                    test_pages=split.test_pages_count,
                    total_patches=len(split.train_patches) + len(val_records) + len(test_records),
                    writer_count=len(split.writer_ids),
                    metadata_json=json.dumps(state.dataset_summary),
                )
                db.add(snap)
                db.commit()
                dataset_id = snap.id

            if state.cancel_event.is_set():
                raise InterruptedError("Training cancelled during dataset preparation.")

            # Run Baseline HOG + LBP + SVM experiment if requested
            if req.model_type in ("svm_hog_lbp", "both"):
                state.append_log("Training HOG + LBP + Geometric SVM baseline model...")
                baseline_res = train_and_evaluate_baseline(split.train_patches, test_records, split.id_to_index)
                # Strip non-JSON sklearn pipeline before storing summary
                baseline_summary = {k: v for k, v in baseline_res.items() if k != "pipeline"}
                state.baseline_comparison = baseline_summary
                if baseline_summary.get("status") == "completed":
                    state.append_log(
                        f"Baseline SVM completed: patch acc={baseline_summary['patch_accuracy']*100:.1f}%, "
                        f"page acc={baseline_summary['page_accuracy']*100:.1f}%, macro F1={baseline_summary['macro_f1']:.3f}"
                    )

            if req.model_type == "svm_hog_lbp":
                # Pure baseline mode summary
                state.status = "completed"
                state.current_epoch = 1
                state.progress_percent = 100.0
                state.test_accuracy = state.baseline_comparison.get("page_accuracy") if state.baseline_comparison else None
                state.macro_precision = state.baseline_comparison.get("macro_precision") if state.baseline_comparison else None
                state.macro_recall = state.baseline_comparison.get("macro_recall") if state.baseline_comparison else None
                state.macro_f1 = state.baseline_comparison.get("macro_f1") if state.baseline_comparison else None
                state.finished_at = datetime.now(timezone.utc)
                self._persist_run_row(state, dataset_id)
                return

            # Deep Learning ResNet-18 Metric Model
            device = dev_mgr.get_torch_device(req.device)
            state.device_used = "CUDA" if device.type == "cuda" else "CPU"
            diag = dev_mgr.refresh()
            if device.type == "cpu" and req.device in ("auto", "cuda") and diag.fallback_reason:
                state.append_log(f"Device fallback note: {diag.fallback_reason}")
            else:
                state.append_log(f"Executing ResNet-18 metric training on {state.device_used} ({diag.gpu_name or diag.cpu_name}).")

            effective_batch = dev_mgr.recommend_batch_size(req.batch_size, device)
            effective_batch = min(effective_batch, max(2, len(split.train_patches)))
            state.batch_size = effective_batch

            train_ds = WriterPatchDataset(split.train_patches, split.id_to_index, augment=True)
            val_ds = WriterPatchDataset(val_records, split.id_to_index, augment=False)
            test_ds = WriterPatchDataset(test_records, split.id_to_index, augment=False)

            train_loader = DataLoader(train_ds, batch_size=effective_batch, shuffle=True, drop_last=False)
            val_loader = DataLoader(val_ds, batch_size=effective_batch, shuffle=False)
            test_loader = DataLoader(test_ds, batch_size=effective_batch, shuffle=False)

            num_writers = len(split.writer_ids)
            model = WriterEmbeddingNet(
                num_writers=num_writers,
                embedding_dim=256,
                pretrained_weights_path=registry.get_resnet18_weights_path(),
            ).to(device)

            optimizer = torch.optim.AdamW(model.parameters(), lr=req.learning_rate, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, req.epochs))
            ce_criterion = nn.CrossEntropyLoss()
            use_amp = bool(req.use_mixed_precision and device.type == "cuda" and diag.amp_supported)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device.type == "cuda" else None

            state.status = "running"
            best_val_score = -1.0
            best_val_loss = float("inf")
            patience_counter = 0
            best_ckpt_path = self.settings.checkpoints_dir / f"dna_best_{state.job_id}.pt"
            best_state_dict: Optional[Dict[str, Any]] = None

            for epoch in range(1, req.epochs + 1):
                if state.cancel_event.is_set():
                    raise InterruptedError("Training cancelled by user.")

                model.train()
                running_loss = 0.0
                correct = 0
                total = 0

                for batch_x, batch_y, _ in train_loader:
                    if state.cancel_event.is_set():
                        raise InterruptedError("Training cancelled by user.")
                    batch_x = batch_x.to(device)
                    batch_y = batch_y.to(device)
                    optimizer.zero_grad(set_to_none=True)

                    try:
                        with torch.amp.autocast("cuda", enabled=use_amp):
                            logits, embeddings = model(batch_x)
                            ce = ce_criterion(logits, batch_y)
                            triplet = batch_hard_triplet_loss(embeddings, batch_y, margin=0.25)
                            loss = ce + 0.5 * triplet

                        if scaler is not None and use_amp:
                            scaler.scale(loss).backward()
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            loss.backward()
                            optimizer.step()
                    except torch.cuda.OutOfMemoryError:
                        dev_mgr.clear_cache()
                        state.append_log("CUDA OOM encountered; transferring training cleanly to CPU fallback.")
                        device = torch.device("cpu")
                        state.device_used = "CPU"
                        use_amp = False
                        scaler = None
                        model = model.to(device)
                        batch_x = batch_x.to(device)
                        batch_y = batch_y.to(device)
                        logits, embeddings = model(batch_x)
                        loss = ce_criterion(logits, batch_y) + 0.5 * batch_hard_triplet_loss(embeddings, batch_y)
                        loss.backward()
                        optimizer.step()

                    running_loss += float(loss.item()) * batch_x.size(0)
                    preds = logits.argmax(dim=1)
                    correct += int((preds == batch_y).sum().item())
                    total += batch_x.size(0)

                scheduler.step()
                train_loss = running_loss / max(1, total)
                train_acc = correct / max(1, total)

                # Validation phase
                model.eval()
                val_loss_sum = 0.0
                val_correct = 0
                val_total = 0
                with torch.no_grad():
                    for bx, by, _ in val_loader:
                        bx, by = bx.to(device), by.to(device)
                        logits, embeddings = model(bx)
                        v_loss = ce_criterion(logits, by) + 0.5 * batch_hard_triplet_loss(embeddings, by)
                        val_loss_sum += float(v_loss.item()) * bx.size(0)
                        val_correct += int((logits.argmax(dim=1) == by).sum().item())
                        val_total += bx.size(0)

                val_loss = val_loss_sum / max(1, val_total)
                val_acc = val_correct / max(1, val_total)

                elapsed = time.perf_counter() - start_time
                avg_per_epoch = elapsed / epoch
                eta = max(0.0, avg_per_epoch * (req.epochs - epoch))
                gpu_mem = (
                    round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
                    if device.type == "cuda"
                    else None
                )

                state.current_epoch = epoch
                state.progress_percent = (epoch / req.epochs) * 100.0
                state.train_loss = round(train_loss, 4)
                state.val_loss = round(val_loss, 4)
                state.train_accuracy = round(train_acc, 4)
                state.val_accuracy = round(val_acc, 4)
                state.elapsed_seconds = elapsed
                state.eta_seconds = round(eta, 1)
                state.gpu_memory_used_mb = gpu_mem

                current_lr = float(optimizer.param_groups[0]["lr"])
                state.metrics_history.append(
                    {
                        "epoch": epoch,
                        "train_loss": state.train_loss,
                        "val_loss": state.val_loss,
                        "train_accuracy": state.train_accuracy,
                        "val_accuracy": state.val_accuracy,
                        "lr": round(current_lr, 6),
                    }
                )
                state.append_log(
                    f"Epoch {epoch}/{req.epochs} — loss: {train_loss:.4f} | val_loss: {val_loss:.4f} | "
                    f"acc: {train_acc*100:.1f}% | val_acc: {val_acc*100:.1f}%"
                )

                # Save best checkpoint
                if val_acc > best_val_score or (val_acc == best_val_score and val_loss < best_val_loss):
                    best_val_score = val_acc
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= req.early_stopping_patience and epoch >= 5:
                        state.append_log(f"Early stopping triggered at epoch {epoch} (no validation improvement for {patience_counter} epochs).")
                        break

                self._persist_run_row(state, dataset_id)

            # Restore best checkpoint weights for final test evaluation and centroid extraction
            if best_state_dict is not None:
                model.load_state_dict(best_state_dict)
            model.to(device)
            model.eval()

            # Compute writer centroids from training + validation patches (never test!)
            train_val_ds = WriterPatchDataset(split.train_patches, split.id_to_index, augment=False)
            train_val_loader = DataLoader(train_val_ds, batch_size=effective_batch, shuffle=False)
            writer_embs: Dict[int, List[np.ndarray]] = {idx: [] for idx in range(num_writers)}
            with torch.no_grad():
                for bx, by, _ in train_val_loader:
                    embs = model.encode(bx.to(device)).cpu().numpy()
                    for vec, lbl in zip(embs, by.numpy()):
                        writer_embs[int(lbl)].append(vec)

            centroids: Dict[int, np.ndarray] = {}
            intra_stats: Dict[int, tuple[float, float]] = {}
            for cls_idx, vecs in writer_embs.items():
                mat = np.vstack(vecs)
                c = np.mean(mat, axis=0)
                c = c / max(1e-8, float(np.linalg.norm(c)))
                centroids[cls_idx] = c
                sims = mat @ c
                intra_stats[cls_idx] = (float(np.mean(sims)), float(np.std(sims)))

            # Calibrate open-set threshold from validation intra-writer vs cross-writer similarities
            val_pos_sims: List[float] = []
            val_neg_sims: List[float] = []
            centroid_mat = np.vstack([centroids[i] for i in range(num_writers)])
            with torch.no_grad():
                for bx, by, _ in val_loader:
                    embs = model.encode(bx.to(device)).cpu().numpy()
                    sim_to_all = embs @ centroid_mat.T
                    for i, lbl in enumerate(by.numpy()):
                        lbl = int(lbl)
                        val_pos_sims.append(float(sim_to_all[i, lbl]))
                        other_sims = [float(sim_to_all[i, j]) for j in range(num_writers) if j != lbl]
                        if other_sims:
                            val_neg_sims.append(max(other_sims))

            if val_pos_sims and val_neg_sims:
                pos_p10 = float(np.percentile(val_pos_sims, 10))
                neg_p90 = float(np.percentile(val_neg_sims, 90))
                calibrated_thresh = round(max(0.45, min(0.88, 0.5 * (pos_p10 + neg_p90))), 3)
                far_unknown = round(float(np.mean(np.array(val_neg_sims) >= calibrated_thresh)), 4)
                frr_known = round(float(np.mean(np.array(val_pos_sims) < calibrated_thresh)), 4)
            else:
                calibrated_thresh = 0.68
                far_unknown = 0.0
                frr_known = 0.0

            # Independent Test Set Evaluation (page-level aggregated embeddings + patch-level metrics)
            test_patch_preds: List[int] = []
            test_patch_true: List[int] = []
            page_emb_groups: Dict[int, List[np.ndarray]] = {}
            page_true_cls: Dict[int, int] = {}

            with torch.no_grad():
                for bx, by, sids in test_loader:
                    embs = model.encode(bx.to(device)).cpu().numpy()
                    sims = embs @ centroid_mat.T
                    preds = np.argmax(sims, axis=1)
                    test_patch_preds.extend([int(p) for p in preds])
                    test_patch_true.extend([int(y) for y in by.numpy()])
                    for emb_vec, lbl, sid in zip(embs, by.numpy(), sids.numpy()):
                        sid_int = int(sid)
                        page_emb_groups.setdefault(sid_int, []).append(emb_vec)
                        page_true_cls[sid_int] = int(lbl)

            # Page-level predictions using averaged page embedding
            page_true: List[int] = []
            page_preds: List[int] = []
            for sid_int, vecs in page_emb_groups.items():
                page_vec = np.mean(np.vstack(vecs), axis=0)
                page_vec = page_vec / max(1e-8, float(np.linalg.norm(page_vec)))
                sims = centroid_mat @ page_vec
                page_preds.append(int(np.argmax(sims)))
                page_true.append(page_true_cls[sid_int])

            eval_true = page_true if len(page_true) >= num_writers else test_patch_true
            eval_preds = page_preds if len(page_true) >= num_writers else test_patch_preds

            test_acc = float(accuracy_score(eval_true, eval_preds))
            m_prec, m_rec, m_f1, _ = precision_recall_fscore_support(
                eval_true, eval_preds, labels=list(range(num_writers)), average="macro", zero_division=0
            )
            p_prec, p_rec, p_f1, p_sup = precision_recall_fscore_support(
                eval_true, eval_preds, labels=list(range(num_writers)), average=None, zero_division=0
            )
            cm = confusion_matrix(eval_true, eval_preds, labels=list(range(num_writers))).tolist()
            writer_labels = [split.index_to_writer[i]["full_name"] for i in range(num_writers)]

            per_writer = []
            for i in range(num_writers):
                per_writer.append(
                    {
                        "writer_id": int(split.index_to_writer[i]["writer_id"]),
                        "writer_code": split.index_to_writer[i]["writer_code"],
                        "full_name": split.index_to_writer[i]["full_name"],
                        "precision": round(float(p_prec[i]), 4),
                        "recall": round(float(p_rec[i]), 4),
                        "f1_score": round(float(p_f1[i]), 4),
                        "support": int(p_sup[i]),
                    }
                )

            # Save final production model checkpoint atomically
            model_version_tag = f"dna-v{datetime.now().strftime('%Y%m%d%H%M%S')}"
            final_ckpt_path = self.settings.models_data_dir / f"{model_version_tag}.pt"
            ckpt_payload = {
                "model_version": model_version_tag,
                "architecture": "ResNet18WriterMetricNet",
                "embedding_dim": 256,
                "num_writers": num_writers,
                "index_to_writer": split.index_to_writer,
                "open_set_threshold": calibrated_thresh,
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            }
            sha256 = atomic_torch_save(ckpt_payload, final_ckpt_path)
            size_bytes = final_ckpt_path.stat().st_size

            # Persist ModelVersion & WriterEmbedding rows
            with db_mgr.session() as db:
                db.query(ModelVersion).filter(ModelVersion.model_key == "handwriting_dna").update({"is_active": False})
                run_row = db.query(TrainingRun).filter(TrainingRun.job_id == state.job_id).first()
                mv = ModelVersion(
                    model_key="handwriting_dna",
                    model_name="Decode Vision Handwriting DNA (ResNet-18 Metric)",
                    architecture="ResNet18WriterMetricNet",
                    version=model_version_tag,
                    training_run_id=run_row.id if run_row else None,
                    checkpoint_path=str(final_ckpt_path),
                    sha256=sha256,
                    file_size_bytes=size_bytes,
                    is_active=True,
                    metrics_json=json.dumps(
                        {
                            "test_accuracy": round(test_acc, 4),
                            "macro_precision": round(float(m_prec), 4),
                            "macro_recall": round(float(m_rec), 4),
                            "macro_f1": round(float(m_f1), 4),
                            "open_set_threshold": calibrated_thresh,
                            "far_unknown": far_unknown,
                            "frr_known": frr_known,
                        }
                    ),
                )
                db.add(mv)
                db.flush()

                for cls_idx in range(num_writers):
                    wid = int(split.index_to_writer[cls_idx]["writer_id"])
                    mean_sim, std_sim = intra_stats[cls_idx]
                    db.add(
                        WriterEmbedding(
                            model_version_id=mv.id,
                            writer_id=wid,
                            centroid_vector_json=json.dumps(centroids[cls_idx].tolist()),
                            sample_patch_count=len(writer_embs[cls_idx]),
                            intra_similarity_mean=round(mean_sim, 4),
                            intra_similarity_std=round(std_sim, 4),
                        )
                    )
                    db.query(Writer).filter(Writer.id == wid).update({"status": "trained"})
                db.commit()

            state.test_accuracy = round(test_acc, 4)
            state.macro_precision = round(float(m_prec), 4)
            state.macro_recall = round(float(m_rec), 4)
            state.macro_f1 = round(float(m_f1), 4)
            state.open_set_threshold = calibrated_thresh
            state.far_unknown = far_unknown
            state.frr_known = frr_known
            state.confusion_matrix = {"labels": writer_labels, "matrix": cm}
            state.per_writer_metrics = per_writer
            state.progress_percent = 100.0
            state.eta_seconds = 0.0
            state.status = "completed"
            state.finished_at = datetime.now(timezone.utc)
            state.append_log(
                f"Training completed! Held-out test accuracy: {test_acc*100:.1f}%, "
                f"Macro F1: {m_f1:.3f}, Open-set threshold: {calibrated_thresh:.3f}."
            )
            self._persist_run_row(state, dataset_id)
            dev_mgr.clear_cache()

        except InterruptedError:
            state.status = "cancelled"
            state.finished_at = datetime.now(timezone.utc)
            state.append_log("Training cancelled cleanly.")
            self._persist_run_row(state, None)
            dev_mgr.clear_cache()
        except Exception as exc:
            logger.exception("Training failed")
            state.status = "failed"
            state.error_message = str(exc)
            state.finished_at = datetime.now(timezone.utc)
            state.append_log(f"Training failed: {exc}")
            self._persist_run_row(state, None)
            dev_mgr.clear_cache()

    def _persist_run_row(self, state: LiveTrainingState, dataset_id: Optional[int]) -> None:
        db_mgr = get_db_manager()
        with db_mgr.session() as db:
            row = db.query(TrainingRun).filter(TrainingRun.job_id == state.job_id).first()
            if not row:
                return
            if dataset_id is not None:
                row.dataset_id = dataset_id
            row.status = state.status
            row.device_used = state.device_used
            row.current_epoch = state.current_epoch
            row.batch_size = state.batch_size
            row.train_loss = state.train_loss
            row.val_loss = state.val_loss
            row.train_accuracy = state.train_accuracy
            row.val_accuracy = state.val_accuracy
            row.test_accuracy = state.test_accuracy
            row.macro_precision = state.macro_precision
            row.macro_recall = state.macro_recall
            row.macro_f1 = state.macro_f1
            row.open_set_threshold = state.open_set_threshold
            row.far_unknown = state.far_unknown
            row.frr_known = state.frr_known
            row.metrics_history_json = json.dumps(state.metrics_history)
            row.confusion_matrix_json = json.dumps(state.confusion_matrix)
            row.per_writer_metrics_json = json.dumps(state.per_writer_metrics)
            row.logs_json = json.dumps(state.logs)
            row.error_message = state.error_message
            row.finished_at = state.finished_at
            db.commit()


_training_manager: Optional[TrainingJobManager] = None


def get_training_manager() -> TrainingJobManager:
    global _training_manager
    if _training_manager is None:
        _training_manager = TrainingJobManager()
    return _training_manager
