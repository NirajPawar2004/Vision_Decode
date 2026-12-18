"""Handwriting DNA writer identification and open-set unknown writer rejection."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from app.computer_vision.io_utils import encode_png_base64
from app.computer_vision.preprocessing import run_handwriting_preprocessing
from app.core.config import get_settings
from app.core.device import get_device_manager
from app.database.engine import get_db_manager
from app.database.models import ApplicationSetting, ModelVersion, Writer, WriterEmbedding
from app.ml.model_registry import safe_torch_load
from app.ml.writer_identification.dataset import patch_array_to_tensor
from app.ml.writer_identification.deep_model import WriterEmbeddingNet
from app.schemas.dna import DNAIdentifyResponse, WriterCandidate

DNA_DISCLAIMER = (
    "Handwriting DNA is an AI-based writer identification and similarity analysis system. "
    "Results are probabilistic model estimates and are not biological DNA analysis or forensic proof of authorship."
)


class DNAInferenceService:
    """Identifies likely registered writer or rejects unknown/unregistered handwriting."""

    def identify(
        self,
        image: np.ndarray,
        *,
        device_override: Optional[str] = None,
        threshold_override: Optional[float] = None,
    ) -> DNAIdentifyResponse:
        start = time.perf_counter()
        dev_mgr = get_device_manager()
        device = dev_mgr.get_torch_device(device_override)
        exec_device = "CUDA" if device.type == "cuda" else "CPU"

        if image is None or image.size == 0:
            return DNAIdentifyResponse(
                outcome="Invalid Input",
                is_known_writer=False,
                most_likely_writer=None,
                top_candidates=[],
                open_set_threshold=0.68,
                best_similarity=0.0,
                score_label="Cosine Similarity",
                model_version="none",
                execution_device=exec_device,
                processing_time_ms=round((time.perf_counter() - start) * 1000.0, 2),
                input_quality={"suitability": "Rejected", "issues": ["Empty image input."]},
                handwriting_characteristics={},
                original_preview_base64="",
                processed_preview_base64="",
                disclaimer=DNA_DISCLAIMER,
            )

        orig_b64 = encode_png_base64(image, max_width=900)
        prep = run_handwriting_preprocessing(image, patch_size=128, strict_handwriting=True)
        proc_b64 = encode_png_base64(prep.cropped_page, max_width=900)

        quality_dict = {
            "width": prep.quality.width,
            "height": prep.quality.height,
            "quality_score": prep.quality.quality_score,
            "suitability": prep.quality.suitability,
            "blur_laplacian_var": prep.quality.blur_laplacian_var,
            "foreground_coverage": prep.quality.foreground_coverage,
            "issues": prep.quality.issues,
        }

        if not prep.quality.is_acceptable or len(prep.patches) < 1:
            outcome = "Invalid Input" if prep.quality.suitability == "Rejected" and prep.quality.width < 160 else "Insufficient Handwriting"
            return DNAIdentifyResponse(
                outcome=outcome,
                is_known_writer=False,
                most_likely_writer=None,
                top_candidates=[],
                open_set_threshold=0.68,
                best_similarity=0.0,
                score_label="Cosine Similarity",
                model_version="none",
                execution_device=exec_device,
                processing_time_ms=round((time.perf_counter() - start) * 1000.0, 2),
                input_quality=quality_dict,
                handwriting_characteristics=prep.metrics,
                original_preview_base64=orig_b64,
                processed_preview_base64=proc_b64,
                disclaimer=DNA_DISCLAIMER,
            )

        # Look up active trained Handwriting DNA model and writer embeddings
        db_mgr = get_db_manager()
        with db_mgr.session() as db:
            mv = (
                db.query(ModelVersion)
                .filter(ModelVersion.model_key == "handwriting_dna", ModelVersion.is_active == True)  # noqa: E712
                .order_by(ModelVersion.id.desc())
                .first()
            )
            if not mv or not Path(mv.checkpoint_path).exists():
                return DNAIdentifyResponse(
                    outcome="Model Not Trained",
                    is_known_writer=False,
                    most_likely_writer=None,
                    top_candidates=[],
                    open_set_threshold=0.68,
                    best_similarity=0.0,
                    score_label="Cosine Similarity",
                    model_version="Not Trained",
                    execution_device=exec_device,
                    processing_time_ms=round((time.perf_counter() - start) * 1000.0, 2),
                    input_quality=quality_dict,
                    handwriting_characteristics=prep.metrics,
                    original_preview_base64=orig_b64,
                    processed_preview_base64=proc_b64,
                    disclaimer=DNA_DISCLAIMER,
                )

            emb_rows = db.query(WriterEmbedding).filter(WriterEmbedding.model_version_id == mv.id).all()
            if not emb_rows:
                return DNAIdentifyResponse(
                    outcome="Model Not Trained",
                    is_known_writer=False,
                    most_likely_writer=None,
                    top_candidates=[],
                    open_set_threshold=0.68,
                    best_similarity=0.0,
                    score_label="Cosine Similarity",
                    model_version="Not Trained",
                    execution_device=exec_device,
                    processing_time_ms=round((time.perf_counter() - start) * 1000.0, 2),
                    input_quality=quality_dict,
                    handwriting_characteristics=prep.metrics,
                    original_preview_base64=orig_b64,
                    processed_preview_base64=proc_b64,
                    disclaimer=DNA_DISCLAIMER,
                )

            writers_meta = {}
            centroid_vectors = []
            writer_ids_order = []
            for er in emb_rows:
                w = db.get(Writer, er.writer_id)
                if not w:
                    continue
                writer_ids_order.append(w.id)
                writers_meta[w.id] = {
                    "writer_id": w.id,
                    "writer_code": w.writer_code,
                    "full_name": w.full_name,
                    "photo_url": f"/api/v1/writers/{w.id}/photo" if w.photo_path else None,
                    "intra_mean": er.intra_similarity_mean,
                }
                vec = np.array(json.loads(er.centroid_vector_json), dtype=np.float32)
                vec = vec / max(1e-8, float(np.linalg.norm(vec)))
                centroid_vectors.append(vec)

            setting_thresh = db.get(ApplicationSetting, "open_set_threshold")
            configured_thresh = json.loads(setting_thresh.value_json) if setting_thresh else 0.68
            mv_metrics = json.loads(mv.metrics_json or "{}")
            model_thresh = float(mv_metrics.get("open_set_threshold", configured_thresh))
            open_set_threshold = float(threshold_override if threshold_override is not None else model_thresh)
            model_version = mv.version
            ckpt_path = Path(mv.checkpoint_path)

        ckpt = safe_torch_load(ckpt_path, map_location="cpu")
        num_writers_ckpt = int(ckpt.get("num_writers", len(writer_ids_order)))
        net = WriterEmbeddingNet(num_writers=num_writers_ckpt, embedding_dim=int(ckpt.get("embedding_dim", 256)))
        net.load_state_dict(ckpt["model_state_dict"])
        net.to(device)
        net.eval()

        # Encode all patches of unknown page and compute mean L2-normalized embedding
        patch_tensors = torch.stack([patch_array_to_tensor(p) for p in prep.patches]).to(device)
        with torch.no_grad():
            patch_embs = net.encode(patch_tensors).cpu().numpy()

        page_emb = np.mean(patch_embs, axis=0)
        page_emb = page_emb / max(1e-8, float(np.linalg.norm(page_emb)))

        centroid_mat = np.vstack(centroid_vectors)
        raw_sims = centroid_mat @ page_emb  # [-1, 1] cosine similarities

        # Temperature-scaled softmax across registered writers ONLY for relative candidate comparison
        scaled = (raw_sims * 8.0) - np.max(raw_sims * 8.0)
        exp_s = np.exp(scaled)
        rel_scores = exp_s / np.sum(exp_s)

        ranked_indices = np.argsort(raw_sims)[::-1]
        candidates: List[WriterCandidate] = []
        for idx in ranked_indices[:3]:
            wid = writer_ids_order[int(idx)]
            meta = writers_meta[wid]
            candidates.append(
                WriterCandidate(
                    writer_id=wid,
                    writer_code=meta["writer_code"],
                    full_name=meta["full_name"],
                    photo_url=meta["photo_url"],
                    cosine_similarity=round(float(raw_sims[int(idx)]), 4),
                    relative_score_percent=round(float(rel_scores[int(idx)] * 100.0), 1),
                    score_type="cosine_similarity (open-set) & relative_candidate_share",
                )
            )

        best_sim = float(raw_sims[int(ranked_indices[0])])
        second_sim = float(raw_sims[int(ranked_indices[1])]) if len(ranked_indices) > 1 else -1.0
        margin = best_sim - second_sim

        if best_sim < open_set_threshold:
            outcome = "Unknown / Unregistered Writer"
            is_known = False
            likely_writer = None
        elif best_sim < min(0.95, open_set_threshold + 0.06) or (len(ranked_indices) > 1 and margin < 0.03):
            outcome = "Low Confidence Match"
            is_known = True
            likely_writer = candidates[0]
        else:
            outcome = "Likely Registered Writer"
            is_known = True
            likely_writer = candidates[0]

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return DNAIdentifyResponse(
            outcome=outcome,
            is_known_writer=is_known,
            most_likely_writer=likely_writer,
            top_candidates=candidates,
            open_set_threshold=round(open_set_threshold, 3),
            best_similarity=round(best_sim, 4),
            score_label="Cosine Similarity to Enrolled Writer Centroid (relative candidate share shown alongside)",
            model_version=model_version,
            execution_device=exec_device,
            processing_time_ms=round(elapsed_ms, 2),
            input_quality=quality_dict,
            handwriting_characteristics=prep.metrics,
            original_preview_base64=orig_b64,
            processed_preview_base64=proc_b64,
            disclaimer=DNA_DISCLAIMER,
        )


_dna_service: Optional[DNAInferenceService] = None


def get_dna_service() -> DNAInferenceService:
    global _dna_service
    if _dna_service is None:
        _dna_service = DNAInferenceService()
    return _dna_service
