"""Baseline writer identification model: HOG + LBP + Geometric Features + Scaled RBF SVM."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from app.computer_vision.features import extract_patch_descriptor
from app.computer_vision.io_utils import load_bgr_image
from app.ml.writer_identification.dataset import PatchRecord


def _extract_matrix(records: List[PatchRecord], id_to_index: Dict[int, int]) -> tuple[np.ndarray, np.ndarray]:
    features: List[np.ndarray] = []
    labels: List[int] = []
    for rec in records:
        img = load_bgr_image(rec.patch_path)
        vec = extract_patch_descriptor(img)
        features.append(vec)
        labels.append(id_to_index[rec.writer_id])
    return np.vstack(features), np.array(labels, dtype=np.int64)


def train_and_evaluate_baseline(
    train_records: List[PatchRecord],
    eval_records: List[PatchRecord],
    id_to_index: Dict[int, int],
) -> Dict[str, Any]:
    """Train HOG+LBP+Geometric SVM baseline and evaluate on held-out split."""
    if not train_records or not eval_records:
        return {
            "model_name": "HOG + LBP + Geometric SVM",
            "status": "skipped",
            "reason": "Insufficient split records for baseline evaluation.",
        }

    X_train, y_train = _extract_matrix(train_records, id_to_index)
    X_eval, y_eval = _extract_matrix(eval_records, id_to_index)

    if len(np.unique(y_train)) < 2:
        return {
            "model_name": "HOG + LBP + Geometric SVM",
            "status": "skipped",
            "reason": "Need at least 2 distinct writer classes in training split.",
        }

    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="rbf", C=2.0, gamma="scale", probability=True, class_weight="balanced", random_state=42)),
        ]
    )
    clf.fit(X_train, y_train)
    preds = clf.predict(X_eval)

    acc = float(accuracy_score(y_eval, preds))
    prec, rec, f1, _ = precision_recall_fscore_support(y_eval, preds, average="macro", zero_division=0)

    # Also compute page-level majority/mean-probability voting accuracy
    page_groups: Dict[int, List[int]] = {}
    page_true: Dict[int, int] = {}
    probs = clf.predict_proba(X_eval)
    for idx, rec_item in enumerate(eval_records):
        page_groups.setdefault(rec_item.sample_id, []).append(idx)
        page_true[rec_item.sample_id] = int(y_eval[idx])

    page_correct = 0
    for sid, idxs in page_groups.items():
        mean_prob = np.mean(probs[idxs], axis=0)
        pred_cls = int(np.argmax(mean_prob))
        if pred_cls == page_true[sid]:
            page_correct += 1
    page_acc = float(page_correct / max(1, len(page_groups)))

    return {
        "model_name": "HOG + LBP + Geometric SVM (Baseline)",
        "status": "completed",
        "feature_dimensions": int(X_train.shape[1]),
        "train_patches": int(len(train_records)),
        "eval_patches": int(len(eval_records)),
        "eval_pages": int(len(page_groups)),
        "patch_accuracy": round(acc, 4),
        "page_accuracy": round(page_acc, 4),
        "macro_precision": round(float(prec), 4),
        "macro_recall": round(float(rec), 4),
        "macro_f1": round(float(f1), 4),
        "pipeline": clf,
    }
