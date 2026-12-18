"""Reproducible Handwriting DNA experimental comparison (Baseline HOG+LBP+SVM vs ResNet-18 Metric)."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.core.config import get_settings
from app.database.engine import reset_db_manager_for_tests
from app.ml.writer_identification.trainer import TrainingJobManager
from app.schemas.training import TrainingStartRequest
from app.schemas.writers import WriterCreate
from app.services.writer_service import WriterService
from tests.conftest import make_handwriting_page_png


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="dna_benchmark_"))
    import os
    os.environ["DECODE_VISION_DATA_DIR"] = str(tmp)
    get_settings.cache_clear()
    settings = get_settings()
    db_mgr = reset_db_manager_for_tests(settings)
    ws = WriterService(settings)

    with db_mgr.session() as db:
        for name, style, seed_base in [
            ("Benchmark Profile A", "A", 100),
            ("Benchmark Profile B", "B", 200),
            ("Benchmark Profile C", "C", 300),
        ]:
            w = ws.create_writer(
                db,
                WriterCreate(full_name=name, age=22, consent_confirmed=True, is_draft=False),
            )
            files = [(f"page_{i:02d}.png", make_handwriting_page_png(style, seed=seed_base + i)) for i in range(10)]
            ws.add_samples(db, w.id, files)

    tm = TrainingJobManager(settings)
    job = tm.start_job(
        TrainingStartRequest(
            model_type="both",
            epochs=10,
            batch_size=16,
            learning_rate=0.001,
            device="auto",
            min_pages_override=10,
        )
    )
    while True:
        st = tm.get_job(job.job_id)
        if st and st["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.5)

    out_path = REPO_ROOT / "research" / "evaluation" / "handwriting_dna_fixture_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Remove full raw logs to keep evaluation summary crisp
    summary = {k: v for k, v in st.items() if k != "logs"}
    out_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"Benchmark saved to {out_path} | Status={st['status']} | Test Acc={st.get('test_accuracy')}")


if __name__ == "__main__":
    main()
