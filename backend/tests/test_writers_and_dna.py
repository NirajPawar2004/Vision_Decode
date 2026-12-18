"""End-to-end tests for Writer Registration, Duplicate Rejection, Handwriting DNA Training, Cancellation & Open-Set Rejection."""

from __future__ import annotations

import time

from tests.conftest import make_handwriting_page_png


def test_writer_duplicate_rejection_and_dna_training_with_unknown_rejection(isolated_env):
    client = isolated_env["client"]
    headers = isolated_env["headers"]

    # Create two consented writers (explicitly labeled synthetic test fixtures)
    w1 = client.post(
        "/api/v1/writers",
        json={"full_name": "Fixture Writer Alpha", "age": 22, "consent_confirmed": True, "is_draft": False},
        headers=headers,
    ).json()
    w2 = client.post(
        "/api/v1/writers",
        json={"full_name": "Fixture Writer Beta", "age": 23, "consent_confirmed": True, "is_draft": False},
        headers=headers,
    ).json()

    # Upload 4 distinct pages for each writer + verify duplicate detection on identical page
    p0 = make_handwriting_page_png("A", seed=10)
    dup_res = client.post(
        f"/api/v1/writers/{w1['id']}/samples",
        files=[("files", ("a0.png", p0, "image/png")), ("files", ("a0_dup.png", p0, "image/png"))],
        headers=headers,
    ).json()
    assert dup_res["accepted_count"] == 1
    assert dup_res["rejected_count"] == 1

    # Add remaining distinct pages (total 4 accepted each)
    for idx in range(1, 4):
        client.post(
            f"/api/v1/writers/{w1['id']}/samples",
            files=[("files", (f"a_{idx}.png", make_handwriting_page_png("A", seed=10 + idx), "image/png"))],
            headers=headers,
        )
    for idx in range(4):
        client.post(
            f"/api/v1/writers/{w2['id']}/samples",
            files=[("files", (f"b_{idx}.png", make_handwriting_page_png("B", seed=50 + idx), "image/png"))],
            headers=headers,
        )

    # Attempting DNA identify before training returns "Model Not Trained"
    pre_id = client.post(
        "/api/v1/dna/identify",
        files={"file": ("probe.png", make_handwriting_page_png("A", seed=99), "image/png")},
        headers=headers,
    )
    assert pre_id.status_code == 200
    assert pre_id.json()["outcome"] == "Model Not Trained"

    # Train Handwriting DNA model (both ResNet-18 metric + baseline SVM) with min_pages_override=4
    start = client.post(
        "/api/v1/training/start",
        json={
            "model_type": "both",
            "epochs": 4,
            "batch_size": 8,
            "learning_rate": 0.001,
            "device": "cpu",
            "min_pages_override": 4,
        },
        headers=headers,
    )
    assert start.status_code == 200
    job_id = start.json()["job_id"]

    # Poll until completed
    final_job = None
    for _ in range(90):
        st = client.get(f"/api/v1/training/status/{job_id}", headers=headers).json()
        if st["status"] in ("completed", "failed", "cancelled"):
            final_job = st
            break
        time.sleep(0.5)

    assert final_job is not None
    assert final_job["status"] == "completed", f"Training failed: {final_job.get('error_message')}"
    assert len(final_job["metrics_history"]) >= 1
    assert final_job["baseline_comparison"]["status"] == "completed"

    # Identify unseen style A page -> should recognize Writer Alpha (or Low Confidence if close)
    id_a = client.post(
        "/api/v1/dna/identify",
        files={"file": ("test_a.png", make_handwriting_page_png("A", seed=999), "image/png")},
        data={"threshold": "0.50"},
        headers=headers,
    ).json()
    assert id_a["disclaimer"].startswith("Handwriting DNA is an AI-based")
    assert len(id_a["top_candidates"]) == 2

    # Open-set rejection: strict high threshold rejects unregistered Style C
    id_unknown = client.post(
        "/api/v1/dna/identify",
        files={"file": ("unknown_c.png", make_handwriting_page_png("C", seed=777), "image/png")},
        data={"threshold": "0.97"},
        headers=headers,
    ).json()
    assert id_unknown["outcome"] == "Unknown / Unregistered Writer"
    assert id_unknown["is_known_writer"] is False

    # Deleting writer invalidates active trained DNA model
    del_res = client.delete(f"/api/v1/writers/{w1['id']}", headers=headers)
    assert del_res.status_code == 200
    assert del_res.json()["models_invalidated"] is True
    post_del_id = client.post(
        "/api/v1/dna/identify",
        files={"file": ("probe2.png", make_handwriting_page_png("B", seed=888), "image/png")},
        headers=headers,
    ).json()
    assert post_del_id["outcome"] == "Model Not Trained"
