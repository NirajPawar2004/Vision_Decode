"""Tests for upload validation, CV preprocessing, quality analyzer, and Toolkit Labs."""

from __future__ import annotations

import numpy as np
import cv2

from tests.conftest import make_handwriting_page_png


def test_upload_validation_rejects_spoofed_extension_and_empty_file(isolated_env):
    client = isolated_env["client"]
    headers = isolated_env["headers"]

    # Create writer first
    w = client.post(
        "/api/v1/writers",
        json={"full_name": "Validation Tester", "consent_confirmed": True, "is_draft": False},
        headers=headers,
    ).json()

    # Empty upload
    r_empty = client.post(
        f"/api/v1/writers/{w['id']}/samples",
        files=[("files", ("empty.png", b"", "image/png"))],
        headers=headers,
    )
    assert r_empty.status_code == 400
    assert r_empty.json()["error"]["code"] == "EMPTY_UPLOAD"

    # Spoofed text masquerading as PNG
    r_fake = client.post(
        f"/api/v1/writers/{w['id']}/samples",
        files=[("files", ("malware.png", b"#!/bin/sh\necho fake\n", "image/png"))],
        headers=headers,
    )
    assert r_fake.status_code == 400
    assert r_fake.json()["error"]["code"] == "UNSUPPORTED_FILE_FORMAT"


def test_toolkit_labs_cv_endpoints(isolated_env):
    client = isolated_env["client"]
    headers = isolated_env["headers"]
    img_bytes = make_handwriting_page_png(style="A", seed=1)

    # Studio operation
    studio = client.post(
        "/api/v1/toolkit/preprocess",
        files={"file": ("page.png", img_bytes, "image/png")},
        data={"operation": "clahe", "params_json": "{}"},
        headers=headers,
    )
    assert studio.status_code == 200
    assert studio.json()["processed_base64"].startswith("data:image/png;base64,")

    # Segmentation
    seg = client.post(
        "/api/v1/toolkit/segment",
        files={"file": ("page.png", img_bytes, "image/png")},
        data={"mode": "line"},
        headers=headers,
    )
    assert seg.status_code == 200
    assert seg.json()["count"] >= 3

    # Feature Extraction + CSV export
    feat = client.post(
        "/api/v1/toolkit/features",
        files={"file": ("page.png", img_bytes, "image/png")},
        headers=headers,
    )
    assert feat.status_code == 200
    f_body = feat.json()
    assert f_body["metrics"]["total_feature_dimensions"] > 100
    exp = client.post(
        "/api/v1/toolkit/features/export?fmt=csv",
        json={"metrics": f_body["metrics"], "full_feature_vector": f_body["full_feature_vector"]},
        headers=headers,
    )
    assert exp.status_code == 200
    assert b"feature_vector" in exp.content

    # Edge detection (Prewitt)
    edges = client.post(
        "/api/v1/toolkit/edges",
        files={"file": ("page.png", img_bytes, "image/png")},
        data={"method": "prewitt", "params_json": "{}"},
        headers=headers,
    )
    assert edges.status_code == 200

    # Document scanner
    scan = client.post(
        "/api/v1/toolkit/scan",
        files={"file": ("page.png", img_bytes, "image/png")},
        data={"enhance": "true", "shadow_removal": "true"},
        headers=headers,
    )
    assert scan.status_code == 200
    assert len(scan.json()["detected_corners"]) == 4

    # Quality analyzer (blank image vs valid page)
    blank = np.full((300, 300, 3), 255, dtype=np.uint8)
    _, blank_buf = cv2.imencode(".png", blank)
    q_blank = client.post(
        "/api/v1/toolkit/quality",
        files={"file": ("blank.png", blank_buf.tobytes(), "image/png")},
        headers=headers,
    )
    assert q_blank.status_code == 200
    assert q_blank.json()["suitability"] == "Rejected"

    q_good = client.post(
        "/api/v1/toolkit/quality",
        files={"file": ("page.png", img_bytes, "image/png")},
        headers=headers,
    )
    assert q_good.status_code == 200
    assert q_good.json()["quality_score"] > 50

    # Printed OCR endpoint
    ocr = client.post(
        "/api/v1/toolkit/ocr",
        files={"file": ("page.png", img_bytes, "image/png")},
        headers=headers,
    )
    assert ocr.status_code == 200
