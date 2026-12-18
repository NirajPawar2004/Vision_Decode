"""Additional tests covering PDF uploads, Character/TrOCR inference, Training cancellation, and path safety."""

from __future__ import annotations

import io
import time
from pathlib import Path

from PIL import Image, ImageDraw
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas as pdf_canvas

from app.core.exceptions import DecodeVisionError
from app.security.validation import safe_resolve_under
from tests.conftest import make_handwriting_page_png


def make_handwriting_pdf(pages: int = 2) -> bytes:
    buf = io.BytesIO()
    c = pdf_canvas.Canvas(buf, pagesize=(640, 480))
    for i in range(pages):
        png_bytes = make_handwriting_page_png("A" if i % 2 == 0 else "B", seed=200 + i)
        img = Image.open(io.BytesIO(png_bytes))
        c.drawImage(ImageReader(img), 0, 0, width=640, height=480)
        c.showPage()
    c.save()
    return buf.getvalue()


def test_path_traversal_guard(tmp_path: Path):
    base = tmp_path / "safe"
    base.mkdir()
    ok = safe_resolve_under(base, "sub/file.png")
    assert base in ok.parents
    try:
        safe_resolve_under(base, "../../etc/passwd")
        assert False, "Expected path traversal error"
    except DecodeVisionError as exc:
        assert exc.code == "PATH_TRAVERSAL_BLOCKED"


def test_pdf_sample_upload_and_character_and_trocr_recognition(isolated_env):
    client = isolated_env["client"]
    headers = isolated_env["headers"]

    # PDF upload into Writer Registration
    w = client.post(
        "/api/v1/writers",
        json={"full_name": "PDF Sample Writer", "consent_confirmed": True, "is_draft": False},
        headers=headers,
    ).json()
    pdf_bytes = make_handwriting_pdf(pages=2)
    up = client.post(
        f"/api/v1/writers/{w['id']}/samples",
        files=[("files", ("multi_page.pdf", pdf_bytes, "application/pdf"))],
        headers=headers,
    )
    assert up.status_code == 200
    assert up.json()["uploaded_count"] == 2
    assert up.json()["accepted_count"] == 2

    # Character Recognition (draw bold 'A')
    pil_char = Image.new("RGB", (200, 200), (9, 13, 22))
    d = ImageDraw.Draw(pil_char)
    d.line([(100, 35), (50, 165)], fill=(248, 250, 252), width=16)
    d.line([(100, 35), (150, 165)], fill=(248, 250, 252), width=16)
    d.line([(70, 115), (130, 115)], fill=(248, 250, 252), width=16)
    cbuf = io.BytesIO()
    pil_char.save(cbuf, format="PNG")
    c_res = client.post(
        "/api/v1/recognition/character",
        files={"file": ("char_A.png", cbuf.getvalue(), "image/png")},
        headers=headers,
    )
    assert c_res.status_code == 200
    assert len(c_res.json()["top_predictions"]) == 5

    # TrOCR Text Recognition
    pil_text = Image.new("RGB", (360, 90), (255, 255, 255))
    td = ImageDraw.Draw(pil_text)
    td.text((24, 24), "decode", fill=(10, 10, 10))
    tbuf = io.BytesIO()
    pil_text.save(tbuf, format="PNG")
    t_res = client.post(
        "/api/v1/recognition/text",
        files={"file": ("word.png", tbuf.getvalue(), "image/png")},
        headers=headers,
    )
    assert t_res.status_code == 200
    assert t_res.json()["line_count"] >= 1


def test_training_cancellation(isolated_env):
    client = isolated_env["client"]
    headers = isolated_env["headers"]

    w1 = client.post(
        "/api/v1/writers",
        json={"full_name": "Cancel Alpha", "consent_confirmed": True, "is_draft": False},
        headers=headers,
    ).json()
    w2 = client.post(
        "/api/v1/writers",
        json={"full_name": "Cancel Beta", "consent_confirmed": True, "is_draft": False},
        headers=headers,
    ).json()

    for idx in range(3):
        client.post(
            f"/api/v1/writers/{w1['id']}/samples",
            files=[("files", (f"ca_{idx}.png", make_handwriting_page_png("A", seed=30 + idx), "image/png"))],
            headers=headers,
        )
        client.post(
            f"/api/v1/writers/{w2['id']}/samples",
            files=[("files", (f"cb_{idx}.png", make_handwriting_page_png("B", seed=70 + idx), "image/png"))],
            headers=headers,
        )

    start = client.post(
        "/api/v1/training/start",
        json={
            "model_type": "resnet18_metric",
            "epochs": 25,
            "batch_size": 4,
            "device": "cpu",
            "min_pages_override": 3,
        },
        headers=headers,
    )
    assert start.status_code == 200
    job_id = start.json()["job_id"]
    cancel_res = client.post(f"/api/v1/training/cancel/{job_id}", headers=headers)
    assert cancel_res.status_code == 200

    final_status = None
    for _ in range(40):
        st = client.get(f"/api/v1/training/status/{job_id}", headers=headers).json()
        if st["status"] in ("cancelled", "completed", "failed"):
            final_status = st["status"]
            break
        time.sleep(0.3)
    assert final_status in ("cancelled", "completed")
