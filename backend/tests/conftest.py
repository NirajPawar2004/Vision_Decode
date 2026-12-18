"""Pytest fixtures providing isolated temporary SQLite/storage environments and test images."""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings, get_settings
from app.database.engine import reset_db_manager_for_tests
from app.main import create_app
from app.security.auth import reset_auth_manager_for_tests


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Create an isolated temporary data directory and database per test module/function."""
    data_dir = tmp_path / "decode_vision_test_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DECODE_VISION_DATA_DIR", str(data_dir))
    monkeypatch.setenv("DECODE_VISION_ENV", "test")
    get_settings.cache_clear()
    settings = get_settings()
    reset_db_manager_for_tests(settings)
    auth = reset_auth_manager_for_tests(settings)
    session = auth.issue_test_session()
    app = create_app()
    client = TestClient(app)
    headers = {"X-Decode-Session": session.token}
    return {"client": client, "headers": headers, "settings": settings, "auth": auth}


def make_handwriting_page_png(
    style: str = "A",
    seed: int = 0,
    width: int = 640,
    height: int = 480,
) -> bytes:
    """Generate a high-contrast synthetic handwriting-style test fixture image for automated CI tests."""
    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), 248, dtype=np.uint8)

    # Style A: tall, upright, wide strokes, wide spacing
    # Style B: slanted, compact, thinner curved strokes, tighter spacing
    # Style C (unknown distractor): sharp zig-zag strokes with heavy vertical bars
    if style == "A":
        slant = 0.0
        thick = 4
        y_step = 56
        x_step = 28
        amp = 14
    elif style == "B":
        slant = 18.0
        thick = 2
        y_step = 42
        x_step = 18
        amp = 9
    else:
        slant = -22.0
        thick = 3
        y_step = 48
        x_step = 22
        amp = 18

    for y_base in range(60, height - 45, y_step):
        x = 36 + int(rng.integers(0, 12))
        while x < width - 50:
            pts = []
            seg_len = int(rng.integers(4, 8))
            for s in range(seg_len):
                px = x + s * 6 + int(slant * 0.35 * (s % 2))
                if style == "A":
                    py = y_base + int(amp * np.sin(s * 1.1 + seed))
                elif style == "B":
                    py = y_base + int(amp * np.cos(s * 1.9 + seed)) + (s % 2) * 5
                else:
                    py = y_base + (amp if s % 2 == 0 else -amp)
                pts.append([px, py])
            pts_arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [pts_arr], isClosed=False, color=(20, 24, 32), thickness=thick, lineType=cv2.LINE_AA)
            x += seg_len * 6 + x_step + int(rng.integers(0, 10))

    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def make_digit_png(digit_text: str = "7") -> bytes:
    """Create a dark-canvas white-stroke image with a crisp digit for DigitNet testing."""
    pil = Image.new("RGB", (200, 200), (9, 13, 22))
    draw = ImageDraw.Draw(pil)
    # Draw bold geometric strokes matching digits cleanly
    if digit_text == "1":
        draw.line([(100, 35), (100, 165)], fill=(248, 250, 252), width=16)
    elif digit_text == "0":
        draw.ellipse([(55, 35), (145, 165)], outline=(248, 250, 252), width=16)
    elif digit_text == "7":
        draw.line([(55, 40), (145, 40), (85, 165)], fill=(248, 250, 252), width=16)
    else:
        draw.ellipse([(60, 40), (140, 160)], outline=(248, 250, 252), width=14)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return buf.getvalue()
