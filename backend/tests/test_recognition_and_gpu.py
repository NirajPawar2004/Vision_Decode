"""Tests for DeviceManager (CUDA + CPU fallback), Recognition endpoints, and Text Exports."""

from __future__ import annotations

from app.core.device import DeviceManager
from tests.conftest import make_digit_png


def test_device_manager_cpu_fallback_and_benchmark():
    cpu_mgr = DeviceManager("cpu")
    diag = cpu_mgr.diagnostics
    assert diag.execution_mode == "CPU"
    assert diag.fallback_reason is not None

    auto_mgr = DeviceManager("auto")
    bench = auto_mgr.run_benchmark(iterations=5)
    assert bench["cpu"]["samples_per_sec"] > 0
    if auto_mgr.diagnostics.cuda_tensor_verified:
        assert bench["cuda"] is not None
        assert bench["cuda"]["samples_per_sec"] > 0


def test_digit_character_and_text_export_endpoints(isolated_env):
    client = isolated_env["client"]
    headers = isolated_env["headers"]

    # Export TXT / DOCX / PDF works unconditionally
    for fmt in ("txt", "docx", "pdf"):
        exp = client.post(
            "/api/v1/recognition/text/export",
            json={"text": "Decode Vision handwritten export sample.", "format": fmt},
            headers=headers,
        )
        assert exp.status_code == 200
        assert len(exp.content) > 20

    # Check if trained digit weights exist on disk; test real inference when present
    res = client.post(
        "/api/v1/recognition/digit",
        files={"file": ("seven.png", make_digit_png("7"), "image/png")},
        headers=headers,
    )
    # Either 200 (when digit weights prepared) or explicit 503 MODEL_MISSING (never fake prediction!)
    if res.status_code == 200:
        assert res.json()["predicted_text"] in [str(i) for i in range(10)]
        assert len(res.json()["all_probabilities"]) == 10
    else:
        assert res.status_code == 503
        assert res.json()["error"]["code"] == "MODEL_MISSING"
