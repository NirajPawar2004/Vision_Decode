"""Tests for API security, pairing handshake, Host/Origin validation, DB integrity, and settings."""

from __future__ import annotations

import io
import zipfile


def test_health_and_gpu_endpoints_work_without_session(isolated_env):
    client = isolated_env["client"]
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["engine"] == "Decode Vision"
    assert body["database_ok"] is True

    gpu = client.get("/api/v1/system/gpu")
    assert gpu.status_code == 200
    assert gpu.json()["execution_mode"] in ("CUDA", "CPU")


def test_sensitive_routes_require_session_authorization(isolated_env):
    client = isolated_env["client"]
    assert client.get("/api/v1/writers").status_code == 401
    assert client.get("/api/v1/settings").status_code == 401
    assert client.get("/api/v1/system/info").status_code == 401


def test_browser_pairing_handshake_issues_valid_session(isolated_env):
    client = isolated_env["client"]
    auth = isolated_env["auth"]

    req_res = client.post("/api/v1/auth/pair/request", json={"client_name": "Pytest Browser"})
    assert req_res.status_code == 200
    pairing_id = req_res.json()["pairing_id"]

    # Retrieve generated one-time local pairing code from server state
    pending = auth.list_pending()
    assert pairing_id in pending
    code = pending[pairing_id].code

    # Wrong code fails
    bad = client.post("/api/v1/auth/pair/confirm", json={"pairing_id": pairing_id, "code": "000000"})
    assert bad.status_code == 401

    # Valid code succeeds
    ok = client.post("/api/v1/auth/pair/confirm", json={"pairing_id": pairing_id, "code": code})
    assert ok.status_code == 200
    token = ok.json()["session_token"]
    check = client.get("/api/v1/auth/session", headers={"X-Decode-Session": token})
    assert check.status_code == 200
    assert check.json()["authenticated"] is True


def test_invalid_host_header_is_blocked(isolated_env):
    client = isolated_env["client"]
    res = client.get("/api/v1/health", headers={"Host": "evil-external.com"})
    assert res.status_code == 403
    assert res.json()["error"]["code"] == "INVALID_HOST"


def test_settings_update_and_backup_roundtrip(isolated_env):
    client = isolated_env["client"]
    headers = isolated_env["headers"]

    upd = client.patch(
        "/api/v1/settings",
        json={"execution_device": "cpu", "min_pages_per_writer": 6, "open_set_threshold": 0.72},
        headers=headers,
    )
    assert upd.status_code == 200
    assert upd.json()["settings"]["execution_device"] == "cpu"
    assert upd.json()["database_integrity"]["ok"] is True

    backup = client.post("/api/v1/storage/backup", headers=headers)
    assert backup.status_code == 200
    zf = zipfile.ZipFile(io.BytesIO(backup.content))
    assert "database/decode_vision.db" in zf.namelist()
