"""FastAPI application entrypoint, security middleware, local pairing UI, and lifecycle hooks."""

from __future__ import annotations

import html
import re
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Form, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

from app.api.router import api_v1_router
from app.core.config import get_settings
from app.core.device import get_device_manager
from app.core.exceptions import DecodeVisionError
from app.core.logging_config import configure_logging
from app.database.engine import get_db_manager
from app.security.auth import get_auth_manager

_LOCAL_HOST_RE = re.compile(r"^(127\.0\.0\.1|localhost|testserver)(:\d+)?$", re.IGNORECASE)
_LOCAL_ORIGIN_REGEX = r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$|^https://[a-z0-9-]+\.netlify\.app$"


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    settings = get_settings()
    logger = configure_logging(settings.logs_dir, settings.log_level)
    db_mgr = get_db_manager(settings)
    dev_mgr = get_device_manager(settings.device)
    get_auth_manager()
    diag = dev_mgr.diagnostics
    logger.info(
        "Decode Vision Engine v%s started | Device=%s (%s) | DataDir=%s | DB=%s",
        settings.version,
        diag.execution_mode,
        diag.gpu_name or diag.cpu_name,
        settings.data_dir,
        settings.database_path,
    )
    yield
    db_mgr.dispose()
    logger.info("Decode Vision Engine shut down cleanly.")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Decode Vision Local AI Engine",
        description=(
            "Local-first AI & Computer Vision engine by Decode Labs for Handwriting DNA "
            "writer identification, character/digit/text classification, and Toolkit Labs."
        ),
        version=settings.version,
        lifespan=lifespan,
        docs_url="/docs",
        openapi_url="/openapi.json",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origin_list,
        allow_origin_regex=_LOCAL_ORIGIN_REGEX,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-Decode-Session"],
    )

    @app.middleware("http")
    async def host_and_security_headers_middleware(request: Request, call_next):
        host = request.headers.get("host", "")
        if host and not _LOCAL_HOST_RE.match(host):
            return JSONResponse(
                status_code=403,
                content={"error": {"code": "INVALID_HOST", "message": "Only loopback Host headers are permitted."}},
            )
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

    @app.exception_handler(DecodeVisionError)
    async def decode_vision_error_handler(_request: Request, exc: DecodeVisionError):
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    @app.get("/pair", response_class=HTMLResponse, include_in_schema=False)
    def local_pairing_page(id: str = Query(default="")) -> HTMLResponse:
        """Same-origin loopback approval page so users explicitly authorize browser sessions."""
        auth = get_auth_manager()
        pending_map = auth.list_pending()
        cards = []
        for pid, rec in pending_map.items():
            highlight = "border: 1px solid #22d3ee;" if pid == id else "border: 1px solid #1e293b;"
            safe_origin = html.escape(rec.origin)
            safe_client = html.escape(rec.client_name)
            safe_code = html.escape(rec.code)
            safe_pid = html.escape(pid)
            cards.append(
                f"""
                <div style="background:#0f172a;{highlight}border-radius:12px;padding:20px;margin-bottom:16px;">
                  <div style="font-size:12px;color:#94a3b8;text-transform:uppercase;letter-spacing:0.08em;">Pending Origin Connection</div>
                  <div style="font-size:18px;font-weight:600;color:#f8fafc;margin:6px 0;">{safe_client}</div>
                  <div style="font-size:13px;color:#38bdf8;margin-bottom:14px;">Origin: {safe_origin}</div>
                  <div style="font-size:12px;color:#94a3b8;margin-bottom:6px;">One-Time 6-Digit Pairing Code:</div>
                  <div style="font-family:monospace;font-size:32px;font-weight:700;letter-spacing:0.25em;color:#22d3ee;background:#020617;padding:12px 16px;border-radius:8px;display:inline-block;">{safe_code}</div>
                  <form method="post" action="/pair/approve" style="margin-top:14px;">
                    <input type="hidden" name="pairing_id" value="{safe_pid}" />
                    <button type="submit" style="background:#22d3ee;color:#020617;border:none;padding:10px 16px;border-radius:8px;font-weight:600;cursor:pointer;">Confirm I Recognize This Origin</button>
                  </form>
                </div>
                """
            )
        body_items = "".join(cards) if cards else '<p style="color:#94a3b8;">No active pairing requests. Click "Connect Local Engine" in Decode Vision web UI first.</p>'
        page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Decode Vision — Local Engine Pairing</title></head>
<body style="background:#060911;color:#f1f5f9;font-family:system-ui,-apple-system,sans-serif;max-width:600px;margin:48px auto;padding:0 20px;">
  <h1 style="margin-bottom:6px;font-size:22px;">Decode Vision Local AI Engine</h1>
  <p style="color:#94a3b8;margin-top:0;margin-bottom:24px;">Loopback Authorization Console (127.0.0.1)</p>
  {body_items}
</body></html>"""
        return HTMLResponse(page)

    @app.post("/pair/approve", response_class=HTMLResponse, include_in_schema=False)
    def approve_local_pairing(pairing_id: str = Form(...)) -> HTMLResponse:
        rec = get_auth_manager().approve_locally(pairing_id)
        if not rec:
            return HTMLResponse("<body style='background:#060911;color:#f87171;font-family:sans-serif;padding:40px;'>Pairing request expired.</body>")
        safe_code = html.escape(rec.code)
        return HTMLResponse(
            f"<body style='background:#060911;color:#f1f5f9;font-family:system-ui,sans-serif;max-width:560px;margin:48px auto;padding:0 20px;'>"
            f"<h2>Origin Approved</h2><p>Enter this 6-digit code in Decode Vision:</p>"
            f"<div style='font-family:monospace;font-size:34px;font-weight:700;color:#22d3ee;letter-spacing:0.25em;'>{safe_code}</div>"
            f"<p style='color:#94a3b8;margin-top:20px;'>You may return to the Decode Vision tab now.</p></body>"
        )

    app.include_router(api_v1_router)
    return app


app = create_app()
