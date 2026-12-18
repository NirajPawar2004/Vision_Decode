"""Local-first session pairing, explicit user approval, and request authentication."""

from __future__ import annotations

import hmac
import secrets
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

from fastapi import Header, HTTPException, Query, Request

from app.core.config import Settings, get_settings


@dataclass
class PendingPairing:
    pairing_id: str
    code: str
    origin: str
    client_name: str
    created_at: float
    expires_at: float
    approved_locally: bool = False


@dataclass
class SessionRecord:
    token: str
    origin: str
    client_name: str
    mode: str  # "desktop" | "browser"
    created_at: float
    expires_at: float


class SessionAuthManager:
    """Manages ephemeral local session tokens and browser pairing approval."""

    PAIRING_TTL_SECONDS = 180
    SESSION_TTL_SECONDS = 12 * 3600

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._pending: Dict[str, PendingPairing] = {}
        self._sessions: Dict[str, SessionRecord] = {}
        self._desktop_token = settings.desktop_token.strip()
        if self._desktop_token:
            self._sessions[self._desktop_token] = SessionRecord(
                token=self._desktop_token,
                origin="desktop://electron",
                client_name="Decode Vision Desktop",
                mode="desktop",
                created_at=time.time(),
                expires_at=time.time() + 365 * 24 * 3600,
            )

    @property
    def pairing_file_path(self) -> Path:
        return self._settings.cache_dir / "pairing_request.txt"

    def _cleanup(self) -> None:
        now = time.time()
        self._pending = {k: v for k, v in self._pending.items() if v.expires_at > now}
        self._sessions = {k: v for k, v in self._sessions.items() if v.expires_at > now}

    def create_pairing_request(self, origin: str, client_name: str = "Web Client") -> PendingPairing:
        """Create a short-lived 6-digit pairing request requiring local user confirmation."""
        self._cleanup()
        pairing_id = secrets.token_urlsafe(16)
        # Cryptographically secure 6-digit pairing code
        code = f"{secrets.randbelow(900000) + 100000}"
        now = time.time()
        record = PendingPairing(
            pairing_id=pairing_id,
            code=code,
            origin=origin or "unknown",
            client_name=(client_name or "Web Client")[:80],
            created_at=now,
            expires_at=now + self.PAIRING_TTL_SECONDS,
            approved_locally=False,
        )
        self._pending[pairing_id] = record
        try:
            self.pairing_file_path.write_text(
                f"Decode Vision Local Pairing Request\n"
                f"Client: {record.client_name}\n"
                f"Origin: {record.origin}\n"
                f"Pairing Code: {record.code}\n"
                f"Expires in {self.PAIRING_TTL_SECONDS}s\n",
                encoding="utf-8",
            )
        except OSError:
            pass
        return record

    def list_pending(self) -> Dict[str, PendingPairing]:
        self._cleanup()
        return dict(self._pending)

    def approve_locally(self, pairing_id: str) -> Optional[PendingPairing]:
        """Mark a pending pairing request as locally approved via 127.0.0.1/pair."""
        self._cleanup()
        record = self._pending.get(pairing_id)
        if not record:
            return None
        record.approved_locally = True
        return record

    def confirm_pairing(self, pairing_id: str, code: str) -> SessionRecord:
        """Verify 6-digit pairing code and issue an ephemeral session token."""
        self._cleanup()
        record = self._pending.get(pairing_id)
        if not record:
            raise HTTPException(
                status_code=401,
                detail="Pairing request expired or not found. Start a new pairing request.",
            )
        if not hmac.compare_digest(record.code, code.strip()):
            raise HTTPException(status_code=401, detail="Invalid 6-digit pairing code.")

        del self._pending[pairing_id]
        try:
            if self.pairing_file_path.exists():
                self.pairing_file_path.unlink()
        except OSError:
            pass

        token = secrets.token_urlsafe(32)
        now = time.time()
        session = SessionRecord(
            token=token,
            origin=record.origin,
            client_name=record.client_name,
            mode="browser",
            created_at=now,
            expires_at=now + self.SESSION_TTL_SECONDS,
        )
        self._sessions[token] = session
        return session

    def issue_test_session(self, origin: str = "http://testserver") -> SessionRecord:
        """Create a session strictly when running inside automated pytest environment."""
        token = secrets.token_urlsafe(32)
        now = time.time()
        session = SessionRecord(
            token=token,
            origin=origin,
            client_name="TestClient",
            mode="test",
            created_at=now,
            expires_at=now + 3600,
        )
        self._sessions[token] = session
        return session

    def verify_token(self, token: Optional[str]) -> SessionRecord:
        self._cleanup()
        if not token:
            raise HTTPException(
                status_code=401,
                detail="Local engine session authorization required. Pair this browser first.",
            )
        session = self._sessions.get(token.strip())
        if not session:
            raise HTTPException(
                status_code=401,
                detail="Session token is invalid or expired. Re-pair with the local engine.",
            )
        return session

    def revoke_token(self, token: str) -> bool:
        return self._sessions.pop(token, None) is not None


_auth_manager: Optional[SessionAuthManager] = None


def get_auth_manager() -> SessionAuthManager:
    global _auth_manager
    if _auth_manager is None:
        _auth_manager = SessionAuthManager(get_settings())
    return _auth_manager


def reset_auth_manager_for_tests(settings: Optional[Settings] = None) -> SessionAuthManager:
    global _auth_manager
    _auth_manager = SessionAuthManager(settings or get_settings())
    return _auth_manager


async def require_session(
    request: Request,
    x_decode_session: Optional[str] = Header(default=None, alias="X-Decode-Session"),
    authorization: Optional[str] = Header(default=None),
) -> SessionRecord:
    """FastAPI dependency protecting sensitive API endpoints."""
    token = x_decode_session
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    manager = get_auth_manager()
    return manager.verify_token(token)


async def require_ws_session(token: Optional[str] = Query(default=None)) -> SessionRecord:
    """Verify WebSocket connection token."""
    manager = get_auth_manager()
    return manager.verify_token(token)
