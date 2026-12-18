"""Application configuration and local storage directory management."""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def resolve_project_root() -> Path:
    """Resolve the repository or bundled application root directory."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        # PyInstaller one-dir executable places bundled resources beside the exe or in _internal
        exe_dir = Path(sys.executable).resolve().parent
        if (exe_dir / "models").exists():
            return exe_dir
        meipass = Path(sys._MEIPASS).resolve()
        if (meipass / "models").exists():
            return meipass
        return exe_dir
    # Source checkout: backend/app/core/config.py -> repo root
    return Path(__file__).resolve().parents[3]


def resolve_default_data_dir() -> Path:
    """Resolve platform-appropriate writable user data directory."""
    override = os.environ.get("DECODE_VISION_DATA_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()

    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            return Path(local_app_data) / "DecodeLabs" / "DecodeVision"
        return Path.home() / "AppData" / "Local" / "DecodeLabs" / "DecodeVision"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "DecodeLabs" / "DecodeVision"
    xdg_data = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg_data) if xdg_data else (Path.home() / ".local" / "share")
    return base / "DecodeLabs" / "DecodeVision"


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables with safe local defaults."""

    model_config = SettingsConfigDict(
        env_prefix="DECODE_VISION_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Decode Vision"
    brand_name: str = "Decode Labs"
    version: str = "1.0.0"
    env: str = "development"

    host: str = "127.0.0.1"
    port: int = 8765

    device: str = "auto"  # auto | cuda | cpu
    log_level: str = "INFO"

    allowed_origins: str = (
        "http://localhost:5173,"
        "http://127.0.0.1:5173,"
        "http://localhost:4173,"
        "http://127.0.0.1:4173,"
        "http://127.0.0.1:8765,"
        "http://localhost:8765"
    )

    max_upload_mb: int = 25
    max_pdf_pages: int = 20
    max_image_pixels: int = 40_000_000  # ~6324x6324 safeguard against decompression bombs

    # Desktop-mode ephemeral handshake token passed by Electron main process via env
    desktop_token: str = Field(default="")

    # Writable user data directory
    data_dir: Path = Field(default_factory=resolve_default_data_dir)

    # Read-only bundled model/config root
    project_root: Path = Field(default_factory=resolve_project_root)

    @property
    def allowed_origin_list(self) -> List[str]:
        """Parse comma-separated allowed CORS origins."""
        items = [o.strip() for o in self.allowed_origins.split(",") if o.strip()]
        return items

    @property
    def database_dir(self) -> Path:
        return self.data_dir / "database"

    @property
    def database_path(self) -> Path:
        return self.database_dir / "decode_vision.db"

    @property
    def datasets_dir(self) -> Path:
        return self.data_dir / "datasets"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def models_data_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def checkpoints_dir(self) -> Path:
        return self.data_dir / "checkpoints"

    @property
    def exports_dir(self) -> Path:
        return self.data_dir / "exports"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def settings_dir(self) -> Path:
        return self.data_dir / "settings"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def bundled_models_dir(self) -> Path:
        return self.project_root / "models"

    def ensure_directories(self) -> None:
        """Create all required writable user data subdirectories."""
        for directory in (
            self.data_dir,
            self.database_dir,
            self.datasets_dir,
            self.processed_dir,
            self.models_data_dir,
            self.checkpoints_dir,
            self.exports_dir,
            self.logs_dir,
            self.settings_dir,
            self.cache_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance and ensure writable directories exist."""
    settings = Settings()
    settings.ensure_directories()
    return settings
