"""SQLite engine, WAL configuration, schema versioning, integrity check, and backup/restore."""

from __future__ import annotations

import json
import sqlite3
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, Optional

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.database.models import ApplicationSetting, Base, SchemaMigration

CURRENT_SCHEMA_VERSION = 1

DEFAULT_APP_SETTINGS: Dict[str, Any] = {
    "execution_device": "auto",
    "min_pages_per_writer": 10,
    "recommended_pages_per_writer": 15,
    "open_set_threshold": 0.68,
    "default_epochs": 25,
    "default_batch_size": 16,
    "default_learning_rate": 0.001,
    "theme": "dark",
}


def _configure_sqlite_pragmas(dbapi_connection: Any, _connection_record: Any) -> None:
    if isinstance(dbapi_connection, sqlite3.Connection):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL;")
        cursor.execute("PRAGMA synchronous=NORMAL;")
        cursor.execute("PRAGMA foreign_keys=ON;")
        cursor.execute("PRAGMA busy_timeout=5000;")
        cursor.close()


class DatabaseManager:
    """Manages SQLite connection lifecycle, migrations, integrity checks, and backups."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.db_path = settings.database_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.engine: Engine = create_engine(
            f"sqlite:///{self.db_path.as_posix()}",
            connect_args={"check_same_thread": False},
            future=True,
        )
        event.listen(self.engine, "connect", _configure_sqlite_pragmas)
        self.SessionLocal = sessionmaker(bind=self.engine, autoflush=False, autocommit=False, future=True)

    def initialize(self) -> None:
        """Create schema tables, record schema migration version, and seed default settings."""
        Base.metadata.create_all(bind=self.engine)
        with self.session() as db:
            existing = db.get(SchemaMigration, CURRENT_SCHEMA_VERSION)
            if not existing:
                db.add(
                    SchemaMigration(
                        version=CURRENT_SCHEMA_VERSION,
                        description="Initial Decode Vision v1.0.0 schema",
                    )
                )
            for key, val in DEFAULT_APP_SETTINGS.items():
                if not db.get(ApplicationSetting, key):
                    db.add(ApplicationSetting(key=key, value_json=json.dumps(val)))
            db.commit()

    @contextmanager
    def session(self) -> Generator[Session, None, None]:
        db = self.SessionLocal()
        try:
            yield db
        finally:
            db.close()

    def check_integrity(self) -> Dict[str, Any]:
        """Run SQLite PRAGMA integrity_check and foreign_key_check."""
        with self.engine.connect() as conn:
            integrity = conn.execute(text("PRAGMA integrity_check;")).scalar()
            fk_violations = conn.execute(text("PRAGMA foreign_key_check;")).fetchall()
            schema_ver = conn.execute(text("SELECT MAX(version) FROM schema_migrations;")).scalar()
        return {
            "ok": integrity == "ok" and len(fk_violations) == 0,
            "integrity": str(integrity),
            "foreign_key_violations": len(fk_violations),
            "schema_version": int(schema_ver or 0),
            "database_size_bytes": self.db_path.stat().st_size if self.db_path.exists() else 0,
        }

    def create_backup(self, include_samples: bool = True) -> Path:
        """Create a consistent SQLite backup + optional user datasets inside exports/."""
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        backup_zip = self.settings.exports_dir / f"decode_vision_backup_{timestamp}.zip"
        snapshot_db = self.settings.cache_dir / f"snapshot_{timestamp}.db"

        # Use sqlite3 online backup API for transactional consistency
        src_conn = sqlite3.connect(self.db_path)
        dst_conn = sqlite3.connect(snapshot_db)
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
            src_conn.close()

        try:
            with zipfile.ZipFile(backup_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.write(snapshot_db, arcname="database/decode_vision.db")
                if include_samples:
                    for folder_name, folder_path in (
                        ("datasets", self.settings.datasets_dir),
                        ("models", self.settings.models_data_dir),
                    ):
                        if folder_path.exists():
                            for item in folder_path.rglob("*"):
                                if item.is_file():
                                    rel = item.relative_to(folder_path)
                                    zf.write(item, arcname=f"{folder_name}/{rel.as_posix()}")
        finally:
            if snapshot_db.exists():
                snapshot_db.unlink()

        return backup_zip

    def dispose(self) -> None:
        self.engine.dispose()


_db_manager: Optional[DatabaseManager] = None


def get_db_manager(settings: Optional[Settings] = None) -> DatabaseManager:
    global _db_manager
    if _db_manager is None:
        _db_manager = DatabaseManager(settings or get_settings())
        _db_manager.initialize()
    return _db_manager


def reset_db_manager_for_tests(settings: Settings) -> DatabaseManager:
    global _db_manager
    if _db_manager is not None:
        _db_manager.dispose()
    _db_manager = DatabaseManager(settings)
    _db_manager.initialize()
    return _db_manager


def get_db() -> Generator[Session, None, None]:
    db_mgr = get_db_manager()
    with db_mgr.session() as db:
        yield db
