"""CLI and PyInstaller entry point for the Decode Vision Local AI Engine."""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
import traceback

# Windows PyInstaller GUI subsystem (console=False) sets stdout/stderr to None,
# which crashes Uvicorn/Click TTY checks unless redirected cleanly.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

# Ensure backend directory is on sys.path when invoked directly
if not getattr(sys, "frozen", False):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import uvicorn

from app.core.config import get_settings
from app.main import app


def main() -> None:
    multiprocessing.freeze_support()
    settings = get_settings()

    parser = argparse.ArgumentParser(description="Decode Vision Local AI Engine")
    parser.add_argument("--host", default=settings.host, help="Bind address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=settings.port, help="Port (default 8765)")
    args = parser.parse_args()

    # Enforce loopback binding unless explicitly configured in dev
    bind_host = "127.0.0.1" if args.host not in ("127.0.0.1", "localhost") else args.host

    try:
        uvicorn.run(
            app,
            host=bind_host,
            port=args.port,
            log_level=settings.log_level.lower(),
            log_config=None,
            workers=1,
        )
    except Exception:
        try:
            settings.logs_dir.mkdir(parents=True, exist_ok=True)
            (settings.logs_dir / "startup_error.log").write_text(traceback.format_exc(), encoding="utf-8")
        except OSError:
            pass
        raise


if __name__ == "__main__":
    main()
