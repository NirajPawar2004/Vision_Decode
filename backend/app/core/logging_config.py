"""Structured application logging with automatic path/PII hygiene."""

from __future__ import annotations

import logging
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path


class SensitiveLogFilter(logging.Filter):
    """Redact potential authorization tokens or bearer secrets from logs."""

    _TOKEN_PATTERN = re.compile(r"(Bearer\s+|X-Decode-Session[:=]\s*)[A-Za-z0-9._\-]+", re.IGNORECASE)

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self._TOKEN_PATTERN.sub(r"\1[REDACTED]", record.msg)
        return True


def configure_logging(logs_dir: Path, level: str = "INFO") -> logging.Logger:
    """Configure root Decode Vision logger writing to console and rotating local log."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = logs_dir / "decode_vision.log"

    logger = logging.getLogger("decode_vision")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    stream_handler.addFilter(SensitiveLogFilter())

    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.addFilter(SensitiveLogFilter())

    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)
    return logger
