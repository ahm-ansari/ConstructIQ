"""
constructiq/core/logger.py
━━━━━━━━━━━━━━━━━━━━━━━━━
Structured, production-grade logging for ConstructIQ.

Features
--------
• JSON-formatted rotating file handler (machine-parsable)
• Human-readable coloured console handler
• Per-module child loggers under the "constructiq" namespace
• Idempotent setup (safe to call multiple times)
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# ── ANSI colours for console ─────────────────────────────────────────────────

_RESET = "\033[0m"
_LEVEL_COLOURS = {
    "DEBUG":    "\033[36m",   # cyan
    "INFO":     "\033[32m",   # green
    "WARNING":  "\033[33m",   # yellow
    "ERROR":    "\033[31m",   # red
    "CRITICAL": "\033[35m",   # magenta
}


class _ColourConsoleFormatter(logging.Formatter):
    """Coloured, human-readable format for TTY output."""

    _FMT = "{colour}[{level:<8}]{reset} {ts} | {name} | {message}"

    def format(self, record: logging.LogRecord) -> str:
        colour = _LEVEL_COLOURS.get(record.levelname, "")
        return self._FMT.format(
            colour=colour,
            level=record.levelname,
            reset=_RESET,
            ts=datetime.now(timezone.utc).strftime("%H:%M:%S"),
            name=record.name.replace("constructiq.", ""),
            message=record.getMessage(),
        )


class _JsonFormatter(logging.Formatter):
    """Emit one JSON object per log line – ideal for log aggregators."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level":     record.levelname,
            "logger":    record.name,
            "message":   record.getMessage(),
            "module":    record.module,
            "function":  record.funcName,
            "line":      record.lineno,
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        # Allow callers to attach arbitrary extra fields
        for k, v in record.__dict__.items():
            if k.startswith("x_") and k not in payload:
                payload[k] = v
        return json.dumps(payload, ensure_ascii=False, default=str)


# ── Module-level guard ───────────────────────────────────────────────────────

_configured = False


def configure_logging(
    level: str = "INFO",
    log_file: Optional[Path] = None,
    json_console: bool = False,
) -> None:
    """
    Configure the root + 'constructiq' loggers.

    Parameters
    ----------
    level       : Log level string (DEBUG / INFO / WARNING / ERROR).
    log_file    : Path for the rotating JSON log file.  If None, uses settings.
    json_console: If True, emit JSON to stdout (useful in container environments).
    """
    global _configured
    if _configured:
        return

    numeric_level = getattr(logging, level.upper(), logging.INFO)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)          # root captures everything; handlers filter

    # ── Console handler ─────────────────────────────────────────────────────
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(numeric_level)
    if json_console or not sys.stdout.isatty():
        console.setFormatter(_JsonFormatter())
    else:
        console.setFormatter(_ColourConsoleFormatter())
    root.addHandler(console)

    # ── Rotating JSON file handler ───────────────────────────────────────────
    if log_file is None:
        try:
            from constructiq.core.settings import get_settings
            log_file = get_settings().log_file
        except Exception:
            log_file = Path("./logs/constructiq.log")

    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.handlers.RotatingFileHandler(
        filename=str(log_file),
        maxBytes=20 * 1024 * 1024,   # 20 MB
        backupCount=10,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(_JsonFormatter())
    root.addHandler(file_handler)

    # ── Silence noisy third-party loggers ────────────────────────────────────
    for noisy in ("urllib3", "httpx", "httpcore", "multipart", "passlib",
                  "sqlalchemy.engine", "watchfiles", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _configured = True
    get_logger("core.logger").info(
        "Logging configured", extra={"x_level": level, "x_log_file": str(log_file)}
    )


def get_logger(name: str) -> logging.Logger:
    """
    Return a child logger under the 'constructiq' namespace.

    Usage
    -----
        logger = get_logger("ingestion.engine")
        logger.info("Processing file %s", path)
    """
    return logging.getLogger(f"constructiq.{name}")
