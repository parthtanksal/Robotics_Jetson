"""
utils/logger.py
===============
Centralised logging for the V2 Premium Robot.

Every module does:
    from utils.logger import get_logger
    log = get_logger(__name__)

Outputs:
  - Coloured console (INFO and above)
  - Rotating file log at data/logs/robot.log (DEBUG and above)

Log levels:
  DEBUG   — low-level detail (servo angles, frame timestamps)
  INFO    — normal operation (state changes, gestures played)
  WARNING — recoverable issues (serial retry, face not found)
  ERROR   — failures that degrade function (camera open failed)
  CRITICAL— fatal — robot cannot operate
"""

import logging
import os
import sys
from logging.handlers import RotatingFileHandler

# ── Paths ────────────────────────────────────────────────────────────
_ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LOGS_DIR = os.path.join(_ROOT, "data", "logs")
os.makedirs(_LOGS_DIR, exist_ok=True)
_LOG_FILE = os.path.join(_LOGS_DIR, "robot.log")

# ── ANSI colour codes for console ────────────────────────────────────
_COLOURS = {
    "DEBUG":    "\033[36m",   # cyan
    "INFO":     "\033[32m",   # green
    "WARNING":  "\033[33m",   # yellow
    "ERROR":    "\033[31m",   # red
    "CRITICAL": "\033[35m",   # magenta
    "RESET":    "\033[0m",
}


class _ColourFormatter(logging.Formatter):
    """Console formatter with ANSI colour per level."""

    FMT = "%(asctime)s  %(levelname)-8s  %(name)-28s  %(message)s"
    DATE = "%H:%M:%S"

    def format(self, record: logging.LogRecord) -> str:
        colour = _COLOURS.get(record.levelname, "")
        reset  = _COLOURS["RESET"]
        formatter = logging.Formatter(
            f"{colour}{self.FMT}{reset}", datefmt=self.DATE
        )
        return formatter.format(record)


class _PlainFormatter(logging.Formatter):
    """Plain formatter for file output (no ANSI codes)."""

    FMT  = "%(asctime)s  %(levelname)-8s  %(name)-28s  %(message)s"
    DATE = "%Y-%m-%d %H:%M:%S"

    def __init__(self):
        super().__init__(fmt=self.FMT, datefmt=self.DATE)


# ── Root logger (configured once) ───────────────────────────────────
_configured = False

def _configure_root(console_level: int = logging.INFO,
                    file_level:    int = logging.DEBUG) -> None:
    global _configured
    if _configured:
        return
    _configured = True

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)          # capture everything; handlers filter

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(console_level)
    ch.setFormatter(_ColourFormatter())
    root.addHandler(ch)

    # Rotating file handler — 5 MB × 3 backups
    fh = RotatingFileHandler(
        _LOG_FILE, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    fh.setLevel(file_level)
    fh.setFormatter(_PlainFormatter())
    root.addHandler(fh)

    # Silence noisy third-party loggers
    for noisy in ("PIL", "matplotlib", "urllib3", "deepface", "tensorflow"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# ── Public API ───────────────────────────────────────────────────────
def get_logger(name: str,
               console_level: int = logging.INFO,
               file_level:    int = logging.DEBUG) -> logging.Logger:
    """
    Return a named logger.  Call _configure_root on first use.

    Parameters
    ----------
    name          : module name, typically __name__
    console_level : minimum level shown on console (default INFO)
    file_level    : minimum level written to file   (default DEBUG)
    """
    _configure_root(console_level, file_level)
    return logging.getLogger(name)


def set_console_level(level: int) -> None:
    """Dynamically change the console log level at runtime."""
    root = logging.getLogger()
    for h in root.handlers:
        if isinstance(h, logging.StreamHandler) and h.stream is sys.stdout:
            h.setLevel(level)