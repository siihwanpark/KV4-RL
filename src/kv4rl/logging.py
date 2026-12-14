"""Package logger: colored INFO lines to stderr, rank 0 only."""

from __future__ import annotations

import logging
from datetime import datetime

_logger_configured = False


class _KV4RLFormatter(logging.Formatter):
    """``[timestamp] LEVEL (file:line) message`` with ANSI colors."""

    _DIM = "\033[90m"
    _WHITE = "\033[97m"
    _RESET = "\033[0m"

    _LEVEL_COLORS = {
        logging.DEBUG: "\033[36m",
        logging.INFO: "\033[32m",
        logging.WARNING: "\033[33m",
        logging.ERROR: "\033[31m",
        logging.CRITICAL: "\033[1;31m",
    }

    _LEVEL_LABELS = {
        logging.DEBUG: "DEBUG",
        logging.INFO: "INFO",
        logging.WARNING: "WARN",
        logging.ERROR: "ERROR",
        logging.CRITICAL: "CRITICAL",
    }

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created).strftime("%Y-%m-%d %H:%M:%S")
        color = self._LEVEL_COLORS.get(record.levelno, "")
        label = self._LEVEL_LABELS.get(record.levelno, record.levelname)
        filename = record.pathname.rsplit("/", 1)[-1] if "/" in record.pathname else record.pathname
        loc = f"{filename}:{record.lineno}"
        msg = record.getMessage()

        return (
            f"{self._DIM}[{ts}]{self._RESET} "
            f"{color}{label}{self._RESET} "
            f"{self._DIM}({loc}){self._RESET} "
            f"{self._WHITE}{msg}{self._RESET}"
        )


class _Rank0Filter(logging.Filter):
    """Drop records on non-zero ranks; checked per record because ``torch.distributed`` may
    not be initialized when the logger is created."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            import torch.distributed as dist
            if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
                return False
        except Exception:
            pass
        return True


def _configure() -> None:
    global _logger_configured
    root = logging.getLogger("kv4rl")
    handler = logging.StreamHandler()
    handler.setFormatter(_KV4RLFormatter())
    handler.addFilter(_Rank0Filter())
    root.addHandler(handler)
    root.propagate = False
    root.setLevel(logging.INFO)
    _logger_configured = True


def get_logger(name: str) -> logging.Logger:
    if not _logger_configured:
        _configure()
    return logging.getLogger(name)
