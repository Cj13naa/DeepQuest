from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

_LOGGER_NAME = "ad_deepquest"
_HANDLER_MARKER = "_ad_deepquest_handler"


class _TerminalFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return getattr(record, "terminal", True)


def setup_logging(log_dir: Path, filename: str) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        if getattr(handler, _HANDLER_MARKER, False):
            logger.removeHandler(handler)
            handler.close()
    log_path = log_dir / filename
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                                  datefmt="%Y-%m-%d %H:%M:%S")
    stream_handler = logging.StreamHandler()
    stream_handler.addFilter(_TerminalFilter())
    for handler in (
        stream_handler,
        logging.FileHandler(log_path, encoding="utf-8"),
    ):
        handler.setLevel(logging.INFO)
        handler.setFormatter(formatter)
        setattr(handler, _HANDLER_MARKER, True)
        logger.addHandler(handler)
    return log_path


def log_interface(
    logger: logging.Logger,
    name: str,
    input_value: Any,
    output_value: Any,
    status: str = "COMPLETED",
    error: str | None = None,
) -> None:
    message = (
        "Interface: %s status=%s\nInput:\n%s\nOutput:\n%s\nError:\n%s"
    )
    values = (
        name,
        status,
        json.dumps(input_value, ensure_ascii=False, indent=2, default=str),
        json.dumps(output_value, ensure_ascii=False, indent=2, default=str),
        error or "none",
    )
    if status == "FAILED":
        logger.error(message, *values)
    else:
        logger.info(message, *values)
