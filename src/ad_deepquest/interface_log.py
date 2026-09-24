from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from .logging_utils import log_interface
from .storage import write_json


class InterfaceRecorder:
    def __init__(self, root: Path, logger: logging.Logger) -> None:
        self.root = root
        self.logger = logger
        self.index = 0

    def record(self, name: str, input_value: Any, output_value: Any,
               status: str = "COMPLETED", error: str | None = None) -> None:
        self.index += 1
        payload = {
            "step": self.index, "interface": name, "input": input_value,
            "output": output_value, "status": status, "error": error,
        }
        write_json(self.root / f"{self.index:03d}_{name}.json", payload)
        log_interface(
            self.logger,
            name,
            input_value,
            output_value,
            status,
            error,
        )
