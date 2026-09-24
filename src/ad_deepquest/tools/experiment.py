from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ..codex import CodexProcess
from ..interface_log import InterfaceRecorder
from ..storage import write_json

logger = logging.getLogger(__name__)


def build_dataset_analyst_tool(
    codex: CodexProcess,
    csv_paths: list[Path],
    workspace: Path,
    recorder: InterfaceRecorder,
) -> list[Any]:
    """Build the Research Agent's only data-access tool."""
    allowed = {path.resolve() for path in csv_paths}
    call_index = 0

    async def analyze_dataset(csv_paths: list[str], request: str) -> str:
        """Use Codex and Python to answer one focused request about selected CSVs."""
        nonlocal call_index
        selected = [Path(value).resolve() for value in csv_paths]
        if not selected or any(path not in allowed for path in selected):
            raise PermissionError("Dataset Analyst received an unapproved CSV path")
        call_index += 1
        call_root = workspace / "calls" / f"call_{call_index:03d}"
        payload = {
            "call_index": call_index,
            "csv_paths": [str(path) for path in selected],
            "request": request,
        }
        write_json(call_root / "request.json", payload)
        logger.info(
            "Dataset Analyst started: call=%s csvs=%s",
            call_index,
            len(selected),
        )
        try:
            response = await codex.analyze_dataset(
                workspace=workspace,
                call_root=call_root,
                csv_paths=selected,
                request=request,
            )
        except Exception as exc:
            recorder.record("analyze_dataset", payload, {}, "FAILED", str(exc))
            raise
        dataset_path = call_root / "round_dataset.csv"
        if not dataset_path.is_file():
            error = "Dataset Analyst did not create round_dataset.csv"
            recorder.record("analyze_dataset", payload, {}, "FAILED", error)
            raise RuntimeError(error)
        response = (
            response.rstrip()
            + f"\n\n本轮共享数据：`{dataset_path.resolve()}`"
        )
        response_path = call_root / "response.md"
        response_path.parent.mkdir(parents=True, exist_ok=True)
        response_path.write_text(response + "\n", encoding="utf-8")
        recorder.record(
            "analyze_dataset",
            payload,
            {
                "response_path": str(response_path),
                "dataset_path": str(dataset_path.resolve()),
                "chars": len(response),
            },
        )
        logger.info(
            "Dataset Analyst finished: call=%s chars=%s",
            call_index,
            len(response),
        )
        return response

    return [analyze_dataset]


class AuditFileAccess:
    """Read only the exact experiment files selected by the orchestrator."""

    def __init__(self, recorder: InterfaceRecorder) -> None:
        self.recorder = recorder
        self.allowed: set[Path] = set()

    def set_allowed(self, paths: list[Path]) -> None:
        self.allowed = {path.resolve() for path in paths}

    def read_file(self, file_path: str) -> str:
        """Read one orchestrator-approved experiment file."""
        path = Path(file_path).resolve()
        if path not in self.allowed or path.suffix.lower() not in {".py", ".md"}:
            raise PermissionError(f"File is outside the audit allowlist: {path}")
        if not path.is_file():
            raise FileNotFoundError(path)
        text = path.read_text(encoding="utf-8", errors="replace")
        self.recorder.record(
            "read_file",
            {"file_path": str(path)},
            {"chars": len(text)},
        )
        return text
