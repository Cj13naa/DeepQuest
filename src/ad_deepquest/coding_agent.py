from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from .codex import CodexAPIError, CodexProcess
from .config import AppConfig
from .interface_log import InterfaceRecorder
from .models import CodingExecution
from .storage import write_json

logger = logging.getLogger(__name__)


class CodingAgent:
    """Persistent Codex coding process for one task workspace."""

    def __init__(self, config: AppConfig, codex: CodexProcess) -> None:
        self.config = config
        self.codex = codex

    async def run(
        self,
        input_paths: dict[str, Path],
        experiment_design_path: Path,
        coding_task: str,
        workspace: Path,
        interaction_root: Path,
        call_id: str,
    ) -> CodingExecution:
        recorder = InterfaceRecorder(interaction_root, logger)
        payload = {
            "call_id": call_id,
            "experiment_design_path": str(experiment_design_path.resolve()),
            "coding_task": coding_task,
            **{name: str(path) for name, path in input_paths.items()},
        }
        write_json(interaction_root / "input.json", payload)
        logger.info("Coding Agent started: call_id=%s", call_id)
        failures = 0
        retry_delay = self.config.retry.initial_delay_seconds
        while True:
            try:
                response = await self.codex.run_experiment(
                    workspace=workspace,
                    task=coding_task,
                    limitation_path=input_paths["limitation_path"],
                    hypothesis_path=input_paths["hypothesis_path"],
                    dataset_manifest_path=input_paths["dataset_manifest_path"],
                    experiment_design_path=experiment_design_path,
                )
                output_path = interaction_root / "output.json"
                write_json(output_path, response)
                recorder.record(
                    "coding_agent",
                    payload,
                    {"response_path": str(output_path)},
                )
                logger.info("Coding Agent finished: call_id=%s", call_id)
                return response
            except CodexAPIError as exc:
                failures += 1
                limit = self.config.workflow.api_retry_limit
                recorder.record(
                    "coding_agent_api_retry",
                    {**payload, "retry_index": failures},
                    {},
                    "FAILED",
                    str(exc),
                )
                logger.warning(
                    "Coding Agent API retry: call_id=%s retry=%s limit=%s error=%s",
                    call_id,
                    failures,
                    limit,
                    exc,
                )
                if limit is not None and failures >= limit:
                    raise
                await asyncio.sleep(retry_delay)
                retry_delay = min(
                    retry_delay * 2,
                    self.config.retry.max_delay_seconds,
                )
