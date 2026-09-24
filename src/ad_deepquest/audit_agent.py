from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from agentscope.agent import Agent

from .agents import build_agent, build_toolkit, reply_structured
from .config import AppConfig
from .interface_log import InterfaceRecorder
from .logging_utils import log_interface
from .models import ExperimentAudit
from .prompts import PromptRepository
from .storage import write_json
from .tools.experiment import AuditFileAccess

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AuditSession:
    agent: Agent
    files: AuditFileAccess


class AuditAgent:
    """Persistent execution auditor; it does not design experiments."""

    def __init__(self, config: AppConfig, prompts: PromptRepository) -> None:
        self.config = config
        self.prompts = prompts

    def create_session(
        self,
        workspace: Path,
    ) -> AuditSession:
        recorder = InterfaceRecorder(workspace / "tool_calls", logger)
        files = AuditFileAccess(recorder)
        toolkit = build_toolkit(
            [files.read_file],
            read_only=True,
        )
        return AuditSession(
            agent=build_agent(
                "audit_agent",
                self.prompts.read("audit_agent_system"),
                self.config.models.audit_agent
                or self.config.models.research_agent,
                self.config,
                toolkit,
            ),
            files=files,
        )

    async def review(
        self,
        session: AuditSession,
        call_id: str,
        experiment_design_path: Path,
        task_plan_path: Path,
        coding_summary: str,
        allowed_files: list[Path],
        call_root: Path,
        previous_audit_message: str | None = None,
    ) -> ExperimentAudit:
        session.files.set_allowed(allowed_files)
        payload = {
            "call_id": call_id,
            "review_mode": (
                "CORRECTION" if previous_audit_message else "INITIAL"
            ),
            "previous_audit_message": previous_audit_message,
            "experiment_design_path": str(experiment_design_path.resolve()),
            "task_plan_path": str(task_plan_path.resolve()),
            "coding_summary": coding_summary,
            "allowed_files": [str(path.resolve()) for path in allowed_files],
        }
        write_json(call_root / "audit_input.json", payload)
        logger.info("Audit Agent started: call_id=%s", call_id)
        usage: dict[str, object] = {}
        result = await reply_structured(
            session.agent,
            self.prompts.render(
                "audit_agent_task",
                payload=json.dumps(payload, ensure_ascii=False, indent=2),
            ),
            ExperimentAudit,
            usage=usage,
        )
        write_json(call_root / "audit_output.json", result)
        log_interface(logger, "audit_agent", payload, result.model_dump())
        logger.info(
            "Audit Agent usage: call_id=%s input_tokens=%s cached_input_tokens=%s output_tokens=%s",
            call_id,
            usage.get("input_tokens", "unknown"),
            usage.get("cached_input_tokens", "unknown"),
            usage.get("output_tokens", "unknown"),
        )
        logger.info(
            "Audit Agent finished: call_id=%s target=%s",
            call_id,
            result.target,
        )
        return result
