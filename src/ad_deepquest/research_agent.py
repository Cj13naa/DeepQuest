from __future__ import annotations

import json
import logging
from pathlib import Path

from agentscope.agent import Agent

from .agents import build_agent, build_toolkit, reply_structured
from .codex import CodexProcess
from .config import AppConfig
from .interface_log import InterfaceRecorder
from .logging_utils import log_interface
from .models import ExperimentPlan, ResearchConclusion, ResearchDecision
from .prompts import PromptRepository
from .tools.experiment import build_dataset_analyst_tool

logger = logging.getLogger(__name__)


class ResearchAgent:
    """Persistent scientific planner for one frozen hypothesis."""

    def __init__(
        self,
        config: AppConfig,
        prompts: PromptRepository,
        codex: CodexProcess,
    ) -> None:
        self.config = config
        self.prompts = prompts
        self.codex = codex

    def create_session(
        self,
        csv_paths: list[Path],
        workspace: Path,
    ) -> Agent:
        recorder = InterfaceRecorder(workspace / "tool_calls", logger)
        toolkit = build_toolkit(
            build_dataset_analyst_tool(
                self.codex,
                csv_paths,
                workspace / "analyst",
                recorder,
            ),
        )
        return build_agent(
            "research_agent",
            self.prompts.read("research_agent_system"),
            self.config.models.research_agent,
            self.config,
            toolkit,
        )

    async def create_plan(
        self,
        agent: Agent,
        input_paths: dict[str, Path],
    ) -> ExperimentPlan:
        manifest = json.loads(
            input_paths["dataset_manifest_path"].read_text(encoding="utf-8"),
        )
        assets = []
        for item in manifest["dataset_assets"]:
            assets.append({
                "dataset_asset_id": item["dataset_asset_id"],
                "csv_path": item["csv_path"],
                "description": Path(item["description_path"]).read_text(
                    encoding="utf-8",
                ).strip(),
            })
        design_path = input_paths.get("experiment_design_path")
        initial_experiment_design = ""
        if design_path is not None:
            if not design_path.is_file():
                raise FileNotFoundError(design_path)
            initial_experiment_design = design_path.read_text(
                encoding="utf-8",
            ).strip()
        payload = {
            "limitation": json.loads(
                input_paths["limitation_path"].read_text(encoding="utf-8"),
            ),
            "hypothesis": json.loads(
                input_paths["hypothesis_path"].read_text(encoding="utf-8"),
            ),
            "dataset_assets": assets,
            "initial_experiment_design": initial_experiment_design,
        }
        logger.info(
            "Research Agent planning started: hypothesis_id=%s assets=%s",
            payload["hypothesis"]["hypothesis_id"],
            len(assets),
        )
        usage: dict[str, object] = {}
        result = await reply_structured(
            agent,
            self.prompts.render(
                "research_agent_task",
                payload=json.dumps(payload, ensure_ascii=False, indent=2),
            ),
            ExperimentPlan,
            usage=usage,
        )
        log_interface(logger, "research_plan", payload, result.model_dump())
        logger.info(
            "Research Agent usage: input_tokens=%s cached_input_tokens=%s output_tokens=%s",
            usage.get("input_tokens", "unknown"),
            usage.get("cached_input_tokens", "unknown"),
            usage.get("output_tokens", "unknown"),
        )
        logger.info("Research Agent planning finished")
        return result

    async def conclude(
        self,
        agent: Agent,
        input_paths: dict[str, Path],
        rounds: list[dict],
    ) -> ResearchConclusion:
        payload = {
            "limitation": json.loads(
                input_paths["limitation_path"].read_text(encoding="utf-8"),
            ),
            "hypothesis": json.loads(
                input_paths["hypothesis_path"].read_text(encoding="utf-8"),
            ),
            "rounds": rounds,
        }
        logger.info(
            "Research Agent conclusion started: hypothesis_id=%s rounds=%s tasks=%s",
            payload["hypothesis"]["hypothesis_id"],
            len(rounds),
            sum(len(item["tasks"]) for item in rounds),
        )
        usage: dict[str, object] = {}
        result = await reply_structured(
            agent,
            self.prompts.render(
                "research_agent_conclusion",
                payload=json.dumps(payload, ensure_ascii=False, indent=2),
            ),
            ResearchConclusion,
            usage=usage,
        )
        log_interface(logger, "research_conclusion", payload, result.model_dump())
        logger.info(
            "Research Agent conclusion finished: input_tokens=%s "
            "cached_input_tokens=%s output_tokens=%s",
            usage.get("input_tokens", "unknown"),
            usage.get("cached_input_tokens", "unknown"),
            usage.get("output_tokens", "unknown"),
        )
        return result

    async def decide(
        self,
        agent: Agent,
        round_index: int,
        round_result: dict,
        is_final_round: bool,
    ) -> ResearchDecision:
        payload = {
            "round_index": round_index,
            "is_final_round": is_final_round,
            "round_result": round_result,
        }
        logger.info(
            "Research Agent decision started: round=%s final=%s",
            round_index,
            is_final_round,
        )
        usage: dict[str, object] = {}
        result = await reply_structured(
            agent,
            self.prompts.render(
                "research_agent_review",
                payload=json.dumps(payload, ensure_ascii=False, indent=2),
            ),
            ResearchDecision,
            usage=usage,
        )
        log_interface(logger, "research_decision", payload, result.model_dump())
        logger.info(
            "Research Agent usage: round=%s input_tokens=%s cached_input_tokens=%s output_tokens=%s",
            round_index,
            usage.get("input_tokens", "unknown"),
            usage.get("cached_input_tokens", "unknown"),
            usage.get("output_tokens", "unknown"),
        )
        logger.info(
            "Research Agent decision finished: round=%s action=%s",
            round_index,
            result.action,
        )
        return result
