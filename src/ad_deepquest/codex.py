from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import suppress
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from .config import AppConfig
from .models import (
    CodingExecution,
    DataSummary,
    LimitationDataGateDraft,
    LimitationHypothesisPackage,
)
from .prompts import PromptRepository
from .retry import RETRYABLE_EXCEPTIONS

logger = logging.getLogger(__name__)
_HEARTBEAT_SECONDS = 30
StructuredModelT = TypeVar("StructuredModelT", bound=BaseModel)
_STRUCTURED_REPAIR_LIMIT = 2


class CodexAPIError(RuntimeError):
    """Transient API failure before a local command starts."""


class CodexCommandIdleTimeout(RuntimeError):
    """The Codex stream idled while a local command was still active."""


class CodexFinalResponseError(RuntimeError):
    """The command finished, but Codex did not return its final response."""


def _is_idle_timeout(exc: Exception) -> bool:
    return "codex stream idle" in str(exc).lower()


def _is_provider_prompt_error(exc: Exception) -> bool:
    return "invalid_prompt" in str(exc).lower()


def _classify_stream_failure(
    exc: Exception,
    *,
    active_command: bool,
    command_completed: bool,
    command_succeeded: bool,
) -> Exception:
    if _is_idle_timeout(exc):
        if active_command:
            return CodexCommandIdleTimeout(str(exc))
        if command_completed and command_succeeded:
            return CodexFinalResponseError(str(exc))
        if command_completed:
            return exc
        return CodexAPIError(str(exc))
    if not active_command and _is_provider_prompt_error(exc):
        return CodexAPIError(str(exc))
    if command_completed and command_succeeded and isinstance(
        exc,
        RETRYABLE_EXCEPTIONS,
    ):
        return CodexFinalResponseError(str(exc))
    if command_completed:
        return exc
    if not active_command and isinstance(exc, RETRYABLE_EXCEPTIONS):
        return CodexAPIError(str(exc))
    return exc


async def _log_heartbeat(workspace: Path) -> None:
    elapsed = 0
    while True:
        await asyncio.sleep(_HEARTBEAT_SECONDS)
        elapsed += _HEARTBEAT_SECONDS
        logger.info(
            "Codex is still running: workspace=%s elapsed=%ss",
            workspace,
            elapsed,
        )


def _log_completed_item(item: object) -> None:
    name = type(item).__name__
    if name == "AgentMessageItem":
        logger.info("Codex agent message:\n%s", getattr(item, "text", ""))
    elif name == "ReasoningItem":
        logger.info("Codex reasoning:\n%s", getattr(item, "text", ""))
    elif name == "CommandExecutionItem":
        logger.info(
            "Codex command completed: status=%s exit_code=%s\nCommand:\n%s\nOutput:\n%s",
            getattr(item, "status", "unknown"),
            getattr(item, "exit_code", None),
            getattr(item, "command", ""),
            getattr(item, "aggregated_output", ""),
        )
    elif name == "FileChangeItem":
        changes = [
            f"{getattr(change, 'kind', 'unknown')}: {getattr(change, 'path', '')}"
            for change in getattr(item, "changes", ())
        ]
        logger.info("Codex file changes: %s", ", ".join(changes) or "none")
    elif name == "McpToolCallItem":
        logger.info(
            "Codex MCP tool completed: server=%s tool=%s status=%s",
            getattr(item, "server", ""),
            getattr(item, "tool", ""),
            getattr(item, "status", "unknown"),
        )
    elif name == "ErrorItem":
        logger.error("Codex item failed: %s", getattr(item, "message", ""))
    else:
        logger.info("Codex item completed: %s", name)


def _assert_read_only_inputs(
    workspace: Path,
    input_paths: tuple[Path, ...],
    *,
    require_exists: bool = True,
) -> None:
    """Keep source data outside the Codex writable workspace."""
    writable_root = workspace.resolve()
    for input_path in input_paths:
        source = input_path.resolve()
        if require_exists and not source.exists():
            raise FileNotFoundError(f"Codex read-only input does not exist: {source}")
        if source == writable_root:
            raise ValueError(
                f"Codex read-only input cannot be the writable workspace: {source}",
            )
        if source.is_relative_to(writable_root):
            raise ValueError(
                f"Codex read-only input cannot be inside the writable workspace: {source}",
            )
        if writable_root.is_relative_to(source):
            raise ValueError(
                f"Codex writable workspace cannot be inside read-only input: {source}",
            )


def _load_codex_sdk() -> tuple[Any, Any, Any, Any]:
    try:
        agents_module = import_module("agents")
        codex_module = import_module("agents.extensions.experimental.codex")
    except ImportError as exc:
        raise RuntimeError(
            "Codex requires a Python environment with openai-agents and its "
            "experimental Codex extension installed. Select that environment "
            "in the editor or install the project dependencies.",
        ) from exc
    return (
        agents_module.set_tracing_disabled,
        codex_module.Codex,
        codex_module.ThreadOptions,
        codex_module.TurnOptions,
    )


class CodexProcess(Protocol):
    """Boundary for a persistent Codex thread and workspace."""

    async def create_data_summary(
        self,
        tables_dir: Path,
        image_root: Path,
        workspace: Path,
    ) -> DataSummary: ...

    async def curate_limitation(
        self,
        package: LimitationHypothesisPackage,
        data_summary_path: Path,
        tables_dir: Path,
        image_root: Path,
        resume_dir: Path,
        workspace: Path,
    ) -> LimitationDataGateDraft: ...

    async def repair_limitation_gate(
        self,
        validation_error: str,
        workspace: Path,
    ) -> LimitationDataGateDraft: ...

    async def analyze_dataset(
        self,
        workspace: Path,
        call_root: Path,
        csv_paths: list[Path],
        request: str,
    ) -> str: ...

    async def run_experiment(
        self,
        workspace: Path,
        task: str,
        limitation_path: Path,
        hypothesis_path: Path,
        dataset_manifest_path: Path,
        experiment_design_path: Path,
    ) -> CodingExecution: ...


class CodexSDKProcess:
    """Persistent Codex threads copied from the previous OASIS-3 selector."""

    def __init__(self, config: AppConfig, prompts: PromptRepository) -> None:
        self.api_key = os.getenv(config.gateway.api_key_env)
        self.base_url = config.gateway.base_url
        self.profile = config.models.codex
        self.model = self.profile.model
        self.prompts = prompts
        self.medical_model_library_path = config.paths.medical_model_library_path
        if not self.api_key:
            raise ValueError(
                "Missing API key environment variable: "
                f"{config.gateway.api_key_env}",
            )
        self._threads: dict[Path, object] = {}

    def _thread(self, workspace: Path) -> object:
        workspace = workspace.resolve()
        if workspace in self._threads:
            return self._threads[workspace]
        set_tracing_disabled, Codex, ThreadOptions, _ = _load_codex_sdk()
        workspace.mkdir(parents=True, exist_ok=True)
        set_tracing_disabled(True)
        codex = Codex(api_key=self.api_key, base_url=self.base_url)
        reasoning_effort = self.profile.reasoning_effort or "medium"
        thread_options = ThreadOptions(
            model=self.model,
            sandbox_mode="workspace-write",
            working_directory=str(workspace),
            skip_git_repo_check=True,
            model_reasoning_effort=reasoning_effort,
            network_access_enabled=False,
            web_search_mode="disabled",
            approval_policy="never",
        )
        value = codex.start_thread(thread_options)
        self._threads[workspace] = value
        return value

    def _turn_options(
        self,
        output_schema: dict[str, Any] | None = None,
        *,
        wait_until_complete: bool = False,
    ) -> object:
        _, _, _, TurnOptions = _load_codex_sdk()
        return TurnOptions(
            output_schema=output_schema,
            idle_timeout_seconds=(
                None if wait_until_complete else self.profile.timeout_seconds
            ),
        )

    async def _run(
        self,
        workspace: Path,
        task: str,
        output_schema: dict[str, Any] | None = None,
        *,
        wait_until_complete: bool = False,
    ) -> str:
        logger.info(
            "Submitting Codex turn: model=%s reasoning_effort=%s "
            "base_url=%s workspace=%s task_chars=%s",
            self.model,
            self.profile.reasoning_effort or "medium",
            self.base_url,
            workspace.resolve(),
            len(task),
        )
        thread = self._thread(workspace)
        if wait_until_complete:
            options = self._turn_options(
                output_schema,
                wait_until_complete=True,
            )
        else:
            options = self._turn_options(output_schema)
        heartbeat = asyncio.create_task(_log_heartbeat(workspace.resolve()))
        final_response = ""
        completed = False
        active_command = False
        command_completed = False
        command_succeeded = False
        last_stream_error: str | None = None
        try:
            streamed = await thread.run_streamed(task, options)  # type: ignore[attr-defined]
            async for event in streamed.events:
                name = type(event).__name__
                if name == "ThreadStartedEvent":
                    logger.info(
                        "Codex thread started: thread_id=%s",
                        getattr(event, "thread_id", "unknown"),
                    )
                elif name == "TurnStartedEvent":
                    logger.info("Codex turn started")
                elif name == "ItemStartedEvent":
                    item = getattr(event, "item", None)
                    if type(item).__name__ == "CommandExecutionItem":
                        active_command = True
                    logger.info("Codex item started: %s", type(item).__name__)
                elif name == "ItemCompletedEvent":
                    item = getattr(event, "item", None)
                    if type(item).__name__ == "CommandExecutionItem":
                        active_command = False
                        command_completed = True
                        command_succeeded = getattr(item, "exit_code", None) == 0
                    _log_completed_item(item)
                    if type(item).__name__ == "AgentMessageItem":
                        final_response = getattr(item, "text", "")
                elif name == "TurnFailedEvent":
                    error = getattr(event, "error", None)
                    message = getattr(error, "message", str(error))
                    logger.error("Codex turn failed: %s", message)
                    raise RuntimeError(message)
                elif name == "ThreadErrorEvent":
                    message = getattr(event, "message", "Unknown Codex stream error")
                    last_stream_error = message
                    logger.warning("Codex stream warning: %s", message)
                elif name == "TurnCompletedEvent":
                    completed = True
                    usage = getattr(event, "usage", None)
                    logger.info(
                        "Codex turn completed: input_tokens=%s cached_input_tokens=%s "
                        "output_tokens=%s",
                        getattr(usage, "input_tokens", "unknown"),
                        getattr(usage, "cached_input_tokens", "unknown"),
                        getattr(usage, "output_tokens", "unknown"),
                    )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            classified = _classify_stream_failure(
                exc,
                active_command=active_command,
                command_completed=command_completed,
                command_succeeded=command_succeeded,
            )
            if classified is exc:
                raise
            raise classified from exc
        finally:
            heartbeat.cancel()
            with suppress(asyncio.CancelledError):
                await heartbeat
        if not completed:
            if last_stream_error and command_completed and command_succeeded:
                raise CodexFinalResponseError(last_stream_error)
            if last_stream_error and command_completed:
                raise RuntimeError(last_stream_error)
            if last_stream_error and not active_command:
                raise CodexAPIError(last_stream_error)
            error = RuntimeError(
                last_stream_error
                or "Codex event stream ended before TurnCompletedEvent",
            )
            classified = _classify_stream_failure(
                error,
                active_command=active_command,
                command_completed=command_completed,
                command_succeeded=command_succeeded,
            )
            if classified is error:
                raise error
            raise classified from error
        return final_response

    async def _run_structured(
        self,
        workspace: Path,
        task: str,
        schema: type[StructuredModelT],
        *,
        wait_until_complete: bool = False,
    ) -> StructuredModelT:
        current_task = task
        for repair_index in range(_STRUCTURED_REPAIR_LIMIT + 1):
            kwargs = {"wait_until_complete": True} if wait_until_complete else {}
            try:
                response = await self._run(
                    workspace,
                    current_task,
                    output_schema=schema.model_json_schema(),
                    **kwargs,
                )
            except CodexFinalResponseError:
                try:
                    response = await self._run(
                        workspace,
                        self._final_response_task(),
                        output_schema=schema.model_json_schema(),
                        **kwargs,
                    )
                except CodexAPIError as exc:
                    raise CodexFinalResponseError(
                        "Codex could not return the completed command result",
                    ) from exc
            try:
                return schema.model_validate_json(response)
            except ValidationError as exc:
                if repair_index >= _STRUCTURED_REPAIR_LIMIT:
                    raise
                logger.warning(
                    "Codex structured output validation failed; requesting "
                    "same-thread repair: retry=%s limit=%s error=%s",
                    repair_index + 1,
                    _STRUCTURED_REPAIR_LIMIT,
                    exc,
                )
                current_task = self._structured_repair_task(str(exc))
        raise RuntimeError("Structured Codex repair loop ended unexpectedly")

    @staticmethod
    def _structured_repair_task(validation_error: str) -> str:
        return (
            "The previous structured output failed host validation. "
            "Correct only the final structured output in this same thread. "
            "Do not repeat the scientific investigation or modify generated "
            "files. Return the corrected JSON using the provided schema.\n\n"
            f"Validation error:\n{validation_error}"
        )

    @staticmethod
    def _final_response_task() -> str:
        return (
            "The previous local command completed, but the final response was "
            "interrupted. Do not run commands or modify files. Return only the "
            "final structured output from the existing workspace results."
        )

    async def create_data_summary(
        self,
        tables_dir: Path,
        image_root: Path,
        workspace: Path,
    ) -> DataSummary:
        _assert_read_only_inputs(workspace, (tables_dir, image_root))
        task = self.prompts.render(
            "codex_data_summary",
            tables_dir=str(tables_dir.resolve()),
            image_root=str(image_root.resolve()),
        )
        return await self._run_structured(workspace, task, DataSummary)

    async def curate_limitation(
        self,
        package: LimitationHypothesisPackage,
        data_summary_path: Path,
        tables_dir: Path,
        image_root: Path,
        resume_dir: Path,
        workspace: Path,
    ) -> LimitationDataGateDraft:
        _assert_read_only_inputs(
            workspace,
            (data_summary_path, tables_dir, image_root, resume_dir),
        )
        output_dir = workspace / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "limitation": package.limitation.model_dump(mode="json"),
            "hypotheses": [
                item.model_dump(mode="json")
                for item in package.hypotheses
            ],
        }
        task = self.prompts.render(
            "codex_data_curator",
            payload=json.dumps(payload, ensure_ascii=False, indent=2),
            data_summary_path=str(data_summary_path.resolve()),
            tables_dir=str(tables_dir.resolve()),
            image_root=str(image_root.resolve()),
            resume_dir=str(resume_dir.resolve()),
            output_dir=str(output_dir.resolve()),
        )
        return await self._run_structured(
            workspace,
            task,
            LimitationDataGateDraft,
        )

    async def repair_limitation_gate(
        self,
        validation_error: str,
        workspace: Path,
    ) -> LimitationDataGateDraft:
        return await self._run_structured(
            workspace,
            self._structured_repair_task(validation_error),
            LimitationDataGateDraft,
        )

    async def analyze_dataset(
        self,
        workspace: Path,
        call_root: Path,
        csv_paths: list[Path],
        request: str,
    ) -> str:
        _assert_read_only_inputs(workspace, tuple(csv_paths))
        call_root = call_root.resolve()
        if not call_root.is_relative_to(workspace.resolve()):
            raise ValueError("Dataset Analyst call directory must be in its workspace")
        call_root.mkdir(parents=True, exist_ok=True)
        prompt = self.prompts.render(
            "codex_dataset_analyst",
            request=request,
            csv_paths=json.dumps(
                [str(path.resolve()) for path in csv_paths],
                ensure_ascii=False,
                indent=2,
            ),
            output_dir=str(call_root),
        )
        return await self._run(workspace, prompt)

    async def run_experiment(
        self,
        workspace: Path,
        task: str,
        limitation_path: Path,
        hypothesis_path: Path,
        dataset_manifest_path: Path,
        experiment_design_path: Path,
    ) -> CodingExecution:
        manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
        asset_paths = []
        for asset in manifest.get("dataset_assets", []):
            for name in ("csv_path", "description_path"):
                if asset.get(name):
                    asset_paths.append(Path(asset[name]))
        read_only_paths = (
            limitation_path,
            hypothesis_path,
            dataset_manifest_path,
            experiment_design_path,
            *asset_paths,
        )
        _assert_read_only_inputs(workspace, read_only_paths)
        library = self.medical_model_library_path.resolve()
        _assert_read_only_inputs(workspace, (library,), require_exists=False)
        logger.info("Medical model library (read-only): path=%s workspace=%s", library, workspace)
        prompt = self.prompts.render(
            "codex_experiment",
            task=task,
            limitation_path=str(limitation_path.resolve()),
            hypothesis_path=str(hypothesis_path.resolve()),
            dataset_manifest_path=str(dataset_manifest_path.resolve()),
            experiment_design_path=str(experiment_design_path.resolve()),
            medical_model_library_path=str(library),
        )
        return await self._run_structured(
            workspace,
            prompt,
            CodingExecution,
            wait_until_complete=True,
        )
