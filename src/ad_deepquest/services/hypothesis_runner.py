from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from ..audit_agent import AuditAgent
from ..coding_agent import CodingAgent
from ..codex import CodexCommandIdleTimeout
from ..config import AppConfig
from ..models import CodingTaskPlan, HypothesisRunOutcome, ResearchResult
from ..research_agent import ResearchAgent
from ..run_context import HypothesisRunContext
from ..storage import write_json

logger = logging.getLogger(__name__)


class HypothesisRunner:
    """Coordinate scientific rounds and isolated experiment tasks."""

    def __init__(
        self,
        config: AppConfig,
        researcher: ResearchAgent,
        coder: CodingAgent,
        auditor: AuditAgent,
    ) -> None:
        self.config = config
        self.researcher = researcher
        self.coder = coder
        self.auditor = auditor

    async def run(self, context: HypothesisRunContext) -> HypothesisRunOutcome:
        hypothesis = context.hypothesis
        root = context.repository.hypothesis_dir(hypothesis.hypothesis_id)
        outcome = HypothesisRunOutcome(
            hypothesis_id=hypothesis.hypothesis_id,
            is_top_k=context.is_top_k,
        )
        context.repository.update_hypothesis_manifest(
            hypothesis.hypothesis_id,
            status="RUNNING",
            stage="DATA_HANDOFF",
            outcome=outcome.model_dump(mode="json"),
        )
        logger.info(
            "Hypothesis started: hypothesis_id=%s assets=%s top_k=%s",
            hypothesis.hypothesis_id,
            [item.dataset_asset_id for item in context.dataset_assets],
            context.is_top_k,
        )
        stage = "DATA_HANDOFF"
        status = "FAILED"
        try:
            assets = context.dataset_assets
            if not assets or any(asset.status != "AVAILABLE" for asset in assets):
                raise ValueError(
                    "Hypothesis Runner requires available assets from Data Gate",
                )
            outcome.data_handoff = True
            outcome.research_entry = True
            stage = "EXPERIMENT"
            context.repository.update_hypothesis_manifest(
                hypothesis.hypothesis_id,
                stage=stage,
                outcome=outcome.model_dump(mode="json"),
            )
            result = await self._run_agents(context, root)
            write_json(root / "result.json", result)
            outcome.code_completion = (
                result.status == "COMPLETED"
                and self._has_completed_reports(result.report_paths, root)
            )
            if result.status != "COMPLETED":
                status = "RESEARCH_FAILED"
            elif outcome.code_completion:
                status = "COMPLETED"
            else:
                status = "INCOMPLETE_REPORTS"
            context.repository.update_hypothesis_manifest(
                hypothesis.hypothesis_id,
                status=status,
                stage=status,
                result=result.model_dump(mode="json"),
                outcome=outcome.model_dump(mode="json"),
                error=None,
            )
        except Exception as exc:
            logger.exception(
                "Hypothesis failed: hypothesis_id=%s stage=%s",
                hypothesis.hypothesis_id,
                stage,
            )
            context.repository.update_hypothesis_manifest(
                hypothesis.hypothesis_id,
                status="FAILED",
                stage=stage,
                error={"stage": stage, "error": str(exc)},
                outcome=outcome.model_dump(mode="json"),
            )
        context.repository.update_hypothesis_manifest(
            hypothesis.hypothesis_id,
            outcome=outcome.model_dump(mode="json"),
        )
        logger.info(
            "Hypothesis finished: hypothesis_id=%s status=%s "
            "code_completion=%s",
            hypothesis.hypothesis_id,
            status,
            outcome.code_completion,
        )
        return outcome

    async def _run_agents(
        self,
        context: HypothesisRunContext,
        root: Path,
    ) -> ResearchResult:
        input_root = (
            context.repository.root / "inputs" / "hypotheses"
            / context.hypothesis.hypothesis_id
        )
        input_paths = {
            "limitation_path": input_root / "limitation.json",
            "hypothesis_path": input_root / "hypothesis.json",
            "dataset_manifest_path": input_root / "dataset_assets.json",
        }
        limitation_id = getattr(
            context.hypothesis,
            "limitation_id",
            context.hypothesis.hypothesis_id.split("-H", 1)[0],
        )
        design_path = self._initial_experiment_design_path(
            context.hypothesis.hypothesis_id,
            limitation_id,
        )
        if design_path is not None:
            input_paths["experiment_design_path"] = design_path
        csv_paths = [
            Path(asset.csv_path) for asset in context.dataset_assets
            if asset.csv_path
        ]
        research_workspace = root / "research"
        research_session = self.researcher.create_session(
            csv_paths,
            research_workspace,
        )
        logger.info(
            "Experiment agents initialized: hypothesis_id=%s "
            "research_context=persistent task_contexts=isolated",
            context.hypothesis.hypothesis_id,
        )
        plan = await self.researcher.create_plan(research_session, input_paths)

        total_rounds = 1 + self.config.workflow.max_scientific_followups
        task_limit = self.config.workflow.experiment_task_concurrency
        report_paths: list[str] = []
        completed_rounds: list[dict[str, Any]] = []
        last_result_summary = ""
        for round_index in range(1, total_rounds + 1):
            round_id = f"R{round_index:03d}"
            round_root = root / "rounds" / round_id
            write_json(round_root / "plan.json", plan)
            design_path = round_root / "experiment_design.md"
            design_path.write_text(plan.experiment_design + "\n", encoding="utf-8")
            round_manifest = self._round_dataset_manifest(
                research_workspace,
                round_root,
                round_id,
            )
            logger.info(
                "Scientific round started: hypothesis_id=%s round_id=%s "
                "tasks=%s concurrency=%s",
                context.hypothesis.hypothesis_id,
                round_id,
                len(plan.coding_tasks),
                min(len(plan.coding_tasks), task_limit),
            )
            semaphore = asyncio.Semaphore(task_limit)
            gathered = await asyncio.gather(*[
                self._run_task(
                    semaphore=semaphore,
                    hypothesis_id=context.hypothesis.hypothesis_id,
                    round_id=round_id,
                    task_index=index,
                    task=task,
                    input_paths={
                        **input_paths,
                        "dataset_manifest_path": round_manifest,
                    },
                    design_path=design_path,
                    round_root=round_root,
                )
                for index, task in enumerate(plan.coding_tasks, start=1)
            ], return_exceptions=True)
            task_errors = [
                item for item in gathered if isinstance(item, Exception)
            ]
            task_results = [item for item in gathered if isinstance(item, dict)]
            completed = [
                item for item in task_results if item["status"] == "COMPLETED"
            ]
            failed = [
                item for item in task_results if item["status"] == "FAILED"
            ]
            report_paths.extend(item["report_path"] for item in completed)
            logger.info(
                "Scientific round tasks terminal: hypothesis_id=%s "
                "round_id=%s completed=%s failed=%s",
                context.hypothesis.hypothesis_id,
                round_id,
                len(completed),
                len(failed),
            )
            if task_errors:
                write_json(round_root / "result.json", {
                    "round_id": round_id,
                    "status": "UNRESOLVED",
                    "tasks": task_results,
                    "errors": [str(error) for error in task_errors],
                })
                raise task_errors[0]
            round_status = (
                "COMPLETED" if not failed
                else "PARTIAL" if completed
                else "FAILED"
            )
            if not completed:
                write_json(round_root / "result.json", {
                    "round_id": round_id,
                    "status": round_status,
                    "tasks": task_results,
                    "errors": [],
                })
                if not report_paths:
                    return ResearchResult(
                        status="FAILED",
                        result_summary="All Coding Tasks failed before a verified report was produced.",
                    )
                conclusion = await self.researcher.conclude(
                    research_session,
                    input_paths,
                    completed_rounds,
                )
                return ResearchResult(
                    status="COMPLETED",
                    terminal_action="ACCEPT",
                    result_summary=(
                        last_result_summary
                        or "The conclusion uses previously completed Task reports."
                    ),
                    final_claim=conclusion.final_claim,
                    report_paths=report_paths,
                )
            research_view = self._research_view(completed)
            research_view["round_id"] = round_id
            completed_rounds.append({
                "round_id": round_id,
                "tasks": research_view["tasks"],
            })
            decision = await self.researcher.decide(
                research_session,
                round_index,
                research_view,
                round_index == total_rounds,
            )
            decision_payload = {
                "action": decision.action,
                "result_summary": decision.result_summary,
            }
            last_result_summary = decision.result_summary
            if decision.action == "REVISE":
                if round_index == total_rounds:
                    raise ValueError(
                        "Research Agent cannot revise after the final round",
                    )
                decision_payload["next_round_id"] = f"R{round_index + 1:03d}"
            write_json(round_root / "result.json", {
                "round_id": round_id,
                "status": round_status,
                "tasks": task_results,
                "errors": [],
                "decision": decision_payload,
            })
            if decision.action == "ACCEPT":
                if not report_paths:
                    return ResearchResult(
                        status="FAILED",
                        result_summary=decision.result_summary,
                    )
                conclusion = await self.researcher.conclude(
                    research_session,
                    input_paths,
                    completed_rounds,
                )
                return ResearchResult(
                    status="COMPLETED",
                    terminal_action=decision.action,
                    result_summary=decision.result_summary,
                    final_claim=conclusion.final_claim,
                    report_paths=report_paths,
                )
            plan = decision.next_plan
            if plan is None:
                raise ValueError("REVISE requires next_plan")
        raise RuntimeError("Research loop ended without a terminal decision")

    def _initial_experiment_design_path(
        self,
        hypothesis_id: str,
        limitation_id: str,
    ) -> Path | None:
        paths = getattr(self.config, "paths", None)
        design_root = getattr(paths, "experiment_design_dir", None)
        if design_root is None:
            return None
        candidates = [
            design_root / hypothesis_id / "experiment_design.md",
            design_root / limitation_id / "experiment_design.md",
            design_root / limitation_id.removeprefix("L")
            / "experiment_design" / "experiment_design.md",
            design_root / hypothesis_id / "experiment_design.zh.md",
            design_root / limitation_id / "experiment_design.zh.md",
            design_root / f"{hypothesis_id}.md",
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        raise FileNotFoundError(
            "No initial experiment design found for "
            f"{hypothesis_id} under {design_root}",
        )

    async def _run_task(
        self,
        *,
        semaphore: asyncio.Semaphore,
        hypothesis_id: str,
        round_id: str,
        task_index: int,
        task: CodingTaskPlan,
        input_paths: dict[str, Path],
        design_path: Path,
        round_root: Path,
    ) -> dict[str, Any]:
        task_id = f"T{task_index:03d}"
        task_root = round_root / task_id
        task_path = task_root / "task.md"
        task_path.parent.mkdir(parents=True, exist_ok=True)
        task_path.write_text(
            f"# {task.task_name}\n\n{task.work_plan}\n",
            encoding="utf-8",
        )
        workspace = task_root / "workspace"
        audit_session = self.auditor.create_session(task_root / "audit")
        current_task = task.work_plan
        previous_audit_message = None
        coding_call = 0
        audit_call = 0
        technical_revisions = 0
        try:
            async with semaphore:
                logger.info(
                    "Experiment task started: hypothesis_id=%s round_id=%s "
                    "task_id=%s task_name=%s",
                    hypothesis_id,
                    round_id,
                    task_id,
                    task.task_name,
                )
                while True:
                    coding_call += 1
                    coding_root = (
                        task_root / "calls" / f"coding_{coding_call:03d}"
                    )
                    execution = await self.coder.run(
                        input_paths,
                        design_path,
                        current_task,
                        workspace,
                        coding_root,
                        f"{round_id}-{task_id}-CODING-C{coding_call:03d}",
                    )
                    allowed_files = [
                        design_path,
                        task_path,
                        *sorted(
                            path for path in workspace.rglob("*")
                            if path.is_file()
                            and path.suffix.lower() in {".py", ".md"}
                        ),
                    ]
                    audit_call += 1
                    audit_root = (
                        task_root / "calls" / f"audit_{audit_call:03d}"
                    )
                    audit = await self.auditor.review(
                        audit_session,
                        f"{round_id}-{task_id}-AUDIT-C{audit_call:03d}",
                        design_path,
                        task_path,
                        execution.summary,
                        allowed_files,
                        audit_root,
                        previous_audit_message,
                    )
                    report_path = workspace / "experiment_report.md"
                    code_exists = any(workspace.rglob("*.py"))
                    if (
                        audit.target == "RESEARCH"
                        and report_path.is_file()
                        and code_exists
                    ):
                        result = {
                            "task_id": task_id,
                            "task_name": task.task_name,
                            "status": "COMPLETED",
                            "report_path": str(report_path.resolve()),
                            "audit_message": audit.message,
                        }
                        write_json(task_root / "result.json", result)
                        logger.info(
                            "Experiment task completed: hypothesis_id=%s "
                            "round_id=%s task_id=%s coding_calls=%s "
                            "audit_calls=%s",
                            hypothesis_id,
                            round_id,
                            task_id,
                            coding_call,
                            audit_call,
                        )
                        return result
                    technical_revisions += 1
                    limit = self.config.workflow.technical_retry_limit
                    if limit is not None and technical_revisions > limit:
                        raise RuntimeError(
                            "Audit-directed coding retry limit reached",
                        )
                    if audit.target == "RESEARCH":
                        previous_audit_message = (
                            "Create at least one Python file and "
                            "workspace/experiment_report.md before completion."
                        )
                    else:
                        previous_audit_message = audit.message
                    current_task = previous_audit_message
                    logger.info(
                        "Audit feedback injected into Coding Agent: "
                        "hypothesis_id=%s round_id=%s task_id=%s retry=%s",
                        hypothesis_id,
                        round_id,
                        task_id,
                        technical_revisions,
                    )
        except CodexCommandIdleTimeout:
            logger.exception(
                "Experiment task command state is unresolved; blocking "
                "round handoff: hypothesis_id=%s round_id=%s task_id=%s",
                hypothesis_id,
                round_id,
                task_id,
            )
            raise
        except Exception as exc:
            logger.exception(
                "Experiment task failed: hypothesis_id=%s round_id=%s "
                "task_id=%s",
                hypothesis_id,
                round_id,
                task_id,
            )
            result = {
                "task_id": task_id,
                "task_name": task.task_name,
                "status": "FAILED",
                "error": str(exc),
            }
            write_json(task_root / "result.json", result)
            return result

    @staticmethod
    def _round_dataset_manifest(
        research_workspace: Path,
        round_root: Path,
        round_id: str,
    ) -> Path:
        calls_root = research_workspace / "analyst" / "calls"
        datasets = sorted(calls_root.glob("call_*/round_dataset.csv"))
        if not datasets:
            raise RuntimeError(
                "Research Agent must call Dataset Analyst before planning a round",
            )
        dataset_path = datasets[-1].resolve()
        description_path = dataset_path.with_name("response.md")
        if not description_path.is_file():
            raise FileNotFoundError(description_path)
        manifest_path = round_root / "dataset_assets.json"
        write_json(manifest_path, {
            "dataset_assets": [{
                "dataset_asset_id": f"{round_id}_shared",
                "csv_path": str(dataset_path),
                "description_path": str(description_path.resolve()),
            }],
        })
        return manifest_path

    @staticmethod
    def _research_view(task_results: list[dict[str, Any]]) -> dict[str, Any]:
        tasks = []
        for result in task_results:
            item = {
                "task_id": result["task_id"],
                "task_name": result["task_name"],
                "status": result["status"],
            }
            if result["status"] == "COMPLETED":
                item["report"] = Path(result["report_path"]).read_text(
                    encoding="utf-8",
                    errors="replace",
                )
            else:
                item["error"] = result["error"]
            tasks.append(item)
        return {"tasks": tasks}

    @staticmethod
    def _has_completed_reports(paths: list[str], root: Path) -> bool:
        if not paths:
            return False
        root = root.resolve()
        for value in paths:
            path = Path(value).resolve()
            if (
                not path.is_relative_to(root)
                or path.name != "experiment_report.md"
                or not path.is_file()
            ):
                return False
        return True
