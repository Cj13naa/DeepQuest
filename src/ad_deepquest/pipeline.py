from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

from .config import AppConfig
from .models import (
    CanonicalLimitation,
    DatasetAsset,
    HypothesisDefinition,
    HypothesisRunOutcome,
)
from .run_context import HypothesisRunContext
from .services.hypothesis_runner import HypothesisRunner
from .storage import ResearchBuildRepository, RunRepository, write_json

logger = logging.getLogger(__name__)


class RunCoordinator:
    """Execute the configured ranked-hypothesis subset."""

    def __init__(self, config: AppConfig, runner: HypothesisRunner) -> None:
        self.config = config
        self.runner = runner

    async def run(
        self,
        build: ResearchBuildRepository,
        run_id: str | None = None,
        limitation_ids: set[str] | None = None,
        hypothesis_ids: set[str] | None = None,
    ) -> Path:
        if limitation_ids is not None and hypothesis_ids is not None:
            raise ValueError(
                "Specify limitation_ids or hypothesis_ids, not both",
            )
        ranking = build.load_ranking()
        top_k_ids = set(ranking.top_k_hypothesis_ids)
        planned = self._execution_inputs(build)
        requested_ids = (
            hypothesis_ids
            if hypothesis_ids is not None
            else limitation_ids
        )
        if requested_ids is not None:
            executable_ids = {
                item[1].hypothesis_id if hypothesis_ids is not None
                else item[1].limitation_id
                for item in planned
            }
            missing = requested_ids - executable_ids
            if missing:
                raise ValueError(
                    "Requested items are not executable in this "
                    f"Research Build: {sorted(missing)}",
                )
            planned = [
                item for item in planned
                if (
                    item[1].hypothesis_id if hypothesis_ids is not None
                    else item[1].limitation_id
                ) in requested_ids
            ]
        elif self.config.workflow.only_run_top_k:
            planned = [
                item for item in planned
                if item[1].hypothesis_id in top_k_ids
            ]
        hypotheses = [item[1] for item in planned]
        planned_hypothesis_ids = [
            item.hypothesis_id for item in hypotheses
        ]
        logger.info(
            "Run plan: build_id=%s hypotheses=%s top_k_hypotheses=%s "
            "only_run_top_k=%s selected_limitations=%s "
            "selected_hypotheses=%s",
            build.build_id,
            len(hypotheses),
            ranking.top_k_hypothesis_ids,
            self.config.workflow.only_run_top_k,
            sorted(limitation_ids) if limitation_ids is not None else None,
            sorted(hypothesis_ids) if hypothesis_ids is not None else None,
        )
        repository = RunRepository.create(
            self.config.paths.runs_dir,
            build.build_id,
            run_id,
        )
        try:
            repository.update(
                stage="MATERIALIZING_INPUTS",
                hypothesis_ids=planned_hypothesis_ids,
                top_k_hypothesis_ids=ranking.top_k_hypothesis_ids,
            )
            repository.materialize_build(build)
            for limitation, hypothesis, assets in planned:
                repository.materialize_hypothesis(
                    limitation,
                    hypothesis,
                    assets,
                    hypothesis.hypothesis_id in top_k_ids,
                )

            repository.update(stage="EXECUTION")
            outcomes: list[HypothesisRunOutcome] = []
            for limitation, hypothesis, assets in planned:
                context = HypothesisRunContext(
                    repository=repository,
                    limitation=limitation,
                    hypothesis=hypothesis,
                    dataset_assets=assets,
                    is_top_k=hypothesis.hypothesis_id in top_k_ids,
                )
                outcomes.append(await self.runner.run(context))
            metrics = self._metrics(outcomes)
            write_json(repository.root / "metrics.json", metrics)
            repository.update(stage="COMPLETED", status="COMPLETED")
            logger.info(
                "Run completed: %s\nMetrics: %s",
                repository.relative_run_path,
                metrics,
            )
            return repository.root
        except Exception:
            repository.update(status="FAILED")
            logger.exception("Run failed: %s", repository.relative_run_path)
            raise

    def _execution_inputs(
        self,
        build: ResearchBuildRepository,
    ) -> list[
        tuple[CanonicalLimitation, HypothesisDefinition, list[DatasetAsset]]
    ]:
        planned = []
        for package in build.load_ranked_hypothesis_packages():
            for hypothesis in package.hypotheses:
                assets = build.load_research_assets(
                    hypothesis.limitation_id,
                    hypothesis.hypothesis_id,
                )
                planned.append((package.limitation, hypothesis, assets))
        return planned

    @classmethod
    def _metrics(cls, outcomes: list[HypothesisRunOutcome]) -> dict:
        return {
            "full": cls._metric_group(outcomes),
            "top_k": cls._metric_group([
                item for item in outcomes if item.is_top_k
            ]),
        }

    @staticmethod
    def _metric_group(outcomes: list[HypothesisRunOutcome]) -> dict:
        counters = Counter()
        for item in outcomes:
            counters["planned_hypotheses"] += 1
            counters["data_handoffs"] += int(item.data_handoff)
            counters["research_entries"] += int(item.research_entry)
            counters["code_completions"] += int(item.code_completion)
        planned = counters["planned_hypotheses"]
        entered = counters["research_entries"]
        return {
            "planned_hypotheses": planned,
            "data_handoff_rate": (
                counters["data_handoffs"] / planned if planned else None
            ),
            "code_completion_rate": (
                counters["code_completions"] / entered if entered else None
            ),
        }
