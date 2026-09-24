from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from ..config import AppConfig
from ..data_curator import DataCurator
from ..interface_log import InterfaceRecorder
from ..models import (
    CanonicalLimitation,
    DataSummary,
    LimitationHypothesisPackage,
    LimitationMember,
)
from ..run_context import ResearchBuildContext
from ..storage import ResearchBuildRepository, read_model, write_json

if TYPE_CHECKING:
    from ..orchestrator import ResearchBuilder
    from .hypothesis_ranker import HypothesisRanker

logger = logging.getLogger(__name__)


class ResearchBuildService:
    """Build and persist the complete hypothesis-ranking research space."""

    def __init__(
        self,
        config: AppConfig,
        builder: ResearchBuilder,
        curator: DataCurator,
        ranker: HypothesisRanker,
    ) -> None:
        self.config = config
        self.builder = builder
        self.curator = curator
        self.ranker = ranker

    async def build(
        self,
        build_id: str | None = None,
    ) -> ResearchBuildRepository:
        repository = ResearchBuildRepository.create(
            self.config.paths.research_builds_dir,
            build_id,
        )
        context = ResearchBuildContext(repository=repository)
        recorder = InterfaceRecorder(repository.root / "interfaces", logger)
        try:
            await self._build_data_summary(context, recorder)
            self._save_review_manifest(repository)
            if self.config.paths.limitation_result_path is None:
                members = await self._extract_limitations(context, recorder)
                await self._reconcile_limitations(context, members, recorder)
            else:
                self._import_limitations(context, recorder)
            await self._build_hypotheses(context, recorder)
            await self._gate_limitations(context, recorder)
            self._prepare_research_assets(context, recorder)
            await self._rank_hypotheses(context, recorder)
            self._save_metrics(context)
            repository.finish()
            logger.info("Research Build completed: %s", repository.build_id)
            return repository
        except Exception:
            repository.finish("FAILED")
            logger.exception("Research Build failed: %s", repository.build_id)
            raise

    async def _build_data_summary(
        self,
        context: ResearchBuildContext,
        recorder: InterfaceRecorder,
    ) -> None:
        repository = context.repository
        source_path = self.config.paths.data_summary_path
        if source_path is None and self.config.paths.limitation_result_path:
            candidate = self.config.paths.limitation_result_path / "data_summary.json"
            if candidate.is_file():
                source_path = candidate
        if source_path is None:
            context.data_summary = await self.curator.summarize_data(
                repository.data_summary_workspace,
            )
            input_value = {
                "tables_dir": str(self.config.paths.oasis_tables_dir),
                "image_root": str(self.config.paths.image_root),
            }
        else:
            context.data_summary = read_model(source_path, DataSummary)
            input_value = {"data_summary_path": str(source_path)}
            logger.info("Loaded configured Data Summary: %s", source_path)
        repository.save_data_summary(context.data_summary)
        recorder.record(
            "data_summary",
            input_value,
            {"data_summary_path": str(repository.data_summary_path)},
        )

    async def _extract_limitations(
        self,
        context: ResearchBuildContext,
        recorder: InterfaceRecorder,
    ) -> list[LimitationMember]:
        if context.data_summary is None:
            raise ValueError("Data Summary is required before limitation extraction")
        members = await self.builder.extract_limitations(context.data_summary)
        write_json(
            context.repository.root / "limitations" / "extraction" / "output.json",
            members,
        )
        recorder.record(
            "limitation_extraction",
            {
                "source_reviews_dir": str(self.config.paths.source_reviews_dir),
                "data_summary_ref": "data_summary.json",
            },
            [item.model_dump(mode="json") for item in members],
        )
        return members

    async def _reconcile_limitations(
        self,
        context: ResearchBuildContext,
        members: list[LimitationMember],
        recorder: InterfaceRecorder,
    ) -> None:
        root = context.repository.root / "limitations" / "reconciliation"
        write_json(root / "input.json", members)
        context.limitations = await self.builder.reconcile_limitations(members)
        write_json(root / "output.json", context.limitations)
        for limitation in context.limitations:
            context.repository.save_limitation(limitation)
        recorder.record(
            "limitation_reconciliation",
            [item.model_dump(mode="json") for item in members],
            [item.model_dump(mode="json") for item in context.limitations],
        )

    async def _build_hypotheses(
        self,
        context: ResearchBuildContext,
        recorder: InterfaceRecorder,
    ) -> None:
        for limitation in context.limitations:
            logger.info(
                "Hypothesis generation started: limitation_id=%s",
                limitation.limitation_id,
            )
            hypotheses = await self.builder.formulate_hypotheses(limitation)
            limit = self.config.workflow.max_hypotheses_per_limitation
            if len(hypotheses) > limit:
                raise ValueError(
                    "Hypothesis count exceeds configured limit: "
                    f"limitation_id={limitation.limitation_id} "
                    f"count={len(hypotheses)} limit={limit}",
                )
            package = LimitationHypothesisPackage(
                limitation=limitation,
                hypotheses=hypotheses,
            )
            context.packages.append(package)
            context.repository.save_package(package)
            recorder.record(
                "hypothesis_generation",
                limitation.model_dump(mode="json"),
                [item.model_dump(mode="json") for item in hypotheses],
            )
            logger.info(
                "Hypothesis generation finished: limitation_id=%s count=%s",
                limitation.limitation_id,
                len(hypotheses),
            )

    async def _gate_limitations(
        self,
        context: ResearchBuildContext,
        recorder: InterfaceRecorder,
    ) -> None:
        if context.data_summary is None:
            raise ValueError("Data Summary is required before Data Curator")
        for package in context.packages:
            limitation_id = package.limitation.limitation_id
            root = context.repository.limitation_dir(limitation_id)
            input_value = {
                "data_summary_ref": "data_summary.json",
                "limitation": package.limitation.model_dump(mode="json"),
                "hypotheses": [
                    item.model_dump(mode="json")
                    for item in package.hypotheses
                ],
            }
            write_json(root / "data_gate" / "input.json", input_value)
            logger.info("Data gate started: limitation_id=%s", limitation_id)
            gate = await self.curator.gate_limitation(
                package,
                context.repository.data_summary_path,
                root / "data_curator_workspace",
            )
            context.gates.append(gate)
            context.repository.save_gate(gate)
            gate_output = gate.model_dump(mode="json")
            descriptions = {
                item.hypothesis_id: item.hypothesis
                for item in package.hypotheses
            }
            for result in gate_output["hypothesis_results"]:
                result["description"] = descriptions[result["hypothesis_id"]]
            recorder.record(
                "limitation_data_gate",
                input_value,
                gate_output,
            )
            supported = gate.available_hypothesis_ids
            logger.info(
                "Data gate finished: limitation_id=%s supported=%s "
                "unsupported=%s",
                limitation_id,
                len(supported),
                len(package.hypotheses) - len(supported),
            )

    def _prepare_research_assets(
        self,
        context: ResearchBuildContext,
        recorder: InterfaceRecorder,
    ) -> None:
        assets_by_id = {
            item.dataset_asset_id: item
            for item in self.curator.resume.load()
        }
        packages_by_id = {
            item.limitation.limitation_id: item
            for item in context.packages
        }
        required_asset_ids = {
            reference.dataset_asset_id
            for gate in context.gates
            for result in gate.hypothesis_results
            if result.availability == "AVAILABLE"
            for reference in result.assets
        }
        self.curator.plan_image_preprocessing([
            assets_by_id[asset_id]
            for asset_id in sorted(required_asset_ids)
        ])
        for gate in context.gates:
            package = packages_by_id[gate.limitation_id]
            hypotheses_by_id = {
                item.hypothesis_id: item
                for item in package.hypotheses
            }
            for result in gate.hypothesis_results:
                if result.availability != "AVAILABLE":
                    continue
                try:
                    source_assets = [
                        assets_by_id[item.dataset_asset_id]
                        for item in result.assets
                    ]
                except KeyError as exc:
                    raise FileNotFoundError(
                        "Dataset Asset is missing from Resume: "
                        f"{exc.args[0]}",
                    ) from exc
                hypothesis = hypotheses_by_id[result.hypothesis_id]
                workspace = (
                    context.repository.limitation_dir(gate.limitation_id)
                    / "data_preparation" / hypothesis.hypothesis_id
                    / "research_assets"
                )
                logger.info(
                    "Research asset preparation started: hypothesis_id=%s "
                    "assets=%s",
                    hypothesis.hypothesis_id,
                    [item.dataset_asset_id for item in source_assets],
                )
                prepared = self.curator.prepare_research_assets(
                    source_assets,
                    workspace,
                )
                context.repository.save_research_assets(
                    gate.limitation_id,
                    hypothesis.hypothesis_id,
                    prepared,
                )
                recorder.record(
                    "research_asset_preparation",
                    {
                        "hypothesis": hypothesis.model_dump(mode="json"),
                        "source_dataset_asset_ids": [
                            item.dataset_asset_id for item in source_assets
                        ],
                    },
                    [item.model_dump(mode="json") for item in prepared],
                )
                logger.info(
                    "Research asset preparation finished: hypothesis_id=%s "
                    "assets=%s",
                    hypothesis.hypothesis_id,
                    [item.dataset_asset_id for item in prepared],
                )

    async def _rank_hypotheses(
        self,
        context: ResearchBuildContext,
        recorder: InterfaceRecorder,
    ) -> None:
        gate_by_id = {item.limitation_id: item for item in context.gates}
        eligible: list[LimitationHypothesisPackage] = []
        for package in context.packages:
            limitation_id = package.limitation.limitation_id
            gate = gate_by_id[limitation_id]
            supported = gate.available_hypothesis_ids
            for hypothesis in package.hypotheses:
                if hypothesis.hypothesis_id in supported:
                    eligible.append(package.model_copy(update={
                        "hypotheses": [hypothesis],
                    }))
        write_json(
            context.repository.root / "ranking" / "input.json",
            eligible,
        )
        logger.info(
            "Hypothesis ranking started: candidates=%s rounds=%s "
            "concurrency=%s k_factor=%s top_k=%s",
            len(eligible),
            self.config.workflow.ranking_rounds,
            self.config.workflow.ranking_concurrency,
            self.config.workflow.ranking_k_factor,
            self.config.workflow.top_k,
        )
        ranking = await self.ranker.rank(
            eligible,
            recorder,
            context.repository.root / "ranking",
        )
        context.repository.save_ranking(ranking)
        recorder.record(
            "hypothesis_ranking_aggregation",
            {
                "eligible_hypothesis_ids": [
                    item.hypotheses[0].hypothesis_id for item in eligible
                ],
                "ranking_rounds": self.config.workflow.ranking_rounds,
                "ranking_concurrency": (
                    self.config.workflow.ranking_concurrency
                ),
                "ranking_k_factor": self.config.workflow.ranking_k_factor,
                "top_k": self.config.workflow.top_k,
            },
            ranking.model_dump(mode="json"),
        )
        logger.info(
            "Hypothesis ranking finished: ranked=%s top_k=%s",
            len(ranking.records),
            ranking.top_k_hypothesis_ids,
        )

    def _import_limitations(
        self,
        context: ResearchBuildContext,
        recorder: InterfaceRecorder,
    ) -> None:
        source = self.config.paths.limitation_result_path
        if source is None:
            raise ValueError("limitation_result_path is required")
        old_paths = sorted((source / "limitations" / "canonical").glob("*.json"))
        new_paths = sorted((source / "limitations" / "items").glob("*/limitation.json"))
        paths = old_paths or new_paths
        if not paths:
            raise FileNotFoundError(f"No canonical limitations found: {source}")
        context.limitations = [
            read_model(path, CanonicalLimitation)
            for path in paths
        ]
        for limitation in context.limitations:
            context.repository.save_limitation(limitation)
        recorder.record(
            "limitation_import",
            {"limitation_result_path": str(source.resolve())},
            [item.model_dump(mode="json") for item in context.limitations],
        )

    def _save_review_manifest(self, repository: ResearchBuildRepository) -> None:
        reviews = [
            {"review_id": index, "pdf_path": str(path.resolve())}
            for index, path in enumerate(
                sorted(self.config.paths.source_reviews_dir.glob("*.pdf")),
                1,
            )
        ]
        write_json(repository.root / "sources" / "review_manifest.json", reviews)
        for review in reviews:
            logger.info(
                "Review mapping: review_id=%s pdf_path=%s",
                review["review_id"],
                review["pdf_path"],
            )

    @staticmethod
    def _save_metrics(context: ResearchBuildContext) -> None:
        results = [
            result
            for gate in context.gates
            for result in gate.hypothesis_results
        ]
        available = [
            result for result in results
            if result.availability == "AVAILABLE"
        ]
        unavailable = [
            result for result in results
            if result.availability == "UNAVAILABLE"
        ]
        asset_references = [
            reference
            for result in available
            for reference in result.assets
        ]
        reused_available = sum(item.reused for item in asset_references)
        reused_unavailable = sum(item.reused for item in unavailable)
        assets_or_failures = len(asset_references) + len(unavailable)
        write_json(context.repository.root / "metrics.json", {
            "canonical_limitations": len(context.limitations),
            "generated_hypotheses": sum(
                len(item.hypotheses) for item in context.packages
            ),
            "data_supported_limitations": sum(
                bool(gate.available_hypothesis_ids)
                for gate in context.gates
            ),
            "data_unsupported_limitations": sum(
                not gate.available_hypothesis_ids
                for gate in context.gates
            ),
            "available_dataset_asset_references": len(asset_references),
            "unavailable_hypotheses": len(unavailable),
            "reused_dataset_asset_references": (
                reused_available + reused_unavailable
            ),
            "resume_reuse_rate": (
                (reused_available + reused_unavailable) / assets_or_failures
                if assets_or_failures else None
            ),
            "negative_resume_hits": reused_unavailable,
        })
