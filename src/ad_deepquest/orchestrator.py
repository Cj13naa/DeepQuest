from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

from .agents import run_structured_task
from .clients.llm import build_async_openai_client
from .config import AppConfig
from .models import (
    CanonicalLimitation,
    DataSummary,
    HypothesisDefinition,
    HypothesisSet,
    LimitationExtraction,
    LimitationMember,
    LimitationReconciliation,
)
from .pdf_reader import PdfReaderService
from .prompts import PromptRepository

logger = logging.getLogger(__name__)


class ResearchBuilder:
    def __init__(self, config: AppConfig, prompts: PromptRepository) -> None:
        self.config = config
        self.prompts = prompts

    async def extract_limitations(
        self,
        data_summary: DataSummary | None = None,
    ) -> list[LimitationMember]:
        profile = self.config.models.limitation_reader
        reader = PdfReaderService(
            build_async_openai_client(self.config, profile),
            profile,
            self.config,
        )
        pdfs = sorted(self.config.paths.source_reviews_dir.glob("*.pdf"))
        for review_id, path in enumerate(pdfs, 1):
            logger.info(
                "Review mapping: review_id=%s file=%s",
                review_id,
                path.resolve(),
            )
        semaphore = asyncio.Semaphore(self.config.workflow.extraction_concurrency)

        async def extract(index: int, path: Path) -> tuple[int, LimitationExtraction]:
            async with semaphore:
                prompt = self.prompts.render(
                    "limitation_extraction",
                    data_summary_summary=(
                        data_summary.summary if data_summary else ""
                    ),
                    data_summary_pairing=(
                        data_summary.pairing if data_summary else ""
                    ),
                )
                return index, await reader.extract(path, prompt, LimitationExtraction)

        results = await asyncio.gather(*(extract(i, path) for i, path in enumerate(pdfs, 1)))
        members: list[LimitationMember] = []
        for review_id, result in results:
            for candidate in result.limitations:
                members.append(LimitationMember(
                    candidate_id=len(members), review_id=review_id, **candidate.model_dump(),
                ))
        return members

    async def reconcile_limitations(
        self,
        members: list[LimitationMember],
    ) -> list[CanonicalLimitation]:
        result = await run_structured_task(
            "limitation_reconciliation",
            self.prompts.read("limitation_reconciliation_system"),
            self.prompts.render(
                "limitation_reconciliation",
                candidates=json.dumps(
                    [item.model_dump(mode="json") for item in members],
                    ensure_ascii=False,
                    indent=2,
                ),
            ),
            LimitationReconciliation,
            self.config.models.limitation_reconciliation,
            self.config,
        )
        by_id = {item.candidate_id: item for item in members}
        assigned = [value for item in result.limitations for value in item.member_candidate_ids]
        if len(assigned) != len(set(assigned)) or set(assigned) != set(by_id):
            raise ValueError("Reconciliation must assign every candidate exactly once")
        for item in result.limitations:
            member_review_ids = [
                by_id[candidate_id].review_id
                for candidate_id in item.member_candidate_ids
            ]
            if len(member_review_ids) != len(set(member_review_ids)):
                raise ValueError(
                    "Reconciliation cannot merge candidates from the same review: "
                    f"candidate_ids={item.member_candidate_ids}",
                )
            if len(item.member_candidate_ids) != 1:
                continue
            candidate_id = item.member_candidate_ids[0]
            source = by_id[candidate_id]
            changed_fields = [
                field
                for field in (
                    "name",
                    "established_knowledge",
                    "unresolved_phenomenon",
                )
                if getattr(item, field) != getattr(source, field)
            ]
            if changed_fields:
                raise ValueError(
                    "Unmerged reconciliation candidate "
                    f"{candidate_id} rewrote fields: {', '.join(changed_fields)}",
                )
        return [
            CanonicalLimitation(
                limitation_id=f"L{index:03d}",
                name=item.name,
                established_knowledge=item.established_knowledge,
                unresolved_phenomenon=item.unresolved_phenomenon,
                review_ids=sorted({
                    by_id[value].review_id
                    for value in item.member_candidate_ids
                }),
            )
            for index, item in enumerate(result.limitations, 1)
        ]

    async def formulate_hypotheses(
        self,
        limitation: CanonicalLimitation,
    ) -> list[HypothesisDefinition]:
        result = await run_structured_task(
            "hypothesis_generation",
            self.prompts.read("hypothesis_generation_system"),
            self.prompts.render(
                "hypothesis_generation",
                limitation=json.dumps(
                    {
                        "name": limitation.name,
                        "established_knowledge": limitation.established_knowledge,
                        "unresolved_phenomenon": limitation.unresolved_phenomenon,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                max_hypotheses=str(
                    self.config.workflow.max_hypotheses_per_limitation,
                ),
            ),
            HypothesisSet,
            self.config.models.hypothesis_generation,
            self.config,
        )
        return [
            HypothesisDefinition(
                hypothesis_id=f"{limitation.limitation_id}-H{index:02d}",
                limitation_id=limitation.limitation_id,
                **item.model_dump(),
            )
            for index, item in enumerate(result.hypotheses, 1)
        ]
