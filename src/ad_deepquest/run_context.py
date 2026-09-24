from __future__ import annotations

from dataclasses import dataclass, field

from .evidence_retriever import FindingRetriever
from .interface_log import InterfaceRecorder
from .models import (
    CanonicalLimitation,
    DataSummary,
    DatasetAsset,
    HypothesisDefinition,
    LimitationDataGate,
    LimitationHypothesisPackage,
)
from .storage import ResearchBuildRepository, RunRepository


@dataclass
class ResearchBuildContext:
    repository: ResearchBuildRepository
    data_summary: DataSummary | None = None
    limitations: list[CanonicalLimitation] = field(default_factory=list)
    packages: list[LimitationHypothesisPackage] = field(default_factory=list)
    gates: list[LimitationDataGate] = field(default_factory=list)


@dataclass(frozen=True)
class HypothesisRunContext:
    repository: RunRepository
    limitation: CanonicalLimitation
    hypothesis: HypothesisDefinition
    dataset_assets: list[DatasetAsset]
    is_top_k: bool


@dataclass
class EvidenceToolContext:
    """Per-audit state for the single, two-query evidence search."""

    top_n: int
    retriever: FindingRetriever
    recorder: InterfaceRecorder
    search_result: dict | None = None
