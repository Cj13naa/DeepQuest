from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class LimitationCandidate(BaseModel):
    name: str
    established_knowledge: str
    unresolved_phenomenon: str


class LimitationExtraction(BaseModel):
    limitations: list[LimitationCandidate] = Field(default_factory=list)


class LimitationMember(LimitationCandidate):
    candidate_id: int
    review_id: int


class ReconciledLimitation(LimitationCandidate):
    member_candidate_ids: list[int] = Field(min_length=1)


class LimitationReconciliation(BaseModel):
    limitations: list[ReconciledLimitation]


class HypothesisDraft(BaseModel):
    hypothesis: str


class HypothesisSet(BaseModel):
    hypotheses: list[HypothesisDraft] = Field(min_length=1, max_length=5)


class CanonicalLimitation(LimitationCandidate):
    limitation_id: str
    review_ids: list[int]


class HypothesisDefinition(HypothesisDraft):
    hypothesis_id: str
    limitation_id: str


class LimitationHypothesisPackage(BaseModel):
    limitation: CanonicalLimitation
    hypotheses: list[HypothesisDefinition] = Field(min_length=1)


class NewAvailableDatasetAssetDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: Literal["NEW"]
    description: str = Field(min_length=1)
    csv_new_path: str = Field(min_length=1)


class ResumeDatasetAssetDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: Literal["RESUME"]
    dataset_asset_id: str = Field(min_length=1)


AvailableDatasetAssetDraft = (
    NewAvailableDatasetAssetDraft
    | ResumeDatasetAssetDraft
)


class NewUnavailableDatasetAssetDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: Literal["NEW"]
    description: str = Field(min_length=1)


UnavailableDatasetAssetDraft = (
    NewUnavailableDatasetAssetDraft
    | ResumeDatasetAssetDraft
)


class AvailableHypothesisDataAssignmentDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hypothesis_id: str
    assets: list[AvailableDatasetAssetDraft] = Field(min_length=1)


class UnavailableHypothesisDataAssignmentDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hypothesis_id: str
    failure: UnavailableDatasetAssetDraft


HypothesisDataAssignmentDraft = (
    AvailableHypothesisDataAssignmentDraft
    | UnavailableHypothesisDataAssignmentDraft
)


class LimitationDataGateDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    assignments: list[HypothesisDataAssignmentDraft] = Field(min_length=1)


class DatasetAssetReference(BaseModel):
    dataset_asset_id: str
    reused: bool


class AvailableHypothesisDataGate(BaseModel):
    hypothesis_id: str
    availability: Literal["AVAILABLE"]
    assets: list[DatasetAssetReference] = Field(min_length=1)


class UnavailableHypothesisDataGate(BaseModel):
    hypothesis_id: str
    availability: Literal["UNAVAILABLE"]
    unavailable_asset_id: str
    reused: bool


HypothesisDataGate = Annotated[
    AvailableHypothesisDataGate | UnavailableHypothesisDataGate,
    Field(discriminator="availability"),
]


class LimitationDataGate(BaseModel):
    limitation_id: str
    hypothesis_results: list[HypothesisDataGate]

    @property
    def available_hypothesis_ids(self) -> set[str]:
        return {
            result.hypothesis_id
            for result in self.hypothesis_results
            if result.availability == "AVAILABLE"
        }


RankingAlias = Literal["A", "B", "C", "D", "E"]


class GroupwiseRankingJudgment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ranking: list[RankingAlias] = Field(min_length=5, max_length=5)


class HypothesisRankingRecord(BaseModel):
    hypothesis_id: str
    limitation_id: str
    rank: int = Field(gt=0)
    elo: float
    appearances: int = Field(ge=0)
    is_top_k: bool = False


class HypothesisRanking(BaseModel):
    records: list[HypothesisRankingRecord]
    top_k_hypothesis_ids: list[str]


class DataSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str
    pairing: str
    linkage: str



class DatasetAsset(BaseModel):
    dataset_asset_id: str
    description: str
    csv_path: str | None = None
    status: Literal["AVAILABLE", "UNAVAILABLE"] = "AVAILABLE"

    @model_validator(mode="after")
    def validate_availability(self) -> "DatasetAsset":
        if self.status == "AVAILABLE" and not self.csv_path:
            raise ValueError("Available dataset asset requires csv_path")
        if self.status == "UNAVAILABLE" and self.csv_path:
            raise ValueError("Unavailable dataset asset cannot have csv_path")
        return self


class ResearchResult(BaseModel):
    status: Literal["COMPLETED", "FAILED"]
    terminal_action: Literal["ACCEPT"] | None = None
    result_summary: str
    final_claim: str | None = None
    report_paths: list[str] = Field(default_factory=list)


class CodingTaskPlan(BaseModel):
    task_name: str = Field(min_length=1)
    work_plan: str = Field(min_length=1)


class ExperimentPlan(BaseModel):
    experiment_design: str = Field(min_length=1)
    coding_tasks: list[CodingTaskPlan] = Field(min_length=1, max_length=3)


class CodingExecution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=1)


class ExperimentAudit(BaseModel):
    target: Literal["CODING", "RESEARCH"]
    message: str = Field(min_length=1)


class ResearchDecision(BaseModel):
    action: Literal["ACCEPT", "REVISE"]
    result_summary: str
    next_plan: ExperimentPlan | None = None

    @model_validator(mode="after")
    def validate_revision(self) -> "ResearchDecision":
        if self.action == "REVISE" and self.next_plan is None:
            raise ValueError("REVISE requires next_plan")
        if self.action != "REVISE" and self.next_plan is not None:
            raise ValueError("Only REVISE can include next_plan")
        return self


class ResearchConclusion(BaseModel):
    final_claim: str | None = None


class FindingCard(BaseModel):
    finding_id: str
    paper_id: str
    scientific_finding: str
    evidence_boundary: str = ""
    source_text: str = ""


class FindingDraft(BaseModel):
    scientific_finding: str
    evidence_boundary: str = ""
    source_text: str = ""


class FindingExtraction(BaseModel):
    findings: list[FindingDraft] = Field(default_factory=list)


class EvidenceAudit(BaseModel):
    relation: Literal["REDISCOVERY", "EXTENSION", "CANDIDATE_NEW_WITHIN_CORPUS", "UNCERTAIN"]
    matched_finding_ids: list[str] = Field(default_factory=list)


class HypothesisRunOutcome(BaseModel):
    hypothesis_id: str
    is_top_k: bool
    data_handoff: bool = False
    research_entry: bool = False
    code_completion: bool = False
