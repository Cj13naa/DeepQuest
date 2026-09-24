from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator


class ModelProfile(BaseModel):
    model: str
    context_size: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)
    temperature: float | None = None
    reasoning_effort: Literal[
        "none", "minimal", "low", "medium", "high", "xhigh", "max",
    ] | None = None
    timeout_seconds: float = Field(gt=0)


class PathsConfig(BaseModel):
    source_reviews_dir: Path
    finding_papers_dir: Path | None = None
    oasis_tables_dir: Path
    image_root: Path
    preprocessed_image_root: Path | None = None
    medical_model_library_path: Path | None = None
    data_summary_path: Path | None = None
    limitation_result_path: Path | None = None
    runs_dir: Path
    data_resume_dir: Path
    research_builds_dir: Path | None = None
    evidence_corpus_dir: Path | None = None
    experiment_design_dir: Path | None = None

    @model_validator(mode="after")
    def resolve_persistent_paths(self) -> "PathsConfig":
        self.research_builds_dir = self.research_builds_dir or self.runs_dir.parent / "persistent/research_builds"
        self.medical_model_library_path = (
            self.medical_model_library_path
            or self.runs_dir.parent / "persistent/medical_models"
        )
        self.preprocessed_image_root = (
            self.preprocessed_image_root
            or self.runs_dir.parent / "persistent"
        )
        if self.evidence_corpus_dir is None:
            self.evidence_corpus_dir = self.runs_dir.parent / "persistent/evidence_corpus_runs"
        return self


class GatewayConfig(BaseModel):
    base_url: str
    api_key_env: str


class ModelsConfig(BaseModel):
    limitation_reader: ModelProfile
    limitation_reconciliation: ModelProfile
    hypothesis_generation: ModelProfile
    hypothesis_ranking: ModelProfile
    research_agent: ModelProfile
    audit_agent: ModelProfile | None = None
    codex: ModelProfile
    evidence_reader: ModelProfile
    evidence_auditor: ModelProfile

    @model_validator(mode="after")
    def use_research_model_for_audit(self) -> "ModelsConfig":
        self.audit_agent = self.audit_agent or self.research_agent
        return self

class PdfReaderConfig(BaseModel):
    input_mode: Literal["inline", "upload", "auto"] = "inline"


class PromptConfig(BaseModel):
    language: Literal["ch", "en"] = "ch"


class WorkflowConfig(BaseModel):
    top_k: int = Field(default=5, gt=0)
    only_run_top_k: bool = False
    max_hypotheses_per_limitation: int = Field(default=5, ge=1, le=5)
    ranking_rounds: int = Field(default=100, gt=0)
    ranking_seed: int = 2024
    ranking_concurrency: int = Field(default=5, gt=0)
    ranking_k_factor: float = Field(gt=0)
    max_scientific_followups: int = Field(default=2, ge=0)
    technical_retry_limit: int | None = Field(default=3, gt=0)
    api_retry_limit: int = Field(default=3, gt=0)
    experiment_task_concurrency: int = Field(default=3, gt=0)
    extraction_concurrency: int = Field(default=4, gt=0)
    preprocessing_concurrency: int = Field(default=2, gt=0)
    evidence_retrieval_top_n: int = Field(default=16, gt=0)
    evidence_corpus_id: str | None = None
    research_build_id: str | None = None


class AgentScopeConfig(BaseModel):
    max_iters: int = Field(default=12, gt=0)
    structured_output_grace_iters: int = Field(default=5, gt=0)
    context_trigger_ratio: float = Field(default=0.8, gt=0, lt=0.9)
    context_reserve_ratio: float = Field(default=0.1, gt=0, lt=0.9)
    tool_result_limit: int = Field(default=12000, gt=0)

    @model_validator(mode="after")
    def validate_ratios(self) -> "AgentScopeConfig":
        if self.context_reserve_ratio >= self.context_trigger_ratio:
            raise ValueError("context_reserve_ratio must be smaller than trigger_ratio")
        return self


class RetryConfig(BaseModel):
    initial_delay_seconds: float = Field(default=1, gt=0)
    max_delay_seconds: float = Field(default=60, gt=0)


class Specter2Config(BaseModel):
    base_model: Path = Path("./weight/specter2_base")
    paper_adapter: Path = Path("./weight/specter2_proximity")
    query_adapter: Path = Path("./weight/specter2_adhoc_query")
    max_tokens: int = Field(default=512, gt=0)
    batch_size: int = Field(default=16, gt=0)
    device: str = "auto"


class AppConfig(BaseModel):
    paths: PathsConfig
    gateway: GatewayConfig
    models: ModelsConfig
    pdf_reader: PdfReaderConfig = Field(default_factory=PdfReaderConfig)
    prompts: PromptConfig = Field(default_factory=PromptConfig)
    workflow: WorkflowConfig = Field(default_factory=WorkflowConfig)
    agentscope: AgentScopeConfig = Field(default_factory=AgentScopeConfig)
    retry: RetryConfig = Field(default_factory=RetryConfig)
    specter2: Specter2Config = Field(default_factory=Specter2Config)


def load_config(path: Path) -> AppConfig:
    path = path.resolve()
    load_dotenv(path.parent / ".env")
    with path.open("r", encoding="utf-8") as stream:
        config = AppConfig.model_validate(yaml.safe_load(stream))
    for name in type(config.paths).model_fields:
        value = getattr(config.paths, name)
        if value is not None and not value.is_absolute():
            setattr(config.paths, name, Path(os.path.abspath(path.parent / value)))
    for name in ("base_model", "paper_adapter", "query_adapter"):
        value = getattr(config.specter2, name)
        if not value.is_absolute():
            setattr(config.specter2, name, Path(os.path.abspath(path.parent / value)))
    image_root = config.paths.image_root.resolve()
    processed_root = config.paths.preprocessed_image_root.resolve()
    if image_root == processed_root:
        raise ValueError("preprocessed_image_root must differ from image_root")
    if image_root.is_dir() and processed_root.is_relative_to(image_root):
        raise ValueError("preprocessed_image_root cannot be inside image_root")
    return config
