from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .codex import CodexProcess, CodexSDKProcess
from .coding_agent import CodingAgent
from .config import AppConfig, load_config
from .data_curator import DataCurator
from .evidence_builder import EvidenceCorpusBuilder
from .orchestrator import ResearchBuilder
from .pipeline import RunCoordinator
from .prompts import PromptRepository, create_prompt_repository
from .research_agent import ResearchAgent
from .audit_agent import AuditAgent
from .services.hypothesis_runner import HypothesisRunner
from .services.hypothesis_ranker import HypothesisRanker
from .services.research_builder import ResearchBuildService
from .storage import ResearchBuildRepository


@dataclass(frozen=True)
class RuntimeServices:
    codex: CodexProcess
    curator: DataCurator


def _runtime_services(
    config: AppConfig,
    prompts: PromptRepository,
) -> RuntimeServices:
    codex = CodexSDKProcess(config, prompts)
    return RuntimeServices(
        codex=codex,
        curator=DataCurator(config, codex),
    )


def _build_service(
    config: AppConfig,
    prompts: PromptRepository,
    services: RuntimeServices,
) -> ResearchBuildService:
    return ResearchBuildService(
        config,
        ResearchBuilder(config, prompts),
        services.curator,
        HypothesisRanker(config, prompts),
    )


async def build_research(
    config_path: Path,
    build_id: str | None = None,
) -> ResearchBuildRepository:
    config = load_config(config_path)
    prompts = create_prompt_repository(config)
    services = _runtime_services(config, prompts)
    return await _build_service(config, prompts, services).build(build_id)


async def build_evidence(
    config_path: Path,
    corpus_id: str | None = None,
) -> Path:
    config = load_config(config_path)
    prompts = create_prompt_repository(config)
    return await EvidenceCorpusBuilder(config, prompts).build(corpus_id)


async def audit_evidence(
    config_path: Path,
    experiment_run: Path,
    corpus_id: str | None = None,
    run_id: str | None = None,
) -> Path:
    from .evidence_auditor import EvidenceAuditor
    from .evidence_retriever import SpecterFindingRetriever
    from .logging_utils import setup_logging
    from .specter2 import Specter2Encoder
    from .storage import new_id, write_json

    config = load_config(config_path)
    prompts = create_prompt_repository(config)
    selected_corpus = corpus_id or config.workflow.evidence_corpus_id
    if not selected_corpus:
        raise ValueError("Provide corpus_id or workflow.evidence_corpus_id")
    output_dir = config.paths.runs_dir / (run_id or new_id("evidence_audit_"))
    if output_dir.exists():
        raise FileExistsError(f"Evidence audit output already exists: {output_dir}")
    setup_logging(output_dir, "run.log")
    for name in ("evidence_auditor_system", "evidence_auditor_task"):
        destination = output_dir / "prompts" / f"{name}.md"
        destination.parent.mkdir(exist_ok=True)
        destination.write_text(prompts.read(name), encoding="utf-8")
    corpus_dir = config.paths.evidence_corpus_dir / selected_corpus
    write_json(output_dir / "input.json", {
        "experiment_run": str(experiment_run.resolve()),
        "evidence_corpus": str(corpus_dir.resolve()),
        "model": config.models.evidence_auditor.model_dump(mode="json"),
        "top_n": config.workflow.evidence_retrieval_top_n,
        "prompt_language": config.prompts.language,
        "specter2": config.specter2.model_dump(mode="json"),
    })
    retriever = SpecterFindingRetriever(corpus_dir, Specter2Encoder(config.specter2))
    auditor = EvidenceAuditor(config, prompts, retriever)
    return await auditor.audit_run(experiment_run, output_dir)


async def run_deepquest(
    config_path: Path,
    run_id: str | None = None,
    research_build_id: str | None = None,
    limitation_ids: set[str] | None = None,
    hypothesis_ids: set[str] | None = None,
) -> Path:
    config = load_config(config_path)
    prompts = create_prompt_repository(config)
    services = _runtime_services(config, prompts)
    selected_build_id = research_build_id or config.workflow.research_build_id
    if selected_build_id:
        build = ResearchBuildRepository.open(
            config.paths.research_builds_dir,
            selected_build_id,
        )
    else:
        build = await _build_service(config, prompts, services).build()

    researcher = ResearchAgent(config, prompts, services.codex)
    coder = CodingAgent(config, services.codex)
    auditor = AuditAgent(config, prompts)
    runner = HypothesisRunner(config, researcher, coder, auditor)
    coordinator = RunCoordinator(config, runner)
    return await coordinator.run(
        build,
        run_id,
        limitation_ids=limitation_ids,
        hypothesis_ids=hypothesis_ids,
    )
