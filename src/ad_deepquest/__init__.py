"""AD DeepQuest public API with optional components loaded on demand."""

from importlib import import_module


_EXPORTS = {
    "AppConfig": ("config", "AppConfig"),
    "CodexSDKProcess": ("codex", "CodexSDKProcess"),
    "DataCurator": ("data_curator", "DataCurator"),
    "DatasetResume": ("storage", "DatasetResume"),
    "RunCoordinator": ("pipeline", "RunCoordinator"),
    "EvidenceAuditor": ("evidence_auditor", "EvidenceAuditor"),
    "EvidenceCorpusBuilder": ("evidence_builder", "EvidenceCorpusBuilder"),
    "SpecterFindingRetriever": ("evidence_retriever", "SpecterFindingRetriever"),
    "PdfReaderService": ("pdf_reader", "PdfReaderService"),
    "PromptRepository": ("prompts", "PromptRepository"),
    "ResearchBuilder": ("orchestrator", "ResearchBuilder"),
    "RunRepository": ("storage", "RunRepository"),
    "load_config": ("config", "load_config"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(name) from exc
    value = getattr(import_module(f".{module_name}", __name__), attribute)
    globals()[name] = value
    return value
