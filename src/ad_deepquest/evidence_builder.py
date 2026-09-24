from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path

import numpy as np

from .clients.llm import build_async_openai_client
from .config import AppConfig
from .evidence_retriever import EMBEDDING_FIELDS
from .models import FindingCard, FindingExtraction
from .pdf_reader import PdfReaderService
from .prompts import PromptRepository
from .specter2 import Specter2Encoder
from .storage import new_id, write_json
from .interface_log import InterfaceRecorder

logger = logging.getLogger(__name__)


def _safe_id(value: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower()
    return text[:80] or "paper"


class EvidenceCorpusBuilder:
    """Build a frozen Finding Card corpus from local Primary Paper PDFs."""

    def __init__(
        self,
        config: AppConfig,
        prompts: PromptRepository,
        encoder: Specter2Encoder | None = None,
    ) -> None:
        self.config = config
        self.prompts = prompts
        self.encoder = encoder

    async def build(self, corpus_id: str | None = None) -> Path:
        corpus_id = corpus_id or new_id("evidence_corpus_")
        root = (self.config.paths.evidence_corpus_dir / corpus_id).resolve()
        if (root / "manifest.json").exists():
            raise FileExistsError(f"Evidence corpus already exists: {root}")
        papers_dir = self.config.paths.finding_papers_dir
        if papers_dir is None:
            raise ValueError("paths.finding_papers_dir is required")
        papers = sorted(
            path for path in papers_dir.resolve().rglob("*")
            if path.is_file() and path.suffix.lower() == ".pdf"
        )
        if not papers:
            raise FileNotFoundError(
                f"No Primary Paper PDFs found: {papers_dir.resolve()}",
            )
        root.mkdir(parents=True, exist_ok=True)
        recorder = InterfaceRecorder(root / "interfaces", logger)
        semaphore = asyncio.Semaphore(self.config.workflow.extraction_concurrency)

        async def extract(path: Path) -> FindingExtraction:
            async with semaphore:
                return await self._extract_findings(path)

        extractions = await asyncio.gather(*(extract(path) for path in papers))
        cards: list[str] = []
        finding_cards: list[FindingCard] = []
        for path, findings in zip(papers, extractions, strict=True):
            relative_paper = path.relative_to(papers_dir.resolve())
            paper_id = _safe_id(relative_paper.with_suffix("").as_posix())
            recorder.record("evidence_finding_extraction", {
                "paper_path": str(path),
                "paper_title": path.stem,
            }, findings.model_dump(mode="json"))
            for index, draft in enumerate(findings.findings, 1):
                card = FindingCard(
                    finding_id=f"{paper_id}-F{index:03d}", paper_id=paper_id,
                    scientific_finding=draft.scientific_finding,
                    evidence_boundary=draft.evidence_boundary,
                    source_text=draft.source_text,
                )
                relative = f"findings/{card.finding_id}.json"
                write_json(root / relative, card)
                cards.append(relative)
                finding_cards.append(card)
        encoder = self.encoder or Specter2Encoder(self.config.specter2)
        embeddings = await asyncio.to_thread(
            encoder.encode_findings,
            [
                (
                    card.scientific_finding,
                    card.evidence_boundary,
                )
                for card in finding_cards
            ],
        )
        np.save(root / "finding_embeddings.npy", embeddings)
        write_json(root / "manifest.json", {
            "finding_cards": cards,
            "finding_embeddings": "finding_embeddings.npy",
            "embedding_fields": EMBEDDING_FIELDS,
        })
        return root

    async def _extract_findings(
        self,
        pdf_path: Path,
    ) -> FindingExtraction:
        profile = self.config.models.evidence_reader
        reader = PdfReaderService(
            build_async_openai_client(self.config, profile),
            profile,
            self.config,
        )
        return await reader.extract(
            pdf_path,
            self.prompts.render("finding_extraction", paper_title=pdf_path.stem),
            FindingExtraction,
        )
