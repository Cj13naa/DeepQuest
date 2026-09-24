from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Protocol

import numpy as np

from .models import FindingCard
from .specter2 import Specter2Encoder

logger = logging.getLogger(__name__)
EMBEDDING_FIELDS = ["scientific_finding", "evidence_boundary"]

class FindingRetriever(Protocol):
    def search(self, query: str, top_n: int) -> list[FindingCard]: ...


class SpecterFindingRetriever:
    """Retrieve frozen Finding Cards with precomputed SPECTER2 embeddings."""

    def __init__(self, corpus_dir: Path, encoder: Specter2Encoder) -> None:
        manifest = json.loads(
            (corpus_dir / "manifest.json").read_text(encoding="utf-8"),
        )
        self.findings = [
            FindingCard.model_validate_json(
                (corpus_dir / path).read_text(encoding="utf-8"),
            )
            for path in manifest["finding_cards"]
        ]
        self.encoder = encoder
        if manifest.get("embedding_fields") == EMBEDDING_FIELDS:
            self.embeddings = np.load(corpus_dir / manifest["finding_embeddings"])
        else:
            # Older corpora included source_text. Re-encode without changing the corpus.
            logger.info("Re-encoding %s Finding Cards: finding + boundary only", len(self.findings))
            self.embeddings = encoder.encode_findings([
                (item.scientific_finding, item.evidence_boundary)
                for item in self.findings
            ])
        if self.embeddings.ndim != 2 or self.embeddings.shape[0] != len(self.findings):
            raise ValueError("Finding Cards and SPECTER2 embeddings do not align")

    def search(self, query: str, top_n: int) -> list[FindingCard]:
        vector = self.encoder.encode_query(query)
        indices = np.argsort(-(self.embeddings @ vector), kind="stable")
        papers: set[str] = set()
        results: list[FindingCard] = []
        for index in indices:
            card = self.findings[int(index)]
            if card.paper_id not in papers:
                papers.add(card.paper_id)
                results.append(card)
                if len(results) == top_n:
                    break
        return results
